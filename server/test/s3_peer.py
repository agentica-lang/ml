"""An S3-compatible peer of the compile-cache tests, with the standard library alone.

It serves one bucket, path style, on 127.0.0.1 and a free port, and prints `port N`. Every request must carry a valid
AWS Signature Version 4, checked here from the request as received (a separate implementation of the signing of
`src/compile_cache/s3.agc`); a wrong one is a 403 `SignatureDoesNotMatch`. It knows ListObjectsV2 (two keys per page, so a listing
takes the continuation token), GET and PUT of an object. `GET /_keys` and `GET /_puts` (unsigned) list the keys, and
the keys in the order they were put, one per line. It ends when its stdin closes.

The canonical request is built as S3 builds it: from the decoded path, encoded again, and the query sorted by
encoded name then value; the signed headers must be sorted and hold every `x-amz-*` header sent. With TOKEN, every
request must carry it as a signed `x-amz-security-token`.

With `deny-put` after the token, every signed PUT is a 403 `AccessDenied`.

Usage: python3 s3_peer.py BUCKET KEY_ID SECRET REGION [TOKEN [deny-put]]
"""

import hashlib
import hmac
import sys
import threading
import urllib.parse
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from xml.sax.saxutils import escape

BUCKET, KEY_ID, SECRET, REGION = sys.argv[1:5]
TOKEN = sys.argv[5] if len(sys.argv) > 5 else ""
DENY_PUT = "deny-put" in sys.argv[6:]
PAGE = 2
OBJECTS = {}
PUTS = []
LOCK = threading.Lock()


def quote(s):
    return urllib.parse.quote(s, safe="-_.~")


def signing_key(day):
    k = hmac.new(("AWS4" + SECRET).encode(), day.encode(), hashlib.sha256).digest()
    for part in (REGION, "s3", "aws4_request"):
        k = hmac.new(k, part.encode(), hashlib.sha256).digest()
    return k


def check_signature(handler, body):
    """None when the request is signed right, else why not."""
    auth = handler.headers.get("Authorization", "")
    if not auth.startswith("AWS4-HMAC-SHA256 "):
        return "no AWS4-HMAC-SHA256 authorization"
    fields = dict(p.strip().split("=", 1) for p in auth[len("AWS4-HMAC-SHA256 "):].split(","))
    key_id, day, region, service, tail = fields["Credential"].split("/")
    if key_id != KEY_ID or region != REGION or service != "s3" or tail != "aws4_request":
        return "wrong credential scope"
    stamp = handler.headers.get("x-amz-date", "")
    when = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    if abs(datetime.now(timezone.utc) - when) > timedelta(minutes=15) or not stamp.startswith(day):
        return "stale or mismatched date"
    payload = handler.headers.get("x-amz-content-sha256", "")
    if payload != "UNSIGNED-PAYLOAD" and payload != hashlib.sha256(body).hexdigest():
        return "payload hash"
    names = fields["SignedHeaders"].split(";")
    if names != sorted(names) or not {"host", "x-amz-date", "x-amz-content-sha256"} <= set(names):
        return "signed headers unsorted or missing one"
    if any(h.lower().startswith("x-amz-") and h.lower() not in names for h in handler.headers.keys()):
        return "an x-amz- header is not signed"
    if TOKEN and handler.headers.get("x-amz-security-token") != TOKEN:
        return "session token"
    path, _, raw_query = handler.path.partition("?")
    path = urllib.parse.quote(urllib.parse.unquote(path), safe="/-_.~")
    pairs = urllib.parse.parse_qsl(raw_query, keep_blank_values=True)
    query = "&".join(k + "=" + v for k, v in sorted((quote(k), quote(v)) for k, v in pairs))
    headers = "".join(n + ":" + " ".join(handler.headers.get(n, "").split()) + "\n" for n in names)
    canonical = "\n".join([handler.command, path, query, headers, ";".join(names), payload])
    to_sign = "\n".join([
        "AWS4-HMAC-SHA256", stamp, "/".join([day, REGION, "s3", "aws4_request"]),
        hashlib.sha256(canonical.encode()).hexdigest(),
    ])
    want = hmac.new(signing_key(day), to_sign.encode(), hashlib.sha256).hexdigest()
    return None if hmac.compare_digest(want, fields["Signature"]) else "signature"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def answer(self, status, body=b"", kind="application/xml"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def error_xml(self, status, code):
        self.answer(status, ("<?xml version=\"1.0\"?><Error><Code>%s</Code></Error>" % code).encode())

    def key_of(self):
        path = urllib.parse.unquote(self.path.partition("?")[0])
        parts = path.lstrip("/").split("/", 1)
        if parts[0] != BUCKET:
            return None, None
        return parts[0], (parts[1] if len(parts) > 1 else "")

    def do_GET(self):
        if self.path in ("/_keys", "/_puts"):
            with LOCK:
                keys = sorted(OBJECTS) if self.path == "/_keys" else PUTS
                self.answer(200, "".join(k + "\n" for k in keys).encode(), "text/plain")
            return
        why = check_signature(self, b"")
        if why:
            self.error_xml(403, "SignatureDoesNotMatch")
            return
        bucket, key = self.key_of()
        if bucket is None:
            self.error_xml(404, "NoSuchBucket")
            return
        if key == "":
            self.list_objects()
            return
        with LOCK:
            body = OBJECTS.get(key)
        if body is None:
            self.error_xml(404, "NoSuchKey")
        else:
            self.answer(200, body, "application/octet-stream")

    def list_objects(self):
        query = dict(urllib.parse.parse_qsl(self.path.partition("?")[2], keep_blank_values=True))
        if query.get("list-type") != "2":
            self.error_xml(400, "InvalidArgument")
            return
        prefix = query.get("prefix", "")
        after = query.get("continuation-token", "")
        with LOCK:
            keys = sorted(k for k in OBJECTS if k.startswith(prefix) and k > after)
        page, rest = keys[:PAGE], keys[PAGE:]
        xml = "<?xml version=\"1.0\"?><ListBucketResult><Name>%s</Name>" % BUCKET
        xml += "".join("<Contents><Key>%s</Key></Contents>" % escape(k) for k in page)
        xml += "<IsTruncated>%s</IsTruncated>" % ("true" if rest else "false")
        if rest:
            xml += "<NextContinuationToken>%s</NextContinuationToken>" % escape(page[-1])
        self.answer(200, (xml + "</ListBucketResult>").encode())

    def do_PUT(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        why = check_signature(self, body)
        if why:
            self.error_xml(403, "SignatureDoesNotMatch")
            return
        bucket, key = self.key_of()
        if bucket is None or key == "":
            self.error_xml(400, "InvalidRequest")
            return
        if DENY_PUT:
            self.error_xml(403, "AccessDenied")
            return
        with LOCK:
            OBJECTS[key] = body
            PUTS.append(key)
        self.answer(200)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("port %d" % server.server_address[1], flush=True)
    sys.stdin.read()
    server.shutdown()


if __name__ == "__main__":
    main()
