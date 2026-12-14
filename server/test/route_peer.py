"""An independent client of the Anthropic and chat routes of the server tests: plain `http.client` and `json`, nothing
of the server's own code. It posts one body and prints one line of JSON that the test reads:

    python3 -I test/route_peer.py PORT PATH 'JSON BODY' [Name:Value ...]

`PATH` is `/v1/messages`, `/v1/messages/count_tokens` or `/v1/chat/completions`, and each `Name:Value` is a request
header. The line holds `status`, `content_type`, `www_authenticate` (empty when absent), and then `json` (the parsed
body) for a JSON answer, or `events` (a list of `{"event": name, "data": parsed}` in the order they arrived, the data of
chat's `[DONE]` as that text), `text` (the `text_delta` pieces of Anthropic's stream, the `content` deltas of chat's,
or the `response.output_text.delta` ones of a response, joined) and `reasoning` (the same of the reasoning:
`thinking_delta`, `reasoning_content`, `response.reasoning_text.delta`) for an event stream. A body that is neither is `raw`. Standard library only.
"""

import http.client
import json
import sys


def events_of(raw):
    """The server-sent events of `raw`: each block of lines up to an empty line, its `event:` name and `data:` JSON."""
    out = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        name, data = None, []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:"):].lstrip())
        if data:
            joined = "\n".join(data)
            out.append({"event": name, "data": joined if joined == "[DONE]" else json.loads(joined)})
    return out


def pieces(events, kind="text"):
    """The text of the stream, or its reasoning (`kind`): Anthropic's deltas, chat's chunks, a response's deltas."""
    delta, field, response = ("text_delta", "content", "output_text") if kind == "text" else (
        "thinking_delta", "reasoning_content", "reasoning_text")
    for e in events:
        data = e["data"]
        if data == "[DONE]":
            continue
        if e["event"] == "content_block_delta" and data["delta"]["type"] == delta:
            yield data["delta"][delta.removesuffix("_delta")]
        elif e["event"] == f"response.{response}.delta":
            yield data["delta"]
        elif e["event"] is None:
            for choice in data["choices"]:
                yield choice["delta"].get(field) or ""


def main():
    port, path, body = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    for pair in sys.argv[4:]:
        name, value = pair.split(":", 1)
        headers[name] = value

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    conn.request("POST", path, body.encode("utf-8"), headers)
    res = conn.getresponse()
    raw = res.read().decode("utf-8")
    kind = res.getheader("Content-Type", "")
    out = {"status": res.status, "content_type": kind, "www_authenticate": res.getheader("WWW-Authenticate", "")}
    if "text/event-stream" in kind:
        events = events_of(raw)
        out["events"] = events
        out["text"] = "".join(pieces(events))
        out["reasoning"] = "".join(pieces(events, "reasoning"))
    elif "json" in kind:
        out["json"] = json.loads(raw)
    else:
        out["raw"] = raw
    print(json.dumps(out))


main()
