## The check of the API key of the routes: a bearer token or `x-api-key`.

import Anthropic from "anthropic"
import Bond from "pkg/bond/bond"

## The request goes on when it carries `Authorization: Bearer <key>` (the scheme in any case) or, on every route, the
## same key in `x-api-key`; otherwise a 401 that asks for a bearer token (in Anthropic's error shape on `/v1/messages`).
## The digests of the two keys are compared, in constant time, so neither the time nor the length tells the key.
def authorized(api_key: Optional[String], conn: Bond.Conn) -> Result[Bond.Conn]
  header = Bond.request_header(conn, "authorization").unwrap_or("")
  given = ""
  if header.length > 7 and header.slice(0, 7).downcase == "bearer "
    given = header.slice(7, header.length - 7)
  end

  # Anthropic's clients send the key in `x-api-key`
  if given.empty?
    given = Bond.request_header(conn, "x-api-key").unwrap_or("")
  end

  want = api_key.unwrap_or("")
  same = OpenSSL.HMAC.secure_compare(OpenSSL.Digest.sha256(given.bytes), OpenSSL.Digest.sha256(want.bytes))
  return ok(conn) if same and not given.empty?

  if conn.path.start_with?("/v1/messages")
    return ok(
      Bond.halt_json(
        Bond.header(conn, "WWW-Authenticate", "Bearer"),
        401,
        Anthropic.error_body("authentication_error", "a valid API key is needed: x-api-key, or Authorization: Bearer"),
      ),
    )
  end

  failure = JSON.from({
    "error": {
      "message": "a valid API key is needed: Authorization: Bearer <key>", "type": "invalid_request_error",
      "code": "invalid_api_key",
    },
  })

  ok(Bond.halt_json(Bond.header(conn, "WWW-Authenticate", "Bearer"), 401, failure))
end
