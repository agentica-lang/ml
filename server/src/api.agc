## The OpenAI-shaped chat API of the `server` package (ml#90): `GET /health` and `POST /v1/chat/completions` over the
## inference boundary (`Inference`, built by the Qwen3 adapter over the transformers scheduler, the Qwen3 chat template
## and the byte-level BPE tokenizer), and `POST /v1/responses` (ml#422) that keeps each response's tokens. Both answer
## one JSON body, or an event stream with `stream: true`. A request names how to draw (`temperature`, `top_p`, `top_k`,
## `seed`) and, on the chat route, `stop` strings (ml#636); with none of them the answer is greedy. A value out of its
## range, or a field this server cannot honour, is a bounded 400 that names it, and a queue with no room is a 503,
## never a wait. `POST /v1/messages` and `POST /v1/messages/count_tokens` (ml#636) are a second adapter over the same
## engine events, in the Anthropic wire (`Anthropic`); `Wire` names the spelling of an answer.
## The chat and Anthropic routes take `tools` and read the `<tool_call>` blocks of a reply as calls (`ToolCalls`,
## parse-only, no guarantee): the hold-back of the tag is that of a stop string (`ToolCalls.advance` over what the
## stream core owes).
##
## The shape of the code keeps the contract:
##
## - One loaded generator per replica (one per device, ml#477), each behind its own scheduler, and the requests go
##   round the replicas in turn. The scheduler task owns its generator (the adapter's `submit` lends it until a stop
##   that returns `ok()`);
##   the model owner outlives every relay: routes and pumps only borrow the inference boundary, never a scheduler or
##   a tokenizer. A pump
##   task owns only its two handles (the per-request reply and the events): it never owns scheduler handles, so its
##   end cannot close the scheduler's inbox.
## - Bounded everything. The server hands one `Serving.Limits` (its `--max-active`, `--max-batch`, `--max-pending` and
##   `--max-queue-wait-ms`) to the scheduler; every channel send and receive in the relay carries a timeout, so a slow
##   or gone consumer ends its own sequence without stalling the others, and a stalled engine ends the stream with an
##   error event instead of hanging it.
## - No silent success. A sequence that fails after the head went out ends with an error event and no `[DONE]`; a
##   `[DONE]` always closes a stream whose deltas concatenate to the decoded answer.
## - UTF-8 across token boundaries. A character split between tokens decodes with a scrubbed replacement
##   character (`Bpe.decode` scrubs); the relay holds back the whole trailing run of replacement characters until the
##   next tokens resolve it, so the deltas stay exact and only whole characters go out (a stream that ends on one
##   flushes it whole).
## - Disconnects are observed on the next write that fails or times out, never sooner. Bond/`std/http` closes the
##   events channel when the client leaves; the relay's next send then fails (or the client stops reading and the
##   send times out), it closes the reply channel, and the scheduler's next send to that closed channel drops the
##   sequence (finishing its cache and freeing the slot). There is no read of the socket to notice it sooner, so a
##   sequence whose client left may hold its slot for a bounded while: the events channel holds 16 pieces and every
##   send waits `EVENT_SEND_TIMEOUT_MS` at most.
## - A response is a lookup key, never proof. The store keeps, per response id, the client scope (a hash of the
##   `Authorization` header, empty without one) and the tokens of its prompt and answer; a continuation of another
##   scope, of an unknown id or of one the bounded store dropped is a 404 that names no history. The continuation is
##   those tokens, then `<|im_end|>\n` and the template of the new turns: the history is the tokens the model computed,
##   not a new rendering of the text, so with `Limits.reuse_prefixes` its full blocks are found in the pool by their
##   tokens. Whether the pool still holds them only changes how much is computed, never the answer.
## - Stop strings end the answer at the first one to complete in the decoded text, whichever tokens they span: the
##   stop text is never sent, the finish reason is `stop`, and the sequence is dropped by closing its reply. A text that
##   could still grow into a stop string is held back like a partial character (`CompletionStream.emit_stopping`).
## - An answer that ends before its first token still ends honestly. When the first pick is a stop id, the scheduler
##   sends `Done` alone (`Serving` never turns a stop id into a token); the relay settles the stream there: the role
##   chunk, `finish_reason` `stop`, the usage when asked, and `[DONE]`, with no wait for an event that never comes.

import Anthropic from "anthropic"
import ChatRequestWire from "chat_request"
import Completion from "completion"
import CompletionStream from "completion_stream"
import Inference from "inference"
import Qwen3Inference from "qwen3_inference"
import ToolCalls from "tool_calls"
import Bond from "pkg/bond/bond"
# `Bpe` names the tokenizer only in the compatibility delegates below, which serve callers that already hold it;
# the execution path (routes, relay, pump) runs through the inference boundary and never names it.
import Bpe from "pkg/transformers/tokenizer/bpe"
import Cache from "std/cache"
import Sample from "pkg/transformers/sample"

## How many tokens a request gets when it names none, and the most it may name: the reply channel holds the whole
## answer (`Serving` never waits on it), so the cap also bounds that channel.
DEFAULT_MAX_TOKENS = 128
MAX_MAX_TOKENS = 512

## The most input characters a request may carry: the encoded prompt must still fit the model's context beside the
## answer, which the budget check enforces against `max_positions`.
MAX_PROMPT_CHARS = 8192

## The head of a stream is refused while the scheduler cannot take it; afterwards every wait is bounded.
ANSWER_TIMEOUT_MS = 120_000
PIECE_WAIT_MS = 60_000
EVENT_SEND_TIMEOUT_MS = 10_000

## The replacement character `Bpe.decode` writes for bytes that are not complete UTF-8 yet: held back, never edited.
REPLACEMENT = String.from_code(65533)

# What a scheduler that stopped answering is called: a 504 before the head, the same after it in a whole answer.
STALLED = "the scheduler did not answer"

## The bytes the store of responses may hold, keys and tokens counted as `Cache.memory` counts them.
RESPONSES_BYTES = 16 * 1024 * 1024

## The text that closes the assistant turn of a stored response before the turns of its continuation: the stop id
## never becomes a token, so the stored answer has no end of its own.
TURN_END = "<|im_end|>\n"

## The fields of the Responses API that this server cannot honour: each is a 400 that names it, never ignored (a field
## that is `null` counts as absent, as stock OpenAI clients send it).
UNSUPPORTED = [
  "tools",
  "tool_choice",
  "parallel_tool_calls",
  "n",
  "text",
  "reasoning",
  "truncation",
  "metadata",
  "top_logprobs",
  "instructions",
  "stop",
]

## The roles of a turn, and the content parts whose text a turn takes.
ROLES = ["system", "user", "assistant"]
TEXT_PARTS = ["input_text", "output_text"]

# The stop words of a chat answer live with the adapter (`Qwen3Inference.STOP_WORDS`); the routes read the stop ids
# off the inference boundary, never off the tokenizer.

## What the routes share: the inference boundary (template, tokenizer, replica submission and status in one
## strategy), and the bounds. The counters name the streamed answers and the warmed refusals; placement of the next
## request is the adapter's own.
struct Api
  inference: Inference.Inference
  counters: ATS[String, Int]
  answer_timeout_ms: Int = ANSWER_TIMEOUT_MS
  responses: Optional[Cache.Store] = none
  api_key: Optional[String] = none
  ## The tokens of prompt and answer whose plans the replicas warmed and sealed; 0 for no bound.
  warmed_tokens: Int = 0
end

## What the next delta owes the stream: the text to emit now, the text sent so far (holding back the trailing run of
## replacement characters that the next tokens may still complete), and how many tokens the answer holds.
struct Owed
  emit: String
  sent: String
  count: Int
end

## The stop ids of `tok`: a narrow compatibility delegate for callers that already hold the tokenizer (the
## execution path reads them off the inference boundary). The adapter owns the invariant.
def stop_ids(tok: Bpe.ByteLevelBpe) -> List[Int] = Qwen3Inference.stop_ids(tok)

## The routes: `GET /health`, `GET /metrics`, and `POST /v1/chat/completions`, `POST /v1/responses` and
## `POST /v1/messages` (an event stream with `stream: true`, else one JSON body), and `POST /v1/messages/count_tokens`;
## with `api_key`, each behind the check of `authorized` (a bearer token, or `x-api-key`).
def app(api: Api) -> Bond.App
  routes = Bond.app()
  if api.api_key.some?
    routes = Bond.before(routes, ->(conn) { authorized(api, conn) })
  end

  routes
    |> Bond.get("/health", &health)
    |> Bond.get("/metrics", ->(conn) { metrics(api, conn) })
    |> Bond.post("/v1/chat/completions", ->(conn) { chat(api, conn) })
    |> Bond.post("/v1/responses", ->(conn) { responses(api, conn) })
    |> Bond.post("/v1/messages", ->(conn) { messages(api, conn) })
    |> Bond.post("/v1/messages/count_tokens", ->(conn) { count_tokens(api, conn) })
end

## The text the decoded `generated` adds after `sent`: a narrow compatibility delegate for callers that already
## hold the tokenizer, over the shared `CompletionStream` core. The relay itself decodes through the inference
## boundary's `decode`, never through this.
def emit_text(tok: Bpe.ByteLevelBpe, sent: String, generated: List[Int], final: Bool) -> Result[Owed]
  case CompletionStream.emit_with(->(ids: List[Int]) { Bpe.decode(tok, ids) }, REPLACEMENT, sent, generated, final)
    ok(owed) -> ok(Owed(emit: owed.emit, sent: owed.sent, count: owed.count))
    error(e) -> error(e.message)
  end
end

private

struct StreamOptions
  include_usage: Optional[Bool] = none
end

# What the route reads beside the messages and the tools (`ChatRequestWire`): the budget, the streaming switch and how
# to draw (`Completion.options`; `top_k` is not OpenAI's, a llama.cpp and vLLM extension). `n` is read only to be
# refused: this server answers once. `stop`, a text or a list, is read from the parsed body (`stop_list`). Every other
# JSON field is ignored, `model` included (the server has one model), so a stock OpenAI client's body decodes.
struct ChatRequest
  max_tokens: Optional[Int] = none
  stream: Optional[Bool] = none
  stream_options: Optional[StreamOptions] = none
  temperature: Optional[Float] = none
  top_p: Optional[Float] = none
  top_k: Optional[Int] = none
  seed: Optional[Int] = none
  n: Optional[Int] = none
end

# What `POST /v1/responses` reads beside `input` (a text, one user turn, or a list of turns whose content is a text,
# read from the parsed body): `model`, which must be the served one, `previous_response_id` the response it continues,
# and `store: false` keeps the response out of the store; the draw is named as in `ChatRequest`. The fields of
# `UNSUPPORTED` are refused from the parsed body; any other field is ignored.
struct ResponsesRequest
  model: Optional[String] = none
  previous_response_id: Optional[String] = none
  max_output_tokens: Optional[Int] = none
  stream: Optional[Bool] = none
  store: Optional[Bool] = none
  temperature: Optional[Float] = none
  top_p: Optional[Float] = none
  top_k: Optional[Int] = none
  seed: Optional[Int] = none
end

# What the store keeps of a response: the client scope it belongs to, and its tokens (the prompt, then the answer).
struct Stored
  scope: String
  tokens: List[Int]
end

# What a Responses answer carries beyond a chat one: its prompt, its scope, whether it is stored, and the response it
# continues.
struct Turn
  prompt: List[Int]
  scope: String
  store: Bool
  previous: Optional[String]
end

struct Usage
  prompt_tokens: Int
  completion_tokens: Int
  total_tokens: Int
end

# What a `chat.completion.chunk` carries: a key that is absent stays out of the JSON (the final delta is `{}`),
# `finish_reason` is `null` until the last chunk.
struct Delta
  role: JSON.Field[String] = JSON.Field.Absent
  content: JSON.Field[String] = JSON.Field.Absent
  tool_calls: JSON.Field[List[CallOut]] = JSON.Field.Absent
end

# A tool call of an answer: in a stream, with the `index` of the call; its arguments the JSON text of an object.
struct CallOut
  index: JSON.Field[Int] = JSON.Field.Absent
  id: String
  type: String
  function: FunctionOut
end

struct FunctionOut
  name: String
  arguments: String
end

struct ChunkChoice
  index: Int
  delta: Delta
  finish_reason: JSON.Field[String] = JSON.Field.Null
end

struct Chunk
  id: String
  object: String
  created: Int
  model: String
  choices: List[ChunkChoice]
  usage: JSON.Field[Usage] = JSON.Field.Absent
end

# Where the relay of one answer is: the stream core's accumulation, the reading of tool calls (none without tools), and
# the content blocks of an Anthropic stream.
struct Progress
  stream: CompletionStream.Stream
  walk: Optional[ToolCalls.Walk]
  blocks: Anthropic.Blocks
end

# The wire an answer is spelled in: a chat completion, a response, or an Anthropic message.
enum Wire
  Chat
  Responses
  Anthropic
end

# What names an answer: its id (a chat answer has none until its first event is in, see `identified`), when it was made
# and by which model, how many tokens its prompt holds, and, for a Responses answer, its `Turn`. The events and the
# JSON body of an answer are made from it alone.
struct Ident
  id: String
  created: Int
  model: String
  prompt_tokens: Int
  turn: Optional[Turn] = none
  wire: Wire = Wire.Chat
  ## Where the reading of tool calls starts when the request offered tools, none when it did not.
  walk: Optional[ToolCalls.Walk] = none
end

# What the task that turns inference events into SSE needs; it cannot take the `Conn`. It holds no scheduler
# handle (the replicas stay with the route and the adapter): the task owns the two handles, the per-request reply
# and the events, and closing the reply is what drops the sequence. `decode` is the boundary's tokenizer decode;
# the pump never names the tokenizer itself. `settled` says the route already consumed the answer's only event
# (`Done`), which a sequence whose first pick is a stop id sends before any token.
struct Pump
  reply: Inference.Reply
  decode: Fn[List[Int], Result[String]]
  events: Channel[Bytes]
  generated: List[Int]
  sent: String
  ident: Ident
  include_usage: Bool
  max_tokens: Int
  ## The text of `Inference.not_warmed`, which `failure_status` counts as a capacity refusal.
  not_warmed: String
  ## The strings that end the answer where they first appear.
  stop: List[String] = []
  settled: Bool = false
  responses: Optional[Cache.Store] = none
end

# What the first event of an answer decides: the answer goes on with it, or the request is refused with a status (the
# head of a stream cannot be taken back, so the first event is read before any head goes out).
enum Head
  Taken(Inference.Event)
  Refused(Bond.Conn)
end

# What a whole answer holds: the text (cut before the first stop string), its ids, and why it ended.
struct Collected
  text: String
  generated: List[Int]
  reason: String
  ## The stop string that matched, empty when none did.
  matched: String = ""
end

# How the events of a whole answer ended: it is whole, the scheduler failed the sequence with a message, or it stopped
# answering.
enum Collection
  Whole(Collected)
  Refused(String)
  Stalled
end

# What the text of a new token leaves to the relay: go on with the stream that sent it, or stop there because the
# client left, an error went out, or a stop string matched and the answer was finished.
enum Piece
  More(Progress)
  Ended
end

# The wire shape of a whole chat answer: its one message and choice, and the usage.
struct Message
  role: String
  content: JSON.Field[String]
  tool_calls: JSON.Field[List[CallOut]] = JSON.Field.Absent
end

struct Choice
  index: Int
  message: Message
  finish_reason: String
end

struct Completed
  id: String
  object: String
  created: Int
  model: String
  choices: List[Choice]
  usage: Usage
end

# Whether the prompt is taken: `Taken` holds the budget it runs with, `Refused` the status and the reason of a request
# that stays out (a 400 for a prompt past the context, a 503 for one past the warmed tokens or for a scheduler with no
# room).
enum Admitted
  Taken(Int)
  Refused(Int, String)
end

# The request goes on when it carries `Authorization: Bearer <key>` (the scheme in any case) or, on every route, the
# same key in `x-api-key`; otherwise a 401 that asks for a bearer token (in Anthropic's error shape on `/v1/messages`).
# The digests of the two keys are compared, in constant time, so neither the time nor the length tells the key.
def authorized(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  header = Bond.request_header(conn, "authorization").unwrap_or("")
  given = ""
  if header.length > 7 and header.slice(0, 7).downcase == "bearer "
    given = header.slice(7, header.length - 7)
  end

  # Anthropic's clients send the key in `x-api-key`
  if given.empty?
    given = Bond.request_header(conn, "x-api-key").unwrap_or("")
  end

  want = api.api_key.unwrap_or("")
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

## The members of the objects `each` added up, key by key: an `Int` and a `Float` sum, anything else keeps the first.
## A percentile of the step time (`step_ms_p50`, `step_ms_p95`) is the slowest replica's, since it does not add up.
def summed(each: List[JSON.Value]) -> Map[String, JSON.Value]
  out: Map[String, JSON.Value] = {}
  for v in each
    case v.node
      JSON.Node.Object(members) ->
        for key in members.keys
          if key.start_with?("step_ms_p")
            out = out.put(key, slowest(out.get(key), members[key]))
          else
            out = out.put(key, added(out.get(key), members[key]))
          end
        end

      _ -> nil
    end
  end

  out
end

## `out` with the rates of a draft model (ml#603) made again from the summed counts, since rates do not add up: the
## drafts accepted per draft, and the target steps per token of the rounds that drafted.
def rated(out: Map[String, JSON.Value]) -> Map[String, JSON.Value]
  return out if out.get("spec_drafted").none?
  out.put("spec_accept_rate", JSON.from(ratio(out, "spec_accepted", "spec_drafted")))
    .put("spec_steps_per_token", JSON.from(ratio(out, "spec_target_steps", "spec_tokens")))
end

def ratio(out: Map[String, JSON.Value], part: String, whole: String) -> Float
  of = ->(key: String) { out.get(key).map { |v| v.int.unwrap_or(0) }.unwrap_or(0) }
  return 0.0 if of.call(whole) <= 0
  of.call(part).to_f / of.call(whole).to_f
end

def slowest(most: Optional[JSON.Value], x: JSON.Value) -> JSON.Value
  return x if most.none?
  JSON.from([most.unwrap!.int.unwrap_or(0), x.int.unwrap_or(0)].max.unwrap!)
end

def added(sum: Optional[JSON.Value], x: JSON.Value) -> JSON.Value
  return x if sum.none?
  s = sum.unwrap!
  case s.node
    JSON.Node.Int(a) -> JSON.from(a + x.int.unwrap_or(0))
    JSON.Node.Float(a) -> JSON.from(a + x.float.unwrap_or(0.0))
    _ -> s
  end
end

def health(conn: Bond.Conn) -> Result[Bond.Conn] = ok(Bond.json(conn, 200, JSON.from({"status": "ok"})))

## The counts of every replica summed, as one scheduler's stats, with each replica's own under `replicas`. A
## replica that will not answer its status fails the whole scrape with its reason, as one scheduler's would.
def metrics(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  each: List[JSON.Value] = []
  case api.inference.snapshots.call()
    ok(found) -> each = found
    error(e) -> return ok(Bond.halt(conn, 503, e.message))
  end

  out = rated(summed(each)).put("not_warmed_requests", JSON.from(api.counters.get("not_warmed").unwrap_or(0)))
  ok(Bond.json(conn, 200, JSON.object(out.put("replicas", JSON.array(each)))))
end

## The shared budget and admission bounds of `api`, as the transport-neutral `Completion.Policy`.
def policy_of(api: Api) -> Completion.Policy
  Completion.Policy(
    default_max_tokens: api.inference.default_max_tokens,
    max_max_tokens: api.inference.max_max_tokens,
    max_positions: api.inference.max_positions,
    warmed_tokens: api.warmed_tokens,
  )
end

## The 503 of a request past the warmed tokens, counted once as `not_warmed_requests`.
def not_warmed(api: Api, prompt: Int, max_tokens: Int) -> String
  _ = api.counters.add("not_warmed", 1)
  Completion.warmed_message(api.inference.not_warmed, prompt, max_tokens, api.warmed_tokens)
end

def chat(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  body = try Bond.json_body(conn, ChatRequest.codec)
  return Bond.bad_request("n is not supported: this server answers once") if body.n.some?

  parsed = try bad_request("the body is not JSON", JSON.parse(try Bond.body_text(conn)))
  turns = try named(ChatRequestWire.turns(parsed))
  tools = try named(ChatRequestWire.tools(parsed))
  options = try generation(body.temperature, body.top_p, body.top_k, body.seed, try stop_list(parsed))

  policy = policy_of(api)
  max_tokens = api.inference.default_max_tokens
  case Completion.budget("max_tokens", body.max_tokens, policy)
    ok(n) -> max_tokens = n
    error(e) -> return Bond.bad_request(e.message)
  end

  try named(within_chars(turns, "the messages hold", tools))
  prompt = try named(prompt_for(api, turns, "the messages do not fit the chat template", "", tools))
  reply = Inference.open_reply(max_tokens)
  case admitted(api, policy, body.max_tokens, prompt, max_tokens, options.sampling, reply)
    Admitted.Taken(n) -> max_tokens = n
    Admitted.Refused(status, message) -> return refusal(conn, status, message)
  end

  ident = Ident(
    id: "",
    created: Time.now_ms() / 1000,
    model: api.inference.model_name,
    prompt_tokens: prompt.size,
    walk: reading_from(tools),
  )

  if body.stream == some(true)
    return stream_answer(api, conn, reply, ident, max_tokens, wants_usage(body), options.stop)
  end

  whole_answer(api, conn, reply, ident, max_tokens, options.stop)
end

# `POST /v1/responses`: the checks of `chat`, then the prompt, new or after the stored tokens of
# `previous_response_id` (only in the same client scope, and only for the ChatML template of qwen3/qwen3_moe).
def responses(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  body = try Bond.json_body(conn, ResponsesRequest.codec)
  parsed = try bad_request("the body is not JSON", JSON.parse(try Bond.body_text(conn)))
  for name in UNSUPPORTED
    named = parsed.get(name)
    return Bond.bad_request("#{name} is not supported by this server") if named.ok? and named.unwrap!.kind != "null"
  end

  case body.model
    some(name) ->
      if name != api.inference.model_name
        return Bond.bad_request("model is #{name}, this server serves #{api.inference.model_name}")
      end

    none -> nil
  end

  options = try generation(body.temperature, body.top_p, body.top_k, body.seed, [])
  policy = policy_of(api)
  max_tokens = api.inference.default_max_tokens
  case Completion.budget("max_output_tokens", body.max_output_tokens, policy)
    ok(n) -> max_tokens = n
    error(e) -> return Bond.bad_request(e.message)
  end

  turns = try input_turns(parsed)
  return Bond.bad_request("the input holds no text") if characters(turns) == 0
  try named(within_chars(turns, "the input holds"))

  scope = scope_of(conn)
  history: List[Int] = []
  closing = ""
  case body.previous_response_id
    some(id) ->
      if api.inference.model_type != "qwen3" and api.inference.model_type != "qwen3_moe"
        return Bond.bad_request(
          "previous_response_id needs the qwen3 template, the model is #{api.inference.model_type}",
        )
      end

      case stored(api, id, scope)
        some(found) -> history = found.tokens
        none -> return ok(Bond.halt(conn, 404, "previous_response_id names no response of this client"))
      end

      closing = TURN_END
    none -> nil
  end

  prompt = history + try named(prompt_for(api, turns, "the input does not fit the chat template", closing))
  reply = Inference.open_reply(max_tokens)
  case admitted(api, policy, body.max_output_tokens, prompt, max_tokens, options.sampling, reply)
    Admitted.Taken(n) -> max_tokens = n
    Admitted.Refused(status, message) -> return refusal(conn, status, message)
  end

  turn = Turn(prompt: prompt, scope: scope, store: body.store.unwrap_or(true), previous: body.previous_response_id)
  ident = Ident(
    id: "resp_#{OpenSSL.Random.hex(16)}",
    created: Time.now_ms() / 1000,
    model: api.inference.model_name,
    prompt_tokens: prompt.size,
    turn: some(turn),
    wire: Wire.Responses,
  )

  return stream_answer(api, conn, reply, ident, max_tokens, false, []) if body.stream == some(true)

  whole_answer(api, conn, reply, ident, max_tokens, [])
end

# The characters of the content of `turns`, the calls they make and the `tools` offered.
def characters(turns: List[Inference.Turn], tools: List[Inference.Tool] = []) -> Int
  chars = 0
  for m in turns
    chars += m.content.length
    for call in m.calls
      chars += call.name.length + JSON.encode(JSON.object(call.arguments)).length
    end
  end

  for tool in tools
    chars += JSON.encode(JSON.object(tool)).length
  end

  chars
end

# An error unless `turns` and `tools` hold at most `MAX_PROMPT_CHARS` characters; `holds` names them in the message.
def within_chars(turns: List[Inference.Turn], holds: String, tools: List[Inference.Tool] = []) -> Result[Void]
  chars = characters(turns, tools)
  return error("#{holds} #{chars} characters, at most #{MAX_PROMPT_CHARS}") if chars > MAX_PROMPT_CHARS
  ok()
end

# The tokens of the prompt that the chat template makes of `turns`, after `closing` (the text that ends a stored turn):
# the boundary's own refusal of a special token, of a turn the template cannot take (`fits` names it) or of a text it
# cannot encode, as the bad input it is. The error is plain: each route gives it its own shape.
def prompt_for(
  api: Api,
  turns: List[Inference.Turn],
  fits: String,
  closing: String = "",
  tools: List[Inference.Tool] = [],
) -> Result[List[Int]]
  special = api.inference.special_text.call(turns, tools)
  return error(special) if special != ""

  text = try tagged(fits, api.inference.apply.call(turns, tools))
  prompt = try tagged("the prompt is not encodable", api.inference.encode.call(closing + text))
  return error("the prompt encodes to no token") if prompt.empty?
  ok(prompt)
end

# The admission of `prompt` under `policy` (`Completion.admit`), then its submission with `reply` to the scheduler.
def admitted(
  api: Api,
  policy: Completion.Policy,
  requested: Optional[Int],
  prompt: List[Int],
  max_tokens: Int,
  sampling: Optional[Sample.Sampling],
  reply: Inference.Reply,
) -> Admitted
  budget = max_tokens
  case Completion.admit(policy, requested, prompt.size, max_tokens)
    Completion.Admission.Fit(n) -> budget = n
    Completion.Admission.PastContext(prompt_tokens, over) ->
      return Admitted.Refused(400, Completion.context_message(prompt_tokens, over, api.inference.max_positions))
    Completion.Admission.PastWarmed(prompt_tokens, over) ->
      return Admitted.Refused(503, not_warmed(api, prompt_tokens, over))
  end

  case api.inference.submit.call(prompt, budget, sampling, reply)
    ok(_) -> Admitted.Taken(budget)
    error(e) -> Admitted.Refused(503, e.message)
  end
end

# The reading of tool calls in the answer to a request that offers `tools`, none when it offers none.
def reading_from(tools: List[Inference.Tool]) -> Optional[ToolCalls.Walk]
  return none if tools.empty?
  some(ToolCalls.start())
end

# The answer of a refused request: a 400 is Bond's `bad_request`, any other status a halted plain text.
def refusal(conn: Bond.Conn, status: Int, message: String) -> Result[Bond.Conn]
  return Bond.bad_request(message) if status == 400
  ok(Bond.halt(conn, status, message))
end

# A failure of `result` with its own reason after `message`, as plain text.
def tagged[T](message: String, result: Result[T]) -> Result[T]
  case result
    ok(v) -> ok(v)
    error(e) -> error("#{message}: #{e.message}")
  end
end

# `POST /v1/messages`: the request of the Anthropic API (`Anthropic.request`) through the budget, prompt, admission and
# engine of `chat`, answered as a message or as its stream of events. Every refusal is in Anthropic's error shape.
def messages(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  case begun(api, conn)
    ok(answered) -> ok(answered)
    error(e) -> ok(anthropic_refusal(conn, 400, e.message))
  end
end

# `messages` with the errors of the request (not of the engine) as plain errors, which it gives the 400 shape.
def begun(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  request = try anthropic_request(conn, false)
  options = try draw_options(request.temperature, request.top_p, request.top_k, none, request.stop)
  policy = policy_of(api)
  max_tokens = try Completion.capped_budget("max_tokens", request.max_tokens, policy)
  prompt = try anthropic_prompt(api, request)
  reply = Inference.open_reply(max_tokens)
  # `max_tokens` is mandatory here, so it is never an explicit ask: past the warmed room it is cut, as an absent one is
  case admitted(api, policy, none, prompt, max_tokens, options.sampling, reply)
    Admitted.Taken(n) -> max_tokens = n
    Admitted.Refused(400, message) -> return error(message)
    Admitted.Refused(status, message) -> return ok(anthropic_refusal(conn, status, message))
  end

  ident = Ident(
    id: "msg_#{OpenSSL.Random.hex(12)}",
    created: Time.now_ms() / 1000,
    model: api.inference.model_name,
    prompt_tokens: prompt.size,
    wire: Wire.Anthropic,
    walk: reading_from(request.tools),
  )

  ok(answered(api, conn, reply, ident, max_tokens, options.stop, request.stream))
end

# The answer of an admitted request. What the engine side fails with is a 500 in Anthropic's shape, never a client 400.
def answered(
  api: Api,
  conn: Bond.Conn,
  reply: Inference.Reply,
  ident: Ident,
  max_tokens: Int,
  stop: List[String],
  streaming: Bool,
) -> Bond.Conn
  return engine_failed(conn, stream_answer(api, conn, reply, ident, max_tokens, false, stop)) if streaming

  engine_failed(conn, whole_answer(api, conn, reply, ident, max_tokens, stop))
end

# A guard: `stream_answer` and `whole_answer` answer every engine failure themselves today, so the `error` arm does not
# run; it keeps a future error from being read as the client's 400.
def engine_failed(conn: Bond.Conn, result: Result[Bond.Conn]) -> Bond.Conn
  case result
    ok(answer) -> answer
    error(e) -> halted(conn, Wire.Anthropic, 500, e.message)
  end
end

# `POST /v1/messages/count_tokens`: the tokens of the prompt that the same template makes of the body, the one that
# `messages` would run (the header of the assistant's turn included).
def count_tokens(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  counted = anthropic_request(conn, true)
  prompt = case counted
    ok(request) -> anthropic_prompt(api, request)
    error(e) -> error(e.message)
  end

  case prompt
    ok(tokens) -> ok(Bond.json(conn, 200, JSON.from({"input_tokens": tokens.size})))
    error(e) -> ok(anthropic_refusal(conn, 400, e.message))
  end
end

# The body of `conn` read as an Anthropic request: a refusal names what is wrong with it.
def anthropic_request(conn: Bond.Conn, counting: Bool) -> Result[Anthropic.Request]
  read = Bond.body_text(conn)
  return error("the body is not UTF-8 text") if not read.ok?

  parsed = JSON.parse(read.unwrap!)
  return error("the body is not JSON") if not parsed.ok?

  Anthropic.request(parsed.unwrap!, counting)
end

# The prompt of an Anthropic request, within the characters and the template the chat route has.
def anthropic_prompt(api: Api, request: Anthropic.Request) -> Result[List[Int]]
  try within_chars(request.turns, "the messages hold", request.tools)
  prompt_for(api, request.turns, "the messages do not fit the chat template", "", request.tools)
end

# The error of a refused Anthropic request, in the API's shape.
def anthropic_refusal(conn: Bond.Conn, status: Int, message: String) -> Bond.Conn
  halted(conn, Wire.Anthropic, status, message)
end

# How a request draws and where it stops, checked (`Completion.options`): a 400 that names the field when a value is
# out of its range. `seed` is fresh when absent and a draw is named (the random bytes are read only then).
def generation(
  temperature: Optional[Float],
  top_p: Optional[Float],
  top_k: Optional[Int],
  seed: Optional[Int],
  stop: List[String],
) -> Result[Completion.Options]
  named(draw_options(temperature, top_p, top_k, seed, stop))
end

# `generation` with a plain error, for a route that gives its own shape to a refusal.
def draw_options(
  temperature: Optional[Float],
  top_p: Optional[Float],
  top_k: Optional[Int],
  seed: Optional[Int],
  stop: List[String],
) -> Result[Completion.Options]
  fresh = 0
  if temperature.some? or top_p.some? or top_k.some?
    fresh = Completion.seed_from(OpenSSL.Random.random_bytes(4))
  end

  Completion.options(temperature, top_p, top_k, seed, stop, fresh)
end

# `stop` of the parsed body: a text or a list of texts, none when absent or null.
def stop_list(body: JSON.Value) -> Result[List[String]]
  found = body.get("stop")
  return ok([]) if not found.ok? or found.unwrap!.kind == "null"
  value = found.unwrap!
  return ok([try value.string]) if value.kind == "string"
  return Bond.bad_request("stop is a text or a list of texts") if value.kind != "array"

  texts: List[String] = []
  for item in try value.list
    return Bond.bad_request("stop is a text or a list of texts") if item.kind != "string"
    texts = texts.push(try item.string)
  end

  ok(texts)
end

# The turns of the `input` of `body`: a text is one user turn; a list holds turns with a role and a text content.
def input_turns(body: JSON.Value) -> Result[List[Inference.Turn]]
  input = try bad_request("input is missing", body.get("input"))
  return ok([Inference.Turn(role: "user", content: try input.string)]) if input.kind == "string"

  return Bond.bad_request("input is a text or a list of turns") if input.kind != "array"

  turns: List[Inference.Turn] = []
  for item in try input.list
    turns = turns.push(try bad_request("a turn of input", item_turn(item)))
  end

  return Bond.bad_request("input holds no turn") if turns.empty?
  ok(turns)
end

# A turn of `input`: a role of the template, and a text content or a list of `input_text` or `output_text` parts,
# joined.
def item_turn(item: JSON.Value) -> Result[Inference.Turn]
  role = try (try item.get("role")).string
  return error("a turn's role is system, user or assistant, got #{role}") if not ROLES.include?(role)

  content = try item.get("content")
  return ok(Inference.Turn(role: role, content: try content.string)) if content.kind == "string"

  text = ""
  for part in try content.list
    kind = try (try part.get("type")).string
    return error("a content part is input_text or output_text, got #{kind}") if not TEXT_PARTS.include?(kind)
    text = text + try (try part.get("text")).string
  end

  ok(Inference.Turn(role: role, content: text))
end

# The client scope of a request: a hash of its `Authorization` header, empty without one.
def scope_of(conn: Bond.Conn) -> String
  case Bond.request_header(conn, "authorization")
    ok(value) -> OpenSSL.Digest.sha256_hexdigest(value.bytes)
    error(_) -> ""
  end
end

# The stored response `id` when it belongs to `scope`. A response of another scope is as absent as an unknown one.
def stored(api: Api, id: String, scope: String) -> Optional[Stored]
  case api.responses
    some(store) ->
      case Cache.get(store, id)
        some(text) ->
          case JSON.decode(text, Stored)
            ok(found) -> return some(found) if found.scope == scope
            error(_) -> nil
          end

        none -> nil
      end

    none -> nil
  end

  none
end

# A failure that is the bad input it names, as a 400.
def named[T](result: Result[T]) -> Result[T]
  case result
    ok(v) -> ok(v)
    error(e) -> Bond.bad_request(e.message)
  end
end

# The boundary's template and encode fail with their own reasons; the route reports them as the bad input they are.
def bad_request[T](message: String, result: Result[T]) -> Result[T] = named(tagged(message, result))

def wants_usage(body: ChatRequest) -> Bool
  case body.stream_options
    some(options) -> options.include_usage.unwrap_or(false)
    none -> false
  end
end

# The id of a chat answer is the count of the answers that got past their first event, taken once it is in; a Responses
# answer has its own.
def identified(api: Api, ident: Ident) -> Ident
  return ident if not ident.id.empty?
  ident.with(id: "chatcmpl-#{api.counters.add("requests", 1)}")
end

# The status of a sequence that the scheduler failed with `message`: a 503 for a capacity refusal, a 500 otherwise.
def failure_status(api: Api, message: String) -> Int = status_of(message, api.inference.not_warmed)

# `failure_status` from the text of the `not_warmed` refusal, for the pump, which holds no `Api`.
def status_of(message: String, not_warmed: String) -> Int
  capacity = ["saturated", "stopped", "queue wait expired", "blocks, the pool has", not_warmed]
  return 503 if capacity.any? { |c| message.include?(c) }

  500
end

# Waits for the first event: a `Failed` is a `failure_status`, a scheduler that does not answer a 504. The reply is
# closed when the request is refused.
def head_of(api: Api, conn: Bond.Conn, reply: Inference.Reply, wire: Wire) -> Head
  case Inference.recv(reply, api.answer_timeout_ms)
    ok(first) ->
      case first
        Inference.Event.Failed(message) ->
          Inference.close(reply)
          Head.Refused(halted(conn, wire, failure_status(api, message), message))
        _ -> Head.Taken(first)
      end

    error(_) ->
      Inference.close(reply)
      Head.Refused(halted(conn, wire, 504, STALLED))
  end
end

# A failure answered with `status`: plain text, or the error body of the Anthropic wire.
def halted(conn: Bond.Conn, wire: Wire, status: Int, message: String) -> Bond.Conn
  case wire
    Wire.Anthropic -> Bond.halt_json(conn, status, Anthropic.error_body(Anthropic.error_type(status), message))
    _ -> Bond.halt(conn, status, message)
  end
end

# Waits for the first event, so a request the inference side refuses is still its status, then hands the rest to a
# task: the route returns and Bond sends each event as it is made.
def stream_answer(
  api: Api,
  conn: Bond.Conn,
  reply: Inference.Reply,
  ident: Ident,
  max_tokens: Int,
  include_usage: Bool,
  stop: List[String],
) -> Result[Bond.Conn]
  case head_of(api, conn, reply, ident.wire)
    Head.Refused(refusal) -> ok(refusal)
    Head.Taken(first) ->
      events: Channel[Bytes] = Channel.new(16)
      pump = Pump(
        reply: reply,
        decode: api.inference.decode,
        events: events,
        generated: [],
        sent: "",
        ident: identified(api, ident),
        include_usage: include_usage,
        max_tokens: max_tokens,
        stop: stop,
        responses: api.responses,
        not_warmed: api.inference.not_warmed,
      )

      # Owning: the task owns `reply` and `events`, so a crash of the pump closes them and the response ends.
      Task.spawn_owning(&pump_events, pump_after(pump, first))
      ok(Bond.sse(conn, events))
  end
end

# The answer of a request that did not ask for a stream: one JSON body, once the sequence ends. Its reply is closed at
# the end, which also drops a sequence that a stop string cut short.
def whole_answer(
  api: Api,
  conn: Bond.Conn,
  reply: Inference.Reply,
  ident: Ident,
  max_tokens: Int,
  stop: List[String],
) -> Result[Bond.Conn]
  case head_of(api, conn, reply, ident.wire)
    Head.Refused(refusal) -> ok(refusal)
    Head.Taken(first) ->
      answer = collect(api.inference.decode, reply, first, max_tokens, stop)
      Inference.close(reply)
      ident = identified(api, ident)
      case answer
        ok(Collection.Whole(done)) ->
          case ident.wire
            Wire.Responses ->
              kept(api.responses, ident, done.generated)
              ok(Bond.json(conn, 200, whole_response(ident, done)))
            Wire.Anthropic -> ok(Bond.json(conn, 200, whole_message(ident, done)))
            Wire.Chat -> ok(Bond.json(conn, 200, whole_completion(ident, done)))
          end

        ok(Collection.Refused(message)) -> ok(halted(conn, ident.wire, failure_status(api, message), message))
        ok(Collection.Stalled) -> ok(halted(conn, ident.wire, 504, STALLED))
        error(e) -> ok(halted(conn, ident.wire, 500, e.message))
      end
  end
end

# Every event of the answer, from `first` to the end: the ids go through the same stream core as a streamed answer
# (a stop string ends it as it does there), and the text is what the core owes at the end.
def collect(
  decode: Fn[List[Int], Result[String]],
  reply: Inference.Reply,
  first: Inference.Event,
  max_tokens: Int,
  stop: List[String],
) -> Result[Collection]
  stream = CompletionStream.empty(max_tokens)
  event = first
  while true
    case event
      Inference.Event.Token(id) ->
        stream = CompletionStream.push(stream, id)
        # without a stop string the text is decoded once, at the end; with one, after each token, as a stream does
        if not stop.empty?
          owed = try CompletionStream.emit_stopping(decode, REPLACEMENT, stop, stream.sent, stream.generated, false)
          stream = CompletionStream.advanced(stream, owed)
          if owed.stopped
            return ok(
              Collection.Whole(
                Collected(text: owed.sent, generated: stream.generated, reason: "stop", matched: owed.matched),
              ),
            )
          end
        end

      Inference.Event.Done ->
        owed = try CompletionStream.emit_stopping(decode, REPLACEMENT, stop, stream.sent, stream.generated, true)
        why = CompletionStream.finish_text(CompletionStream.reason(max_tokens, owed.count))
        if owed.stopped
          why = "stop"
        end

        return ok(
          Collection.Whole(
            Collected(text: owed.sent, generated: stream.generated, reason: why, matched: owed.matched),
          ),
        )
      Inference.Event.Failed(message) -> return ok(Collection.Refused(message))
    end

    case Inference.recv(reply, PIECE_WAIT_MS)
      ok(next) -> event = next
      error(_) -> return ok(Collection.Stalled)
    end
  end

  error("unreachable")
end

# The first event belongs to the pump, not to the route: it is already consumed, so it goes in before the task. A
# first `Done` (the first pick was a stop id, so the sequence ends without a token) settles the stream at once. The
# first token is pushed through the shared stream core once, so it is neither duplicated nor dropped.
def pump_after(pump: Pump, first: Inference.Event) -> Pump
  case first
    Inference.Event.Token(id) ->
      stream = CompletionStream.push(CompletionStream.seed(pump.generated, pump.sent, pump.max_tokens), id)
      pump.with(generated: stream.generated)
    Inference.Event.Done -> pump.with(settled: true)
    # A first `Failed` is the route's own answer (a 503 or a 500), never a pump's: the enum asks for the arm.
    Inference.Event.Failed(_) -> pump
  end
end

# Turns the inference events into `chat.completion.chunk` events: the role first, a content chunk per piece, then
# the finish reason (and the usage when asked) and `[DONE]`. When an event cannot be sent (the client left, or
# stopped reading) it closes the reply handle — the scheduler's next send to it fails and drops the sequence,
# freeing the slot — and closes the stream: the next write would fail the same way, so this is where a disconnect
# is observed.
def pump_events(pump: Pump) -> Void
  if opened(pump)
    relay(pump)
  end

  Inference.close(pump.reply)
  pump.events.close
end

def relay(pump: Pump) -> Void
  # The accumulation lives in the shared stream core: the route seeded it with the consumed first event, each token
  # is pushed once, and the sent text advances only through what the core owes. The pump still owns only its two
  # handles (the per-request reply and the events), never scheduler handles.
  now = Progress(
    stream: CompletionStream.seed(pump.generated, pump.sent, pump.max_tokens),
    walk: pump.ident.walk,
    blocks: Anthropic.Blocks(),
  )

  decode = pump.decode
  if not now.stream.generated.empty?
    case piece(pump, now, decode)
      Piece.More(next) -> now = next
      Piece.Ended -> return
    end
  end

  # The route consumed a first `Done`, so this sequence ends before its first token: settle it here instead of
  # waiting for an event the scheduler will never send.
  if pump.settled
    settle(pump, now, decode)
    return
  end

  while true
    case Inference.recv(pump.reply, PIECE_WAIT_MS)
      ok(event) ->
        case event
          Inference.Event.Token(id) ->
            case piece(pump, now.with(stream: CompletionStream.push(now.stream, id)), decode)
              Piece.More(next) -> now = next
              Piece.Ended -> return
            end

          Inference.Event.Done ->
            settle(pump, now, decode)
            return

          Inference.Event.Failed(message) ->
            # The head went out as a 200: all that is left is an error event, and no `[DONE]`.
            send_error(pump, message, status_of(message, pump.not_warmed))
            return
        end

      error(_) ->
        # The scheduler stalled: say so, since the head already went out as a 200.
        send_error(pump, STALLED, 504)
        return
    end
  end
end

# The text that `stream` owes after a new token, sent as a delta; a stop string that matched ends the answer, with
# the finish reason `stop`.
def piece(pump: Pump, progress: Progress, decode: Fn[List[Int], Result[String]]) -> Piece
  stream = progress.stream
  case CompletionStream.emit_stopping(decode, REPLACEMENT, pump.stop, stream.sent, stream.generated, false)
    ok(owed) ->
      case delivered(pump, progress, owed, owed.stopped)
        some(now) ->
          if owed.stopped
            finish(pump, now, owed.sent, "stop", owed.matched)
            return Piece.Ended
          end

          Piece.More(now.with(stream: CompletionStream.advanced(stream, owed)))
        none -> Piece.Ended
      end

    error(e) ->
      send_error(pump, e.message, 500)
      Piece.Ended
  end
end

# The end of the answer: the last text flushed whole, the finish reason, the usage when asked, and `[DONE]`. A send
# that fails means the client left: the stream stops there, as it does for any other piece.
def settle(pump: Pump, progress: Progress, decode: Fn[List[Int], Result[String]]) -> Void
  stream = progress.stream
  case CompletionStream.emit_stopping(decode, REPLACEMENT, pump.stop, stream.sent, stream.generated, true)
    ok(owed) ->
      case delivered(pump, progress, owed, true)
        some(now) ->
          done = CompletionStream.advanced(stream, owed)
          finish(pump, now.with(stream: done), done.sent, reason(pump, owed), owed.matched)
        none -> nil
      end

    error(e) -> send_error(pump, e.message, 500)
  end
end

# Sends what `owed` adds to the visible text: its text as it is, or, when the request offered tools, the parts that
# `ToolCalls.advance` reads in the visible text (`final` settles what it holds back). None when a send fails (the
# client left), else the progress after it.
def delivered(pump: Pump, progress: Progress, owed: CompletionStream.Owed, final: Bool) -> Optional[Progress]
  found: List[ToolCalls.Part] = []
  walk = progress.walk
  index = 0
  case progress.walk
    some(before) ->
      step = ToolCalls.advance(before, owed.sent, final)
      found = step.parts
      walk = some(step.walk)
      index = before.calls
    none ->
      if not owed.emit.empty?
        found = [ToolCalls.Part.Text(owed.emit)]
      end
  end

  blocks = progress.blocks
  for part in found
    case sent_part(pump, part, index, blocks)
      some(next) -> blocks = next
      none -> return none
    end

    case part
      ToolCalls.Part.Call(_) -> index += 1
      _ -> nil
    end
  end

  some(progress.with(walk: walk, blocks: blocks))
end

# Sends one part: a text (a call that is not one, too) as a delta, a call as the call of the wire.
def sent_part(pump: Pump, part: ToolCalls.Part, index: Int, blocks: Anthropic.Blocks) -> Optional[Anthropic.Blocks]
  case part
    ToolCalls.Part.Text(text) -> sent_text(pump, text, blocks)
    ToolCalls.Part.Broken(raw) -> sent_text(pump, raw, blocks)
    ToolCalls.Part.Call(call) ->
      return sent_events(pump, Anthropic.tool_use(blocks, call)) if pump.ident.wire == Wire.Anthropic

      out = CallOut(
        index: JSON.Field.Value(index),
        id: "call_#{OpenSSL.Random.hex(12)}",
        type: "function",
        function: FunctionOut(name: call.name, arguments: JSON.encode(call.arguments)),
      )

      return some(blocks) if send_chunk(pump, Delta(tool_calls: JSON.Field.Value([out])), JSON.Field.Null)

      none
  end
end

def sent_text(pump: Pump, text: String, blocks: Anthropic.Blocks) -> Optional[Anthropic.Blocks]
  return sent_events(pump, Anthropic.text_delta(blocks, text)) if pump.ident.wire == Wire.Anthropic
  return some(blocks) if send_text(pump, text)
  none
end

def sent_events(pump: Pump, spelled: Anthropic.Spelled) -> Optional[Anthropic.Blocks]
  return some(spelled.blocks) if send_all(pump, spelled.events)
  none
end

# Why the answer ended: a stop string matched, the stop id cut it, or the budget ran out (`Done` carries no reason, but
# a stop id never becomes a token, so an answer shorter than the budget stopped). A thin delegate over the
# shared stream
# core, which owns the typed stop and the exact budget boundary.
def reason(pump: Pump, owed: CompletionStream.Owed) -> String
  return "stop" if owed.stopped
  CompletionStream.finish_text(CompletionStream.reason(pump.max_tokens, owed.count))
end

def finish(pump: Pump, progress: Progress, text: String, reason: String, matched: String) -> Void
  generated = progress.stream.generated
  completion_tokens = generated.size
  calls = 0
  case progress.walk
    some(walk) -> calls = walk.calls
    none -> nil
  end

  case pump.ident.wire
    Wire.Responses ->
      kept(pump.responses, pump.ident, generated)
      _ = send_response(pump, text, completion_tokens, reason)
      return
    Wire.Anthropic ->
      _ = send_all(pump, Anthropic.finished(reason, matched, calls, completion_tokens, progress.blocks))
      return
    Wire.Chat -> nil
  end

  wire_reason = reason
  if calls > 0 and reason != "length"
    wire_reason = "tool_calls"
  end

  return if not send_chunk(pump, Delta(), JSON.Field.Value(wire_reason))

  return if pump.include_usage and not send_usage(pump, completion_tokens)

  _ = pump.events.send(Bond.sse_event("[DONE]"), EVENT_SEND_TIMEOUT_MS)
end

def send_chunk(pump: Pump, delta: Delta, finish: JSON.Field[String]) -> Bool
  chunk = Chunk(
    id: pump.ident.id,
    object: "chat.completion.chunk",
    created: pump.ident.created,
    model: pump.ident.model,
    choices: [ChunkChoice(index: 0, delta: delta, finish_reason: finish)],
  )

  pump.events.send(Bond.sse_event(JSON.encode(chunk)), EVENT_SEND_TIMEOUT_MS).ok?
end

# The usage chunk of `stream_options.include_usage`: no choices, only the counts.

def send_usage(pump: Pump, completion_tokens: Int) -> Bool
  usage = Usage(
    prompt_tokens: pump.ident.prompt_tokens,
    completion_tokens: completion_tokens,
    total_tokens: pump.ident.prompt_tokens + completion_tokens,
  )

  chunk = Chunk(
    id: pump.ident.id,
    object: "chat.completion.chunk",
    created: pump.ident.created,
    model: pump.ident.model,
    choices: [],
    usage: JSON.Field.Value(usage),
  )

  pump.events.send(Bond.sse_event(JSON.encode(chunk)), EVENT_SEND_TIMEOUT_MS).ok?
end

# The error event that ends a stream after its head; `status` is the one the same failure has before a head, which the
# Anthropic wire spells as the kind of its error.
def send_error(pump: Pump, message: String, status: Int) -> Void
  case pump.ident.wire
    Wire.Responses ->
      failure = JSON.from({"type": "error", "code": "server_error", "message": message})
      _ = pump.events.send(Bond.sse_event(JSON.encode(failure), "error"), EVENT_SEND_TIMEOUT_MS)
      return
    Wire.Anthropic ->
      _ = pump.events.send(Anthropic.error_event(Anthropic.error_type(status), message), EVENT_SEND_TIMEOUT_MS)
      return
    Wire.Chat -> nil
  end

  failure = JSON.from({"error": {"message": message, "type": "server_error"}})
  _ = pump.events.send(Bond.sse_event(JSON.encode(failure)), EVENT_SEND_TIMEOUT_MS)
end

# The first event: the role chunk of a chat answer, or `response.created`.
def opened(pump: Pump) -> Bool
  case pump.ident.wire
    Wire.Responses ->
      return send_event(pump, "response.created", {"response": response(pump.ident, "in_progress", [], none)})
    Wire.Anthropic ->
      return send_all(pump, Anthropic.started(pump.ident.id, pump.ident.model, pump.ident.prompt_tokens))
    Wire.Chat -> nil
  end

  send_chunk(pump, Delta(role: JSON.Field.Value("assistant"), content: JSON.Field.Value("")), JSON.Field.Null)
end

# One piece of the answer's text.
def send_text(pump: Pump, text: String) -> Bool
  if pump.ident.turn.some?
    piece = {
      "item_id": JSON.from(item_id(pump.ident)),
      "output_index": JSON.from(0),
      "content_index": JSON.from(0),
      "delta": JSON.from(text),
    }

    return send_event(pump, "response.output_text.delta", piece)
  end

  send_chunk(pump, Delta(content: JSON.Field.Value(text)), JSON.Field.Null)
end

# The last event of a response: `response.completed`, or `response.incomplete` when the budget cut the answer, with
# the whole text and the usage.
def send_response(pump: Pump, text: String, completion_tokens: Int, reason: String) -> Bool
  status = response_status(reason)
  body = completed_response(pump.ident, text, completion_tokens, status)
  send_event(pump, "response.#{status}", {"response": body})
end

# The status of a response that ended for `reason`: `incomplete` when the budget cut it.
def response_status(reason: String) -> String
  return "incomplete" if reason == "length"
  "completed"
end

# The response object of an answer that ended: its only message with the whole text, and the usage.
def completed_response(ident: Ident, text: String, completion_tokens: Int, status: String) -> JSON.Value
  usage = {
    "input_tokens": JSON.from(ident.prompt_tokens),
    "output_tokens": JSON.from(completion_tokens),
    "total_tokens": JSON.from(ident.prompt_tokens + completion_tokens),
  }

  message = {
    "type": JSON.from("message"),
    "id": JSON.from(item_id(ident)),
    "status": JSON.from(status),
    "role": JSON.from("assistant"),
    "content": JSON.from([{"type": JSON.from("output_text"), "text": JSON.from(text), "annotations": JSON.array([])}]),
  }

  response(ident, status, [JSON.object(message)], some(JSON.object(usage)))
end

# The response object of the events: its id, its status, its output and, at the end, its usage.
def response(ident: Ident, status: String, output: List[JSON.Value], usage: Optional[JSON.Value]) -> JSON.Value
  previous = JSON.null()
  store = false
  case ident.turn
    some(turn) ->
      store = turn.store
      case turn.previous
        some(id) -> previous = JSON.from(id)
        none -> nil
      end

    none -> nil
  end

  fields = {
    "id": JSON.from(ident.id),
    "object": JSON.from("response"),
    "created_at": JSON.from(ident.created),
    "status": JSON.from(status),
    "model": JSON.from(ident.model),
    "output": JSON.array(output),
    "previous_response_id": previous,
    "store": JSON.from(store),
    "usage": usage.unwrap_or(JSON.null()),
  }

  if status == "incomplete"
    fields = fields.put("incomplete_details", JSON.from({"reason": "max_output_tokens"}))
  end

  JSON.object(fields)
end

def item_id(ident: Ident) -> String = "msg_#{ident.id.slice(5, ident.id.length - 5)}"

# The `response` of a whole Responses answer.
def whole_response(ident: Ident, done: Collected) -> JSON.Value
  completed_response(ident, done.text, done.generated.size, response_status(done.reason))
end

# The parts of a whole answer: its text, or, when the request offered tools, what `ToolCalls` reads in it.
def reading(ident: Ident, done: Collected) -> List[ToolCalls.Part]
  return ToolCalls.parts(done.text) if ident.walk.some?
  return [] if done.text.empty?
  [ToolCalls.Part.Text(done.text)]
end

# The `chat.completion` of a whole chat answer: its text and calls, why it ended, and the usage.
def whole_completion(ident: Ident, done: Collected) -> JSON.Value
  found = reading(ident, done)
  text = ""
  calls: List[CallOut] = []
  for part in found
    case part
      ToolCalls.Part.Text(t) -> text = text + t
      ToolCalls.Part.Broken(raw) -> text = text + raw
      ToolCalls.Part.Call(call) ->
        calls = calls.push(
          CallOut(
            id: "call_#{OpenSSL.Random.hex(12)}",
            type: "function",
            function: FunctionOut(name: call.name, arguments: JSON.encode(call.arguments)),
          ),
        )
    end
  end

  message = Message(role: "assistant", content: JSON.Field.Value(text))
  finish = done.reason
  if not calls.empty?
    message = message.with(tool_calls: JSON.Field.Value(calls))
    if text.empty?
      message = message.with(content: JSON.Field.Null)
    end

    if done.reason != "length"
      finish = "tool_calls"
    end
  end

  JSON.from(
    Completed(
      id: ident.id,
      object: "chat.completion",
      created: ident.created,
      model: ident.model,
      choices: [Choice(index: 0, message: message, finish_reason: finish)],
      usage: Usage(
        prompt_tokens: ident.prompt_tokens,
        completion_tokens: done.generated.size,
        total_tokens: ident.prompt_tokens + done.generated.size,
      ),
    ),
  )
end

# Each of `events`, in order; false as soon as one cannot be sent (the client left).
def send_all(pump: Pump, events: List[Bytes]) -> Bool
  for e in events
    return false if not pump.events.send(e, EVENT_SEND_TIMEOUT_MS).ok?
  end

  true
end

# The `message` of a whole Anthropic answer.
def whole_message(ident: Ident, done: Collected) -> JSON.Value
  Anthropic.message(
    ident.id,
    ident.model,
    reading(ident, done),
    done.reason,
    done.matched,
    ident.prompt_tokens,
    done.generated.size,
  )
end

# One event of a response: its type as the SSE event name and in the body.
def send_event(pump: Pump, kind: String, fields: Map[String, JSON.Value]) -> Bool
  event = JSON.object(fields.put("type", JSON.from(kind)))
  pump.events.send(Bond.sse_event(JSON.encode(event), kind), EVENT_SEND_TIMEOUT_MS).ok?
end

# Keeps the tokens of a finished response in the store (unless `store: false`), before the last event goes out: a
# client that continues it as soon as it hears that event finds it.
def kept(responses: Optional[Cache.Store], ident: Ident, generated: List[Int]) -> Void
  case ident.turn
    some(turn) ->
      return if not turn.store
      case responses
        some(store) ->
          Cache.put(store, ident.id, JSON.encode(Stored(scope: turn.scope, tokens: turn.prompt + generated)))
        none -> nil
      end

    none -> nil
  end
end
