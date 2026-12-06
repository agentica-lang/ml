## The OpenAI-shaped chat API of the `server` package (ml#90): `GET /health` and
## streaming-only `POST /v1/chat/completions` over the transformers scheduler (`Serving`), with the Qwen3 chat
## template (`Chat`) and the byte-level BPE tokenizer (`Bpe`). Streaming-only `POST /v1/responses` (ml#422) answers
## the same way and keeps each response's tokens, so a request that names `previous_response_id` continues them. No sampling, no non-streaming answer: anything but
## greedy streaming is a bounded 400, and a queue with no room is a 503, never a wait.
##
## The shape of the code keeps the contract:
##
## - One loaded generator per replica (one per device, ml#477), each behind its own scheduler, and the requests go
##   round the replicas in turn. The scheduler task owns its generator (`Serving.start` lends it until a `stop` that
##   returns `ok()`);
##   the model owner outlives every relay: routes and pumps only borrow the scheduler and the tokenizer. A pump
##   task owns only its two channels (the reply and the events): it never owns scheduler handles, so its end cannot
##   close the scheduler's inbox.
## - Bounded everything. The server hands one `Serving.Limits` (its `--max-active`, `--max-batch`, `--max-pending` and
##   `--max-queue-wait-ms`) to the scheduler; every channel send and receive in the relay carries a timeout, so a slow or
##   gone consumer ends its own sequence without stalling the others, and a stalled engine ends the stream with an error
##   event instead of hanging it.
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
## - An answer that ends before its first token still ends honestly. When the first pick is a stop id, the scheduler
##   sends `Done` alone (`Serving` never turns a stop id into a token); the relay settles the stream there: the role
##   chunk, `finish_reason` `stop`, the usage when asked, and `[DONE]`, with no wait for an event that never comes.

import Completion from "completion"
import CompletionStream from "completion_stream"
import Bond from "pkg/bond/bond"
import Serving from "pkg/transformers/serving"
import Stepping from "pkg/transformers/stepping"
import Chat from "pkg/transformers/chat"
import Bpe from "pkg/transformers/tokenizer/bpe"
import Cache from "std/cache"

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

## The bytes the store of responses may hold, keys and tokens counted as `Cache.memory` counts them.
RESPONSES_BYTES = 16 * 1024 * 1024

## The text that closes the assistant turn of a stored response before the turns of its continuation: the stop id
## never becomes a token, so the stored answer has no end of its own.
TURN_END = "<|im_end|>\n"

## The fields of the Responses API that this server cannot honour: each is a 400 that names it, never ignored.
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
  "temperature",
  "top_p",
]

## The roles of a turn, and the content parts whose text a turn takes.
ROLES = ["system", "user", "assistant"]
TEXT_PARTS = ["input_text", "output_text"]

## The stop words of a chat answer, as added tokens of the tokenizer: the end of the assistant's turn, and the end
## of the text. Absent tokens are absent stops.
STOP_WORDS = ["<|im_end|>", "<|endoftext|>"]

## What the routes share: the tokenizer (to encode the prompt and decode the tokens), the schedulers of the replicas
## (through their handles, one at least), the stop ids, and the bounds. The counters name the streamed answers and
## pick the replica of the next request.
struct Api
  tok: Bpe.ByteLevelBpe
  serving: List[Serving.Server]
  model_name: String
  model_type: String
  max_positions: Int
  stop: List[Int]
  default_max_tokens: Int
  max_max_tokens: Int
  counters: ATS[String, Int]
  answer_timeout_ms: Int = ANSWER_TIMEOUT_MS
  responses: Optional[Cache.Store] = none
  api_key: Optional[String] = none
  ## The tokens of prompt and answer whose plans the replicas warmed and sealed (`Server.start`); 0 for no bound.
  warmed_tokens: Int = 0
end

## What the next delta owes the stream: the text to emit now, the text sent so far (holding back the trailing run of
## replacement characters that the next tokens may still complete), and how many tokens the answer holds.
struct Owed
  emit: String
  sent: String
  count: Int
end

## The stop ids of `tok`: the added tokens whose content ends an answer.
def stop_ids(tok: Bpe.ByteLevelBpe) -> List[Int]
  ids: List[Int] = []
  for a in tok.added
    if STOP_WORDS.include?(a.content)
      ids = ids.push(a.id)
    end
  end

  ids
end

## The routes: `GET /health`, `GET /metrics`, and streaming-only `POST /v1/chat/completions` and `POST /v1/responses`;
## with `api_key`, each behind the check of `authorized`.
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
end

## The text the decoded `generated` adds after `sent`: `final` flushes everything, otherwise the trailing run of
## replacement characters (the bytes of a character the next tokens may still complete) is held back. A thin
## compatibility delegate over the shared `CompletionStream` core, which owns the invariant; the relay itself calls
## that core directly. An error means the decoded text no longer extends what was sent, which is a bug in the relay,
## never bad input: the caller ends the stream loudly.
def emit_text(tok: Bpe.ByteLevelBpe, sent: String, generated: List[Int], final: Bool) -> Result[Owed]
  case CompletionStream.emit_with(decode_with(tok), REPLACEMENT, sent, generated, final)
    ok(owed) -> ok(Owed(emit: owed.emit, sent: owed.sent, count: owed.count))
    error(e) -> error(e.message)
  end
end

private

struct StreamOptions
  include_usage: Optional[Bool] = none
end

# One turn of the conversation, as the client sends it: `Chat.Message` carries the same two fields the template
# reads (plus the LFM3-only ones, which stay empty here).
struct InMessage
  role: String
  content: String
end

# What the route reads: the messages, the budget, and the streaming switch. The sampling knobs (`temperature`,
# `top_p`, `seed`, `n`) and `stop` are read only to be refused: this server is greedy with fixed stops. Every other
# JSON field is ignored, `model` included (the server has one model), so a stock OpenAI client's body decodes.
struct ChatRequest
  messages: List[InMessage]
  max_tokens: Optional[Int] = none
  stream: Optional[Bool] = none
  stream_options: Optional[StreamOptions] = none
  temperature: Optional[Float] = none
  top_p: Optional[Float] = none
  seed: Optional[Int] = none
  n: Optional[Int] = none
  stop: Optional[List[String]] = none
end

# What `POST /v1/responses` reads beside `input` (a text, one user turn, or a list of turns whose content is a text,
# read from the parsed body): `model`, which must be the served one, `previous_response_id` the response it continues,
# and `store: false` keeps the response out of the store. The fields of `UNSUPPORTED` are refused from the parsed body;
# any other field is ignored.
struct ResponsesRequest
  model: Optional[String] = none
  previous_response_id: Optional[String] = none
  max_output_tokens: Optional[Int] = none
  stream: Optional[Bool] = none
  store: Optional[Bool] = none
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

# What the task that turns scheduler events into SSE needs; it cannot take the `Conn`. It holds no scheduler
# handle (`Serving.Server` stays with the route): the task owns the two channels, and closing the reply is what
# drops the sequence. `settled` says the route already consumed the answer's only event (`Done`), which a sequence
# whose first pick is a stop id sends before any token.
struct Pump
  tok: Bpe.ByteLevelBpe
  reply: Channel[Serving.Event]
  events: Channel[Bytes]
  generated: List[Int]
  sent: String
  id: String
  created: Int
  model: String
  include_usage: Bool
  prompt_tokens: Int
  max_tokens: Int
  settled: Bool = false
  turn: Optional[Turn] = none
  responses: Optional[Cache.Store] = none
end

# How many of `text`'s trailing characters are replacement characters: what the bytes of a character whose remaining
# bytes have not arrived leave at the end of the decoded text. A thin delegate over the shared stream core, which
# owns the holdback (`CompletionStream.held_tail` takes the replacement explicitly).
def held_tail(text: String) -> Int = CompletionStream.held_tail(text, REPLACEMENT)

# The narrow decode boundary the shared stream core decodes through: the tokenizer's decode as a function. Private:
# only the relay and the compat delegate above use it.
def decode_with(tok: Bpe.ByteLevelBpe) -> Fn[List[Int], Result[String]] = ->(ids: List[Int]) { Bpe.decode(tok, ids) }

# The request goes on when it carries `Authorization: Bearer <key>` (the scheme in any case); otherwise a 401 that asks
# for a bearer token.
# The digests of the two keys are compared, in constant time, so neither the time nor the length tells the key.
def authorized(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  header = Bond.request_header(conn, "authorization").unwrap_or("")
  given = ""
  if header.length > 7 and header.slice(0, 7).downcase == "bearer "
    given = header.slice(7, header.length - 7)
  end

  want = api.api_key.unwrap_or("")
  same = OpenSSL.HMAC.secure_compare(OpenSSL.Digest.sha256(given.bytes), OpenSSL.Digest.sha256(want.bytes))
  return ok(conn) if same and not given.empty?

  failure = JSON.from({
    "error": {
      "message": "a valid API key is needed: Authorization: Bearer <key>", "type": "invalid_request_error",
      "code": "invalid_api_key",
    },
  })

  ok(Bond.halt_json(Bond.header(conn, "WWW-Authenticate", "Bearer"), 401, failure))
end

## Submits to the replicas in turn, from the next one: the first that takes the request answers on `reply`, and the
## error of the last one when none takes it (every queue full, or every scheduler stopped).
def submit(api: Api, prompt: List[Int], max_tokens: Int, reply: Channel[Serving.Event]) -> Result[Void]
  n = api.serving.size
  first = api.counters.add("placed", 1)
  last: Result[Void] = error("serving: no replica")
  for k in 0...n
    last = Serving.submit(api.serving[(first + k) % n], prompt, max_tokens, api.stop, reply)
    return last if last.ok?
  end

  last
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

## The counts of every replica summed, as one scheduler's `Serving.Stats`, with each replica's own under `replicas`.
def metrics(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  each: List[JSON.Value] = []
  for s in api.serving
    case Serving.stats(s)
      ok(stats) -> each = each.push(JSON.from(stats))
      error(e) -> return ok(Bond.halt(conn, 503, e.message))
    end
  end

  out = summed(each).put("not_warmed_requests", JSON.from(api.counters.get("not_warmed").unwrap_or(0)))
  ok(Bond.json(conn, 200, JSON.object(out.put("replicas", JSON.array(each)))))
end

## The shared budget and admission bounds of `api`, as the transport-neutral `Completion.Policy`.
def policy_of(api: Api) -> Completion.Policy
  Completion.Policy(
    default_max_tokens: api.default_max_tokens,
    max_max_tokens: api.max_max_tokens,
    max_positions: api.max_positions,
    warmed_tokens: api.warmed_tokens,
  )
end

## The 503 of a request past the warmed tokens, counted once as `not_warmed_requests`.
def not_warmed(api: Api, prompt: Int, max_tokens: Int) -> String
  _ = api.counters.add("not_warmed", 1)
  Completion.warmed_message(Stepping.NOT_WARMED, prompt, max_tokens, api.warmed_tokens)
end

def chat(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  body = try Bond.json_body(conn, ChatRequest.codec)
  return Bond.bad_request("messages must not be empty") if body.messages.empty?

  return Bond.bad_request("stream must be true: this server only streams") if body.stream != some(true)

  return Bond.bad_request("temperature is not supported: this server is greedy") if body.temperature.some?

  return Bond.bad_request("top_p is not supported: this server is greedy") if body.top_p.some?

  return Bond.bad_request("seed is not supported: this server is greedy") if body.seed.some?

  return Bond.bad_request("n is not supported: this server answers once") if body.n.some?

  return Bond.bad_request("stop is not supported: the stops are fixed") if body.stop.some?

  policy = policy_of(api)
  max_tokens = api.default_max_tokens
  case Completion.budget("max_tokens", body.max_tokens, policy)
    ok(n) -> max_tokens = n
    error(e) -> return Bond.bad_request(e.message)
  end

  chars = 0
  for m in body.messages
    chars += m.content.length
  end

  if chars > MAX_PROMPT_CHARS
    return Bond.bad_request("the messages hold #{chars} characters, at most #{MAX_PROMPT_CHARS}")
  end

  turns = body.messages.map do |m| Chat.Message(role: m.role, content: m.content) end
  return Bond.bad_request(special_text(api, turns)) if special_text(api, turns) != ""

  text = try bad_request("the messages do not fit the chat template", Chat.apply(api.model_type, turns))
  prompt = try bad_request("the prompt is not encodable", Bpe.encode(api.tok, text))
  return Bond.bad_request("the prompt encodes to no token") if prompt.empty?

  case Completion.admit(policy, body.max_tokens, prompt.size, max_tokens)
    Completion.Admission.Fit(n) -> max_tokens = n
    Completion.Admission.PastContext(prompt_tokens, budget) ->
      return Bond.bad_request(Completion.context_message(prompt_tokens, budget, api.max_positions))
    Completion.Admission.PastWarmed(prompt_tokens, budget) ->
      return ok(Bond.halt(conn, 503, not_warmed(api, prompt_tokens, budget)))
  end

  reply: Channel[Serving.Event] = Channel.new(max_tokens + 1)
  case submit(api, prompt, max_tokens, reply)
    ok(_) -> nil
    error(e) -> return ok(Bond.halt(conn, 503, e.message))
  end

  stream_answer(api, conn, reply, prompt.size, max_tokens, wants_usage(body))
end

# `POST /v1/responses`: the checks of `chat`, then the prompt, new or after the stored tokens of
# `previous_response_id` (only in the same client scope, and only for the ChatML template of qwen3).
def responses(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  body = try Bond.json_body(conn, ResponsesRequest.codec)
  parsed = try bad_request("the body is not JSON", JSON.parse(try Bond.body_text(conn)))
  for name in UNSUPPORTED
    return Bond.bad_request("#{name} is not supported by this server") if parsed.get(name).ok?
  end

  case body.model
    some(name) ->
      return Bond.bad_request("model is #{name}, this server serves #{api.model_name}") if name != api.model_name
    none -> nil
  end

  return Bond.bad_request("stream must be true: this server only streams") if body.stream != some(true)

  policy = policy_of(api)
  max_tokens = api.default_max_tokens
  case Completion.budget("max_output_tokens", body.max_output_tokens, policy)
    ok(n) -> max_tokens = n
    error(e) -> return Bond.bad_request(e.message)
  end

  turns = try input_turns(parsed)
  chars = 0
  for m in turns
    chars += m.content.length
  end

  return Bond.bad_request("the input holds no text") if chars == 0

  if chars > MAX_PROMPT_CHARS
    return Bond.bad_request("the input holds #{chars} characters, at most #{MAX_PROMPT_CHARS}")
  end

  scope = scope_of(conn)
  history: List[Int] = []
  closing = ""
  case body.previous_response_id
    some(id) ->
      if api.model_type != "qwen3"
        return Bond.bad_request("previous_response_id needs the qwen3 template, the model is #{api.model_type}")
      end

      case stored(api, id, scope)
        some(found) -> history = found.tokens
        none -> return ok(Bond.halt(conn, 404, "previous_response_id names no response of this client"))
      end

      closing = TURN_END
    none -> nil
  end

  return Bond.bad_request(special_text(api, turns)) if special_text(api, turns) != ""

  text = try bad_request("the input does not fit the chat template", Chat.apply(api.model_type, turns))
  prompt = history + try bad_request("the prompt is not encodable", Bpe.encode(api.tok, closing + text))
  case Completion.admit(policy, body.max_output_tokens, prompt.size, max_tokens)
    Completion.Admission.Fit(n) -> max_tokens = n
    Completion.Admission.PastContext(prompt_tokens, budget) ->
      return Bond.bad_request(Completion.context_message(prompt_tokens, budget, api.max_positions))
    Completion.Admission.PastWarmed(prompt_tokens, budget) ->
      return ok(Bond.halt(conn, 503, not_warmed(api, prompt_tokens, budget)))
  end

  reply: Channel[Serving.Event] = Channel.new(max_tokens + 1)
  case submit(api, prompt, max_tokens, reply)
    ok(_) -> nil
    error(e) -> return ok(Bond.halt(conn, 503, e.message))
  end

  turn = Turn(prompt: prompt, scope: scope, store: body.store.unwrap_or(true), previous: body.previous_response_id)
  stream_answer(api, conn, reply, prompt.size, max_tokens, false, some(turn))
end

# The turns of the `input` of `body`: a text is one user turn; a list holds turns with a role and a text content.
def input_turns(body: JSON.Value) -> Result[List[Chat.Message]]
  input = try bad_request("input is missing", body.get("input"))
  return ok([Chat.Message(role: "user", content: try input.string)]) if input.kind == "string"

  return Bond.bad_request("input is a text or a list of turns") if input.kind != "array"

  turns: List[Chat.Message] = []
  for item in try input.list
    turns = turns.push(try bad_request("a turn of input", item_turn(item)))
  end

  return Bond.bad_request("input holds no turn") if turns.empty?
  ok(turns)
end

# A turn of `input`: a role of the template, and a text content or a list of `input_text` or `output_text` parts,
# joined.
def item_turn(item: JSON.Value) -> Result[Chat.Message]
  role = try (try item.get("role")).string
  return error("a turn's role is system, user or assistant, got #{role}") if not ROLES.include?(role)

  content = try item.get("content")
  return ok(Chat.Message(role: role, content: try content.string)) if content.kind == "string"

  text = ""
  for part in try content.list
    kind = try (try part.get("type")).string
    return error("a content part is input_text or output_text, got #{kind}") if not TEXT_PARTS.include?(kind)
    text = text + try (try part.get("text")).string
  end

  ok(Chat.Message(role: role, content: text))
end

# Why `turns` cannot be encoded as they are: a content that holds the text of an added token of the tokenizer
# (`<|im_start|>`) would become its id, so a client could write the template's markers. Empty when none does.
def special_text(api: Api, turns: List[Chat.Message]) -> String
  for m in turns
    for a in api.tok.added
      return "a message holds #{a.content}, the text of a special token" if m.content.include?(a.content)
    end
  end

  ""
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

# `Chat.apply` and `Bpe.encode` fail with their own reasons; the route reports them as the bad input they are.
def bad_request[T](message: String, result: Result[T]) -> Result[T]
  case result
    ok(v) -> ok(v)
    error(e) -> Bond.bad_request("#{message}: #{e.message}")
  end
end

def wants_usage(body: ChatRequest) -> Bool
  case body.stream_options
    some(options) -> options.include_usage.unwrap_or(false)
    none -> false
  end
end

# Waits for the first event, so a request the scheduler refuses is still its status (the head of a stream cannot be
# taken back), then hands the rest to a task: the route returns and Bond sends each event as it is made.
def stream_answer(
  api: Api,
  conn: Bond.Conn,
  reply: Channel[Serving.Event],
  prompt_tokens: Int,
  max_tokens: Int,
  include_usage: Bool,
  turn: Optional[Turn] = none,
) -> Result[Bond.Conn]
  case reply.recv(api.answer_timeout_ms)
    ok(first) ->
      case first
        Serving.Event.Failed(message) ->
          reply.close
          capacity = ["saturated", "stopped", "queue wait expired", "blocks, the pool has", Stepping.NOT_WARMED]
          return ok(Bond.halt(conn, 503, message)) if capacity.any? { |c| message.include?(c) }

          return ok(Bond.halt(conn, 500, message))
        _ -> nil
      end

      events: Channel[Bytes] = Channel.new(16)
      id = "chatcmpl-#{api.counters.add("requests", 1)}"
      if turn.some?
        id = "resp_#{OpenSSL.Random.hex(16)}"
      end

      pump = Pump(
        tok: api.tok,
        reply: reply,
        events: events,
        generated: [],
        sent: "",
        id: id,
        created: Time.now_ms() / 1000,
        model: api.model_name,
        include_usage: include_usage,
        prompt_tokens: prompt_tokens,
        max_tokens: max_tokens,
        turn: turn,
        responses: api.responses,
      )

      # Owning: the task owns `reply` and `events`, so a crash of the pump closes them and the response ends.
      Task.spawn_owning(&pump_events, pump_after(pump, first))
      ok(Bond.sse(conn, events))
    error(_) ->
      reply.close
      ok(Bond.halt(conn, 504, "the scheduler did not answer"))
  end
end

# The first event belongs to the pump, not to the route: it is already consumed, so it goes in before the task. A
# first `Done` (the first pick was a stop id, so the sequence ends without a token) settles the stream at once. The
# first token is pushed through the shared stream core once, so it is neither duplicated nor dropped.
def pump_after(pump: Pump, first: Serving.Event) -> Pump
  case first
    Serving.Event.Token(id) ->
      stream = CompletionStream.push(CompletionStream.seed(pump.generated, pump.sent, pump.max_tokens), id)
      pump.with(generated: stream.generated)
    Serving.Event.Done -> pump.with(settled: true)
    # A first `Failed` is the route's own answer (a 503 or a 500), never a pump's: the enum asks for the arm.
    Serving.Event.Failed(_) -> pump
  end
end

# Turns the scheduler's events into `chat.completion.chunk` events: the role first, a content chunk per piece, then
# the finish reason (and the usage when asked) and `[DONE]`. When an event cannot be sent (the client left, or
# stopped reading) it closes the reply channel — the scheduler's next send to it fails and drops the sequence,
# freeing the slot — and closes the stream: the next write would fail the same way, so this is where a disconnect
# is observed.
def pump_events(pump: Pump) -> Void
  if opened(pump)
    relay(pump)
  end

  pump.reply.close
  pump.events.close
end

def relay(pump: Pump) -> Void
  # The accumulation lives in the shared stream core: the route seeded it with the consumed first event, each token
  # is pushed once, and the sent text advances only through what the core owes. The pump still owns only its two
  # channels (the reply and the events), never scheduler handles.
  stream = CompletionStream.seed(pump.generated, pump.sent, pump.max_tokens)
  decode = decode_with(pump.tok)
  if not stream.generated.empty?
    case CompletionStream.emit_with(decode, REPLACEMENT, stream.sent, stream.generated, false)
      ok(owed) ->
        stream = CompletionStream.advanced(stream, owed)
        return if not owed.emit.empty? and not send_text(pump, owed.emit)

      error(e) ->
        send_error(pump, e.message)
        return
    end
  end

  # The route consumed a first `Done`, so this sequence ends before its first token: settle it here instead of
  # waiting for an event the scheduler will never send.
  if pump.settled
    settle(pump, stream, decode)
    return
  end

  while true
    case pump.reply.recv(PIECE_WAIT_MS)
      ok(event) ->
        case event
          Serving.Event.Token(id) ->
            stream = CompletionStream.push(stream, id)
            case CompletionStream.emit_with(decode, REPLACEMENT, stream.sent, stream.generated, false)
              ok(owed) ->
                stream = CompletionStream.advanced(stream, owed)
                return if not owed.emit.empty? and not send_text(pump, owed.emit)

              error(e) ->
                send_error(pump, e.message)
                return
            end

          Serving.Event.Done ->
            settle(pump, stream, decode)
            return

          Serving.Event.Failed(message) ->
            # The head went out as a 200: all that is left is an error event, and no `[DONE]`.
            send_error(pump, message)
            return
        end

      error(_) ->
        # The scheduler stalled: say so, since the head already went out as a 200.
        send_error(pump, "the scheduler did not answer")
        return
    end
  end
end

# The end of the answer: the last text flushed whole, the finish reason, the usage when asked, and `[DONE]`. A send
# that fails means the client left: the stream stops there, as it does for any other piece.
def settle(pump: Pump, stream: CompletionStream.Stream, decode: Fn[List[Int], Result[String]]) -> Void
  case CompletionStream.emit_with(decode, REPLACEMENT, stream.sent, stream.generated, true)
    ok(owed) ->
      return if not owed.emit.empty? and not send_text(pump, owed.emit)

      done = CompletionStream.advanced(stream, owed)
      finish(pump, done.generated, done.sent, reason(pump, owed.count))
    error(e) -> send_error(pump, e.message)
  end
end

# Why the answer ended: the stop id cut it, or the budget ran out (`Done` carries no reason, but a stop id
# never becomes a token, so an answer shorter than the budget stopped). A thin delegate over the shared stream core,
# which owns the typed stop and the exact budget boundary.
def reason(pump: Pump, completion_tokens: Int) -> String
  CompletionStream.finish_text(CompletionStream.reason(pump.max_tokens, completion_tokens))
end

def finish(pump: Pump, generated: List[Int], text: String, reason: String) -> Void
  completion_tokens = generated.size
  case pump.turn
    some(turn) ->
      kept(pump, turn, generated)
      _ = send_response(pump, text, completion_tokens, reason)
      return
    none -> nil
  end

  return if not send_chunk(pump, Delta(), JSON.Field.Value(reason))

  return if pump.include_usage and not send_usage(pump, completion_tokens)

  _ = pump.events.send(Bond.sse_event("[DONE]"), EVENT_SEND_TIMEOUT_MS)
end

def send_chunk(pump: Pump, delta: Delta, finish: JSON.Field[String]) -> Bool
  chunk = Chunk(
    id: pump.id,
    object: "chat.completion.chunk",
    created: pump.created,
    model: pump.model,
    choices: [ChunkChoice(index: 0, delta: delta, finish_reason: finish)],
  )

  pump.events.send(Bond.sse_event(JSON.encode(chunk)), EVENT_SEND_TIMEOUT_MS).ok?
end

# The usage chunk of `stream_options.include_usage`: no choices, only the counts.

def send_usage(pump: Pump, completion_tokens: Int) -> Bool
  usage = Usage(
    prompt_tokens: pump.prompt_tokens,
    completion_tokens: completion_tokens,
    total_tokens: pump.prompt_tokens + completion_tokens,
  )

  chunk = Chunk(
    id: pump.id,
    object: "chat.completion.chunk",
    created: pump.created,
    model: pump.model,
    choices: [],
    usage: JSON.Field.Value(usage),
  )

  pump.events.send(Bond.sse_event(JSON.encode(chunk)), EVENT_SEND_TIMEOUT_MS).ok?
end

def send_error(pump: Pump, message: String) -> Void
  if pump.turn.some?
    failure = JSON.from({"type": "error", "code": "server_error", "message": message})
    _ = pump.events.send(Bond.sse_event(JSON.encode(failure), "error"), EVENT_SEND_TIMEOUT_MS)
    return
  end

  failure = JSON.from({"error": {"message": message, "type": "server_error"}})
  _ = pump.events.send(Bond.sse_event(JSON.encode(failure)), EVENT_SEND_TIMEOUT_MS)
end

# The first event: the role chunk of a chat answer, or `response.created`.
def opened(pump: Pump) -> Bool
  return send_event(pump, "response.created", {"response": response(pump, "in_progress", [], none)}) if pump.turn.some?

  send_chunk(pump, Delta(role: JSON.Field.Value("assistant"), content: JSON.Field.Value("")), JSON.Field.Null)
end

# One piece of the answer's text.
def send_text(pump: Pump, text: String) -> Bool
  if pump.turn.some?
    piece = {
      "item_id": JSON.from(item_id(pump)),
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
  status = "completed"
  if reason == "length"
    status = "incomplete"
  end

  usage = {
    "input_tokens": JSON.from(pump.prompt_tokens),
    "output_tokens": JSON.from(completion_tokens),
    "total_tokens": JSON.from(pump.prompt_tokens + completion_tokens),
  }

  message = {
    "type": JSON.from("message"),
    "id": JSON.from(item_id(pump)),
    "status": JSON.from(status),
    "role": JSON.from("assistant"),
    "content": JSON.from([{"type": JSON.from("output_text"), "text": JSON.from(text), "annotations": JSON.array([])}]),
  }

  body = response(pump, status, [JSON.object(message)], some(JSON.object(usage)))
  send_event(pump, "response.#{status}", {"response": body})
end

# The response object of the events: its id, its status, its output and, at the end, its usage.
def response(pump: Pump, status: String, output: List[JSON.Value], usage: Optional[JSON.Value]) -> JSON.Value
  previous = JSON.null()
  store = false
  case pump.turn
    some(turn) ->
      store = turn.store
      case turn.previous
        some(id) -> previous = JSON.from(id)
        none -> nil
      end

    none -> nil
  end

  fields = {
    "id": JSON.from(pump.id),
    "object": JSON.from("response"),
    "created_at": JSON.from(pump.created),
    "status": JSON.from(status),
    "model": JSON.from(pump.model),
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

def item_id(pump: Pump) -> String = "msg_#{pump.id.slice(5, pump.id.length - 5)}"

# One event of a response: its type as the SSE event name and in the body.
def send_event(pump: Pump, kind: String, fields: Map[String, JSON.Value]) -> Bool
  event = JSON.object(fields.put("type", JSON.from(kind)))
  pump.events.send(Bond.sse_event(JSON.encode(event), kind), EVENT_SEND_TIMEOUT_MS).ok?
end

# Keeps the tokens of a finished response in the store (unless `store: false`), before the last event goes out: a
# client that continues it as soon as it hears that event finds it.
def kept(pump: Pump, turn: Turn, generated: List[Int]) -> Void
  return if not turn.store
  case pump.responses
    some(store) -> Cache.put(store, pump.id, JSON.encode(Stored(scope: turn.scope, tokens: turn.prompt + generated)))
    none -> nil
  end
end
