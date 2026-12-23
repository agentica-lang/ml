## The OpenAI-shaped chat API of the `server` package (ml#90): `GET /health` and `POST /v1/chat/completions` over the
## inference boundary (`Inference`, built by the model adapter over the transformers scheduler, the chat template of
## the model family and the byte-level BPE tokenizer), and `POST /v1/responses` (ml#422) that keeps each response's
## tokens. Both answer one JSON body, or an event stream with `stream: true`. A request names how to draw (`temperature`, `top_p`, `top_k`,
## `seed`) and, on the chat route, `stop` strings (ml#636); with none of them the answer is greedy. A value out of its
## range, or a field this server cannot honour, is a bounded 400 that names it, and a queue with no room is a 503,
## never a wait. `POST /v1/messages` and `POST /v1/messages/count_tokens` (ml#636) are a second adapter over the same
## engine events, in the Anthropic wire (`Anthropic`); `Wire` (in `api/answer.agc`) names the spelling of an answer.
## The chat and Anthropic routes take `tools` and read the `<tool_call>` blocks of a reply as calls (`ToolCalls`,
## parse-only, no guarantee, in the format of the family): the hold-back of the tag is that of a stop string
## (`ToolCalls.advance` over what the stream core owes). For a family that reasons (`Inference.thinks`), the `<think>`
## block of a reply is its reasoning (`Reasoning`, ml#751), never its answer: `reasoning_content` on the chat route, a
## `thinking` block on the Anthropic one, a `reasoning` item on the Responses one; the chat route's
## `chat_template_kwargs.enable_thinking` turns it on or off for one request, as the template does.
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

import Anthropic from "api/anthropic"
import Auth from "api/auth"
import {
  STALLED, Wire, Turn, Ident, Collection, failure_status, collect, whole_completion, whole_message, whole_response,
  kept,
} from "api/answer"
import Answer from "api/answer"
import ChatRequestWire from "api/chat_request"
import Completion from "completion"
import DoneLine from "api/done_line"
import Inference from "inference"
import Metrics from "api/metrics"
import Prometheus from "api/prometheus"
import {Pump, pump_after, pump_events} from "api/relay"
import Relay from "api/relay"
import Reasoning from "completion/reasoning"
import ToolCalls from "completion/tool_calls"
import Bond from "pkg/bond/bond"
import Cache from "std/cache"
import Sample from "pkg/transformers/sample"

export Answer.PIECE_WAIT_MS
export Answer.REPLACEMENT
export Answer.STALLED
export Relay.EVENT_SEND_TIMEOUT_MS

## How many tokens a request gets when it names none, and the most it may name: the reply channel holds the whole
## answer (`Serving` never waits on it), so the cap also bounds that channel.
DEFAULT_MAX_TOKENS = 128
MAX_MAX_TOKENS = 512

## The most input characters a request may carry: the encoded prompt must still fit the model's context beside the
## answer, which the budget check enforces against `max_positions`.
MAX_PROMPT_CHARS = 8192

## The head of a stream is refused while the scheduler cannot take it; afterwards every wait is bounded.
ANSWER_TIMEOUT_MS = 120_000

## The bytes the store of responses may hold, keys and tokens counted as `Cache.memory` counts them.
RESPONSES_BYTES = 16 * 1024 * 1024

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
  ## Present while the replicas warm up behind a listener that is bound already (`open_routes` fills it once they are
  ## ready): until then `/health` and the generation routes answer 503 `warming`. Without it every route is open.
  gate: Optional[ATS[String, Int]] = none
  ## Where the line of each request that ended goes (`DoneLine`), none for standard output.
  log: Optional[Fn[String, Void]] = none
end

## The table of the `gate` of an `Api` whose routes are not open yet.
def closed_gate() -> ATS[String, Int]
  gate: ATS[String, Int] = ATS.new()
  gate
end

## Opens the routes of `api` once its replicas are ready and sealed, with the `warmed_tokens` they serve within
## (`Api.warmed_tokens` for an `Api` with no gate).
def open_routes(api: Api, warmed_tokens: Int) -> Void
  case api.gate
    some(gate) ->
      gate.put(WARMED, warmed_tokens)
      gate.put(READY, 1)
    none -> nil
  end
end

## The routes: `GET /health`, `GET /metrics`, and `POST /v1/chat/completions`, `POST /v1/responses` and
## `POST /v1/messages` (an event stream with `stream: true`, else one JSON body), and `POST /v1/messages/count_tokens`;
## with `api_key`, each behind the check of `Auth.authorized` (a bearer token, or `x-api-key`).
def app(api: Api) -> Bond.App
  routes = Bond.app()
  if api.api_key.some?
    routes = Bond.before(routes, ->(conn) { Auth.authorized(api.api_key, conn) })
  end

  routes
    |> Bond.get("/health", ->(conn) { health(api, conn) })
    |> Bond.get("/metrics", ->(conn) { metrics(api, conn) })
    |> Bond.post("/v1/chat/completions", ->(conn) { chat(api, conn) })
    |> Bond.post("/v1/responses", ->(conn) { responses(api, conn) })
    |> Bond.post("/v1/messages", ->(conn) { messages(api, conn) })
    |> Bond.post("/v1/messages/count_tokens", ->(conn) { count_tokens(api, conn) })
end

private

# The refusal of a route that needs the replicas while they warm up, and the keys of the gate: that they are ready, and
# the tokens they serve within (which replace `Api.warmed_tokens`).
WARMING = "the replicas are warming up"
READY = "ready"
WARMED = "warmed_tokens"

struct StreamOptions
  include_usage: Optional[Bool] = none
end

# The tokens of a prompt, and where the reply to it starts, in or out of a block of reasoning.
struct Prompt
  ids: List[Int]
  think: Reasoning.Think
end

# What the route reads beside the messages and the tools (`ChatRequestWire`): the budget, the streaming switch and how
# to draw (`Completion.options`; `top_k` is not OpenAI's, a llama.cpp and vLLM extension). `n` is read only to be
# refused: this server answers once. `stop`, a text or a list, is read from the parsed body (`stop_list`), and so is
# the `enable_thinking` of `chat_template_kwargs` (`thinking_of`, a vLLM extension). Every other JSON field is ignored,
# `model` included (the server has one model), so a stock OpenAI client's body decodes.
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

# What the first event of an answer decides: the answer goes on with it, or the request is refused with a status (the
# head of a stream cannot be taken back, so the first event is read before any head goes out).
enum Head
  Taken(Inference.Event)
  Refused(Bond.Conn)
end

# Whether the prompt is taken: `Taken` holds the budget it runs with, `Refused` the status and the reason of a request
# that stays out (a 400 for a prompt past the context, a 503 for one past the warmed tokens or for a scheduler with no
# room).
enum Admitted
  Taken(Int)
  Refused(Int, String)
end

# Whether the replicas of `api` are ready and sealed: always for an `Api` with no gate.
def ready?(api: Api) -> Bool
  case api.gate
    some(gate) -> gate.get(READY).unwrap_or(0) == 1
    none -> true
  end
end

# The tokens the replicas serve within: what `open_routes` was given, else `api.warmed_tokens`.
def warmed_tokens_of(api: Api) -> Int
  case api.gate
    some(gate) -> gate.get(WARMED).unwrap_or(api.warmed_tokens)
    none -> api.warmed_tokens
  end
end

def health(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  return ok(Bond.json(conn, 503, JSON.from({"status": "warming"}))) if not ready?(api)
  ok(Bond.json(conn, 200, JSON.from({"status": "ok"})))
end

## The counts of every replica summed, as one scheduler's stats, with each replica's own under `replicas`. A
## replica that will not answer its status fails the whole scrape with its reason, as one scheduler's would. As
## Prometheus text when the request asks for it (`prometheus?`), with a sample per replica in place of the sums.
def metrics(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  as_text = try prometheus?(conn)
  on = replicas_on(api)
  states = JSON.array(on.map { |up| JSON.from(up) })
  if not ready?(api)
    return ok(scraped(conn, Prometheus.text(false, on, [], 0))) if as_text
    return ok(Bond.json(conn, 200, JSON.object({"ready": JSON.from(false), "replicas_ready": states})))
  end

  each: List[JSON.Value] = []
  case api.inference.snapshots.call()
    ok(found) -> each = found
    error(e) -> return ok(Bond.halt(conn, 503, e.message))
  end

  not_warmed = api.counters.get("not_warmed").unwrap_or(0)
  return ok(scraped(conn, Prometheus.text(true, on, each, not_warmed))) if as_text
  out = Metrics.combined(each).put("not_warmed_requests", JSON.from(not_warmed))
  ok(
    Bond.json(
      conn,
      200,
      JSON.object(out.put("ready", JSON.from(true)).put("replicas_ready", states).put("replicas", JSON.array(each))),
    ),
  )
end

# Whether `/metrics` answers Prometheus text: `?format=prometheus`, or no `format` and an `Accept` of a scraper.
def prometheus?(conn: Bond.Conn) -> Result[Bool]
  asked = (try Bond.query_params(conn)).get("format").unwrap_or([])
  return ok(Prometheus.accepted?(Bond.request_header(conn, "accept").unwrap_or(""))) if asked.empty?
  case asked[0]
    "prometheus" -> ok(true)
    "json" -> ok(false)
    _ -> Bond.bad_request("format is #{asked[0]}, needs json or prometheus")
  end
end

def scraped(conn: Bond.Conn, body: String) -> Bond.Conn
  Bond.header(Bond.text(conn, 200, body), "content-type", Prometheus.CONTENT_TYPE)
end

# Whether each replica has ended its warm-up, in order.
def replicas_on(api: Api) -> List[Bool]
  return case api.inference.replicas_ready
    some(read) -> read.call()
    none -> []
  end
end

## The shared budget and admission bounds of `api`, as the transport-neutral `Completion.Policy`.
def policy_of(api: Api) -> Completion.Policy
  Completion.Policy(
    default_max_tokens: api.inference.default_max_tokens,
    max_max_tokens: api.inference.max_max_tokens,
    max_positions: api.inference.max_positions,
    warmed_tokens: warmed_tokens_of(api),
  )
end

## The 503 of a request past the warmed tokens, counted once as `not_warmed_requests`.
def not_warmed(api: Api, prompt: Int, max_tokens: Int) -> String
  _ = api.counters.add("not_warmed", 1)
  Completion.warmed_message(api.inference.not_warmed, prompt, max_tokens, warmed_tokens_of(api))
end

def chat(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  return refusal(conn, 503, WARMING) if not ready?(api)

  body = try Bond.json_body(conn, ChatRequest.codec)
  return Bond.bad_request("n is not supported: this server answers once") if body.n.some?

  parsed = try bad_request("the body is not JSON", JSON.parse(try Bond.body_text(conn)))
  turns = try named(ChatRequestWire.turns(parsed))
  tools = try named(ChatRequestWire.tools(parsed))
  options = try generation(body.temperature, body.top_p, body.top_k, body.seed, try stop_list(parsed))
  thinking = try thinking_of(parsed)
  if not api.inference.thinks
    # a model that never reasons honours `false` as it is; only asking it to reason is refused
    if thinking == some(true)
      return Bond.bad_request(
        "chat_template_kwargs.enable_thinking is true, but the #{api.inference.template} template does not reason",
      )
    end

    thinking = none
  end

  policy = policy_of(api)
  max_tokens = api.inference.default_max_tokens
  case Completion.budget("max_tokens", body.max_tokens, policy)
    ok(n) -> max_tokens = n
    error(e) -> return Bond.bad_request(e.message)
  end

  try named(within_chars(turns, "the messages hold", tools))
  prompt = try named(prompt_for(api, turns, "the messages do not fit the chat template", "", tools, thinking))
  reply = Inference.open_reply(max_tokens)
  case admitted(api, policy, body.max_tokens, prompt.ids, max_tokens, options.sampling, reply)
    Admitted.Taken(n) -> max_tokens = n
    Admitted.Refused(status, message) -> return refusal(conn, status, message)
  end

  ident = Ident(
    id: "",
    created: Time.now_ms() / 1000,
    model: api.inference.model_name,
    prompt_tokens: prompt.ids.size,
    walk: reading_from(api, tools),
    think: prompt.think,
  )

  if body.stream == some(true)
    return stream_answer(api, conn, reply, ident, max_tokens, wants_usage(body), options.stop)
  end

  whole_answer(api, conn, reply, ident, max_tokens, options.stop)
end

# `POST /v1/responses`: the checks of `chat`, then the prompt, new or after the stored tokens of
# `previous_response_id` (only in the same client scope, and only for a family whose template names a turn end).
def responses(api: Api, conn: Bond.Conn) -> Result[Bond.Conn]
  return refusal(conn, 503, WARMING) if not ready?(api)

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
      if api.inference.turn_end.empty?
        return Bond.bad_request(
          "previous_response_id needs a template that continues a stored answer, the model's is " +
          api.inference.template,
        )
      end

      case Answer.stored(api.responses, id, scope)
        some(found) -> history = found.tokens
        none -> return ok(Bond.halt(conn, 404, "previous_response_id names no response of this client"))
      end

      closing = api.inference.turn_end
    none -> nil
  end

  made = try named(prompt_for(api, turns, "the input does not fit the chat template", closing))
  prompt = history + made.ids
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
    think: made.think,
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

# The prompt that the chat template makes of `turns` (with the reasoning turned on or off by `thinking`, none for the
# template's default), after `closing` (the text that ends a stored turn): the boundary's own refusal of a special
# token, of a turn the template cannot take (`fits` names it) or of a text it cannot encode, as the bad input it is.
# The error is plain: each route gives it its own shape.
def prompt_for(
  api: Api,
  turns: List[Inference.Turn],
  fits: String,
  closing: String = "",
  tools: List[Inference.Tool] = [],
  thinking: Optional[Bool] = none,
) -> Result[Prompt]
  special = api.inference.special_text.call(turns, tools)
  return error(special) if special != ""

  text = try tagged(fits, api.inference.apply.call(turns, tools, thinking))
  prompt = try tagged("the prompt is not encodable", api.inference.encode.call(closing + text))
  return error("the prompt encodes to no token") if prompt.empty?
  ok(Prompt(ids: prompt, think: Reasoning.think_of(api.inference.thinks, text)))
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

# The reading of tool calls, in the format of the family, in the answer to a request that offers `tools`, none when it
# offers none.
def reading_from(api: Api, tools: List[Inference.Tool]) -> Optional[ToolCalls.Walk]
  return none if tools.empty?
  some(ToolCalls.start(api.inference.calls, tools))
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
  return ok(anthropic_refusal(conn, 503, WARMING)) if not ready?(api)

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
  case admitted(api, policy, none, prompt.ids, max_tokens, options.sampling, reply)
    Admitted.Taken(n) -> max_tokens = n
    Admitted.Refused(400, message) -> return error(message)
    Admitted.Refused(status, message) -> return ok(anthropic_refusal(conn, status, message))
  end

  ident = Ident(
    id: "msg_#{OpenSSL.Random.hex(12)}",
    created: Time.now_ms() / 1000,
    model: api.inference.model_name,
    prompt_tokens: prompt.ids.size,
    wire: Wire.Anthropic,
    walk: reading_from(api, request.tools),
    think: prompt.think,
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
    ok(made) -> ok(Bond.json(conn, 200, JSON.from({"input_tokens": made.ids.size})))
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
def anthropic_prompt(api: Api, request: Anthropic.Request) -> Result[Prompt]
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

# `chat_template_kwargs.enable_thinking` of the parsed body: true or false, none when it or the object is absent
# or null.
def thinking_of(body: JSON.Value) -> Result[Optional[Bool]]
  kwargs = body.get("chat_template_kwargs")
  return ok(none) if not kwargs.ok? or kwargs.unwrap!.kind == "null"
  return Bond.bad_request("chat_template_kwargs is an object") if kwargs.unwrap!.kind != "object"

  found = kwargs.unwrap!.get("enable_thinking")
  return ok(none) if not found.ok? or found.unwrap!.kind == "null"
  return Bond.bad_request("chat_template_kwargs.enable_thinking is true or false") if found.unwrap!.kind != "bool"
  ok(some(try found.unwrap!.bool))
end

# The turns of the `input` of `body`: a text is one user turn; a list holds turns with a role and a text content, and
# the `reasoning` items of an earlier output, which are dropped (the templates drop the reasoning of past turns).
def input_turns(body: JSON.Value) -> Result[List[Inference.Turn]]
  input = try bad_request("input is missing", body.get("input"))
  return ok([Inference.Turn(role: "user", content: try input.string)]) if input.kind == "string"

  return Bond.bad_request("input is a text or a list of turns") if input.kind != "array"

  turns: List[Inference.Turn] = []
  for item in try input.list
    next if reasoning_item?(item)
    turns = turns.push(try bad_request("a turn of input", item_turn(item)))
  end

  return Bond.bad_request("input holds no turn") if turns.empty?
  ok(turns)
end

def reasoning_item?(item: JSON.Value) -> Bool
  kind = item.get("type")
  kind.ok? and kind.unwrap!.kind == "string" and kind.unwrap!.string.unwrap! == "reasoning"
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

# Waits for the first event: a `Failed` is a `failure_status`, a scheduler that does not answer a 504. The reply is
# closed, and the line of the request written, when it is refused.
def head_of(api: Api, conn: Bond.Conn, reply: Inference.Reply, ident: Ident, watch: DoneLine.Watch) -> Head
  case Inference.recv(reply, api.answer_timeout_ms)
    ok(first) ->
      case first
        Inference.Event.Failed(cause, message) ->
          Inference.close(reply)
          DoneLine.ended(watch, ident, reply, DoneLine.End(reason: DoneLine.failed(message), tokens: 0))
          Head.Refused(halted(conn, ident.wire, failure_status(cause), message))
        _ -> Head.Taken(first)
      end

    error(_) ->
      Inference.close(reply)
      DoneLine.ended(watch, ident, reply, DoneLine.End(reason: DoneLine.ERROR, tokens: 0))
      Head.Refused(halted(conn, ident.wire, 504, STALLED))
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
  watch = DoneLine.watch(api.log)
  case head_of(api, conn, reply, ident, watch)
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
        watch: DoneLine.begun(watch, first),
      )

      # Owning: the task owns `reply` and `events`, so a crash of the pump closes them and the response ends.
      Task.spawn_owning(&pump_events, pump_after(pump, first))
      ok(Bond.sse(conn, events))
  end
end

# How a whole answer ended, for its line.
def end_of(answer: Collection) -> DoneLine.End
  case answer
    Collection.Whole(done) -> DoneLine.End(reason: done.reason, tokens: done.generated.size)
    Collection.Refused(_, message, n) -> DoneLine.End(reason: DoneLine.failed(message), tokens: n)
    Collection.Stalled(n) -> DoneLine.End(reason: DoneLine.ERROR, tokens: n)
    Collection.Undecoded(_, n) -> DoneLine.End(reason: DoneLine.ERROR, tokens: n)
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
  watch = DoneLine.watch(api.log)
  case head_of(api, conn, reply, ident, watch)
    Head.Refused(refusal) -> ok(refusal)
    Head.Taken(first) ->
      watch = DoneLine.begun(watch, first)
      answer = collect(api.inference.decode, reply, first, max_tokens, stop)
      Inference.close(reply)
      ident = identified(api, ident)
      DoneLine.ended(watch, ident, reply, end_of(answer))
      case answer
        Collection.Whole(done) ->
          case ident.wire
            Wire.Responses ->
              kept(api.responses, ident, done.generated)
              ok(Bond.json(conn, 200, whole_response(ident, done)))
            Wire.Anthropic -> ok(Bond.json(conn, 200, whole_message(ident, done)))
            Wire.Chat -> ok(Bond.json(conn, 200, whole_completion(ident, done)))
          end

        Collection.Refused(cause, message, _) -> ok(halted(conn, ident.wire, failure_status(cause), message))
        Collection.Stalled(_) -> ok(halted(conn, ident.wire, 504, STALLED))
        Collection.Undecoded(message, _) -> ok(halted(conn, ident.wire, 500, message))
      end
  end
end
