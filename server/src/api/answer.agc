## What an answer is, apart from the route that asks for it and the stream that carries it: the constants the readers of
## an answer share (`PIECE_WAIT_MS`, `REPLACEMENT`, `STALLED`), its name (`Ident`, `Turn`, `Wire`), the events of a whole
## answer read into text, ids and a reason (`collect`, `Collected`, `Collection`, `failure_status`), the JSON body of a
## whole answer in each wire (`whole_completion`, `whole_response`, `whole_message`, each with the reasoning of the
## reply apart from its answer: `Reasoning`), and the response and the turn the
## store keeps (`response`, `completed_response`, `kept`, `stored`, `Stored`). The builders (`response`, `item_id`,
## `completed_response`) are shared with the stream relay. It names neither the routes nor `Api`, so `api.agc` imports
## it and not the other way round.

import Anthropic from "anthropic"
import CompletionStream from "../completion/stream"
import Inference from "../inference"
import Reasoning from "../completion/reasoning"
import ToolCalls from "../completion/tool_calls"
import Cache from "std/cache"

## How long a read of the next event waits once the head of a stream is out: every wait after the head is bounded.
PIECE_WAIT_MS = 60_000

## The replacement character `Bpe.decode` writes for bytes that are not complete UTF-8 yet: held back, never edited.
REPLACEMENT = String.from_code(65533)

# What a scheduler that stopped answering is called: a 504 before the head, the same after it in a whole answer.
STALLED = "the scheduler did not answer"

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

# The wire an answer is spelled in: a chat completion, a response, or an Anthropic message.
enum Wire
  Chat
  Responses
  Anthropic
end

# What names an answer: its id (a chat answer has none until its first event is in; the routes build it), when it
# was made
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
  ## Where the reply starts, in or out of a block of reasoning.
  think: Reasoning.Think = Reasoning.Think.Never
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
# answering, or its ids do not decode; the last three with how many tokens had come.
enum Collection
  Whole(Collected)
  Refused(Inference.Cause, String, Int)
  Stalled(Int)
  Undecoded(String, Int)
end

# The status of a sequence that the scheduler failed for `cause`: a 503 for a capacity refusal, a 500 otherwise.
def failure_status(cause: Inference.Cause) -> Int
  case cause
    Inference.Cause.Capacity -> 503
    Inference.Cause.Other -> 500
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
) -> Collection
  stream = CompletionStream.empty(max_tokens)
  event = first
  while true
    case event
      Inference.Event.Token(id) ->
        stream = CompletionStream.push(stream, id)
        # without a stop string the text is decoded once, at the end; with one, after each token, as a stream does
        if not stop.empty?
          case CompletionStream.emit_stopping(decode, REPLACEMENT, stop, stream.sent, stream.generated, false)
            ok(owed) ->
              stream = CompletionStream.advanced(stream, owed)
              return whole(stream, owed, "stop") if owed.stopped
            error(e) -> return Collection.Undecoded(e.message, stream.generated.size)
          end
        end

      Inference.Event.Done ->
        case CompletionStream.emit_stopping(decode, REPLACEMENT, stop, stream.sent, stream.generated, true)
          ok(owed) ->
            why = CompletionStream.finish_text(CompletionStream.reason(max_tokens, owed.count))
            if owed.stopped
              why = "stop"
            end

            return whole(stream, owed, why)
          error(e) -> return Collection.Undecoded(e.message, stream.generated.size)
        end

      Inference.Event.Failed(cause, message) -> return Collection.Refused(cause, message, stream.generated.size)
    end

    case Inference.recv(reply, PIECE_WAIT_MS)
      ok(next) -> event = next
      error(_) -> return Collection.Stalled(stream.generated.size)
    end
  end

  Collection.Stalled(stream.generated.size)
end

# The status of a response that ended for `reason`: `incomplete` when the budget cut it.
def response_status(reason: String) -> String
  return "incomplete" if reason == "length"
  "completed"
end

# The response object of an answer that ended: its `reasoning` item when it has reasoning, its message with the whole
# text, and the usage.
def completed_response(
  ident: Ident,
  text: String,
  reasoning: String,
  completion_tokens: Int,
  status: String,
) -> JSON.Value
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

  output = [JSON.object(message)]
  if not reasoning.empty?
    thought = {
      "type": JSON.from("reasoning"),
      "id": JSON.from(reasoning_id(ident)),
      "summary": JSON.array([]),
      "content": JSON.from([{"type": JSON.from("reasoning_text"), "text": JSON.from(reasoning)}]),
    }

    output = [JSON.object(thought)] + output
  end

  response(ident, status, output, some(JSON.object(usage)))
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

# The id of the `reasoning` item of a response.
def reasoning_id(ident: Ident) -> String = "rs_#{ident.id.slice(5, ident.id.length - 5)}"

# The `response` of a whole Responses answer.
def whole_response(ident: Ident, done: Collected) -> JSON.Value
  split = Reasoning.split(done.text, ident.think, true)
  completed_response(ident, split.answer, split.reasoning, done.generated.size, response_status(done.reason))
end

# The `chat.completion` of a whole chat answer: its reasoning, its text and calls, why it ended, and the usage.
def whole_completion(ident: Ident, done: Collected) -> JSON.Value
  split = Reasoning.split(done.text, ident.think, true)
  found = reading(ident, split.answer)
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
  if not split.reasoning.empty?
    message = message.with(reasoning_content: JSON.Field.Value(split.reasoning))
  end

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

# The `message` of a whole Anthropic answer.
def whole_message(ident: Ident, done: Collected) -> JSON.Value
  split = Reasoning.split(done.text, ident.think, true)
  Anthropic.message(
    ident.id,
    ident.model,
    split.reasoning,
    reading(ident, split.answer),
    done.reason,
    done.matched,
    ident.prompt_tokens,
    done.generated.size,
  )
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

# The stored response `id` when it belongs to `scope`. A response of another scope is as absent as an unknown one.
def stored(responses: Optional[Cache.Store], id: String, scope: String) -> Optional[Stored]
  case responses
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

private

# The wire shape of a whole chat answer: its one message and choice, and the usage.
struct Message
  role: String
  content: JSON.Field[String]
  reasoning_content: JSON.Field[String] = JSON.Field.Absent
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

# The parts of the whole answer `text`: the text, or, when the request offered tools, what `ToolCalls` reads in it.
def reading(ident: Ident, text: String) -> List[ToolCalls.Part]
  case ident.walk
    some(walk) -> ToolCalls.advance(walk, text, true).parts
    none ->
      return [] if text.empty?
      [ToolCalls.Part.Text(text)]
  end
end

# The whole answer of `stream`, whose text is what `owed` sent, ended for `reason`.
def whole(stream: CompletionStream.Stream, owed: CompletionStream.Owed, reason: String) -> Collection
  Collection.Whole(Collected(text: owed.sent, generated: stream.generated, reason: reason, matched: owed.matched))
end
