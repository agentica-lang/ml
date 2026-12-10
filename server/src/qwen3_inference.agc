## The Qwen3 inference adapter of the `server` package: the `Inference` boundary over the Qwen3 chat template
## (`Chat`), the byte-level BPE tokenizer (`Bpe`) and the transformers scheduler (`Serving`) replicas. The HTTP
## adapter (`api`) runs through this alone; only `server` wiring and the compatibility delegates name the concrete
## pieces. Submission keeps the routes' failover: the replicas in turn from the next one, the first that takes the
## request answering on its reply, and only an immediate refusal falling over to the next (a `Failed` after a take is
## the stream's error event, never a retry). Status comes back as JSON snapshots in replica order, for the metrics sum.
##
## The stop words of a chat answer are the added tokens of the tokenizer: the end of the assistant's turn, and the end
## of the text. Absent tokens are absent stops.

import Inference from "inference"
import Sample from "pkg/transformers/sample"
import Serving from "pkg/transformers/serving"
import Stepping from "pkg/transformers/stepping"
import Chat from "pkg/transformers/chat"
import Bpe from "pkg/transformers/tokenizer/bpe"

## The text that closes the assistant turn of a stored response, for the models of the qwen3 template.
TURN_END = "<|im_end|>\n"

## The stop words of a chat answer, as added tokens of the tokenizer.
STOP_WORDS = ["<|im_end|>", "<|endoftext|>"]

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

## The `Inference` boundary over `servers` with `tok`: `stop` defaults to the tokenizer's end tokens (a caller that
## scripts the scheduler, as the stop-first test does, names its own). The placement counter is the adapter's own: the
## routes keep theirs for requests and warmed refusals only.
def from_servers(
  servers: List[Serving.Server],
  tok: Bpe.ByteLevelBpe,
  model_name: String,
  model_type: String,
  max_positions: Int,
  default_max_tokens: Int,
  max_max_tokens: Int,
  stop: Optional[List[Int]] = none,
) -> Inference.Inference
  ends = stop.unwrap_or(stop_ids(tok))
  not_warmed = Stepping.NOT_WARMED
  turn_end = ""
  if model_type == "qwen3" or model_type == "qwen3_moe"
    turn_end = TURN_END
  end

  placed: ATS[String, Int] = ATS.new()
  Inference.Inference(
    model_name: model_name,
    model_type: model_type,
    max_positions: max_positions,
    default_max_tokens: default_max_tokens,
    max_max_tokens: max_max_tokens,
    not_warmed: not_warmed,
    turn_end: turn_end,
    capacity: ->(message: String) { Serving.capacity?(message) or message.include?(not_warmed) },
    apply: ->(turns: List[Inference.Turn], tools: List[Inference.Tool]) {
      messages = turns.map do |t|
        Chat.Message(
          role: t.role,
          content: t.content,
          tool_calls: t.calls.map do |c| Chat.ToolCall(name: c.name, arguments: c.arguments) end,
        )
      end

      Chat.apply(model_type, messages, true, none, tools)
    },
    encode: ->(text: String) { Bpe.encode(tok, text) },
    decode: ->(ids: List[Int]) { Bpe.decode(tok, ids) },
    special_text: ->(turns: List[Inference.Turn], tools: List[Inference.Tool]) { special_text(tok, turns, tools) },
    submit: ->(prompt: List[Int], max_tokens: Int, sampling: Optional[Sample.Sampling], reply: Inference.Reply) {
      submit(servers, placed, ends, prompt, max_tokens, sampling, reply)
    },
    snapshots: -> { snapshots(servers) },
  )
end

private

## Why `turns` and `tools` cannot be encoded as they are: a text that holds the text of a control token of the
## tokenizer (`<|im_start|>`) would become its id, so a client could write the template's markers. A control token is
## one marked special or written `<|...|>` (`control?` of `qwen3_gguf`: a converter may mark a marker as user defined).
## The texts are the contents, the names and arguments of the calls, and the tools. Empty when none does. The tags that
## Qwen3 lists as added tokens that are not special (`<tool_call>`, `<tool_response>`, `<think>`) are allowed: a reply
## that is text holding one (a block that is not a call) comes back to the server in the next request, and a client
## says the same with the roles and calls it controls. The policy is the one of every route.
def special_text(tok: Bpe.ByteLevelBpe, turns: List[Inference.Turn], tools: List[Inference.Tool]) -> String
  control = tok.added.select { |a| a.special or (a.content.start_with?("<|") and a.content.end_with?("|>")) }
  for m in turns
    texts = [m.content] + m.calls.map do |c| c.name + JSON.encode(JSON.object(c.arguments)) end
    for a in control
      for t in texts
        return "a message holds #{a.content}, the text of a special token" if t.include?(a.content)
      end
    end
  end

  for tool in tools
    encoded = JSON.encode(JSON.object(tool))
    for a in control
      return "a tool holds #{a.content}, the text of a special token" if encoded.include?(a.content)
    end
  end

  ""
end

## Submits to the replicas in turn, from the next one: the first that takes the request answers on `reply`, and the
## error of the last one when none takes it (every queue full, or every scheduler stopped).
def submit(
  servers: List[Serving.Server],
  placed: ATS[String, Int],
  stop: List[Int],
  prompt: List[Int],
  max_tokens: Int,
  sampling: Optional[Sample.Sampling],
  reply: Inference.Reply,
) -> Result[Void]
  n = servers.size
  first = placed.add("placed", 1)
  last: Result[Void] = error("serving: no replica")
  for k in 0...n
    last = Serving.submit(servers[(first + k) % n], prompt, max_tokens, stop, reply.chan, sampling)
    return last if last.ok?
  end

  last
end

## Each replica's status as JSON, in order; the first refusal to answer is the error.
def snapshots(servers: List[Serving.Server]) -> Result[List[JSON.Value]]
  each: List[JSON.Value] = []
  for s in servers
    case Serving.stats(s)
      ok(stats) -> each = each.push(JSON.from(stats))
      error(e) -> return error(e.message)
    end
  end

  ok(each)
end
