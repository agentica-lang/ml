## The Qwen3 inference adapter of the `server` package: the `Inference` boundary over the Qwen3 chat template
## (`Chat`), the byte-level BPE tokenizer (`Bpe`) and the transformers scheduler (`Serving`) replicas. The HTTP
## adapter (`api`) runs through this alone; only `server` wiring and the compatibility delegates name the concrete
## pieces. Submission keeps the routes' failover: the replicas in turn from the next one, the first that takes the
## request answering on its reply, and only an immediate refusal falling over to the next (a `Failed` after a take is
## the stream's error event, never a retry). Status comes back as JSON snapshots in replica order, for the metrics sum.
##
## The stop words of a chat answer are the added tokens of the tokenizer that the family names (`Family.profile`).
## Absent tokens are absent stops. The tags that delimit the reasoning and the tool calls of a reply (`REPLY_TAGS`) are
## decoded as their text even where the tokenizer marks them special (the Qwen4 GGUF does), so that the routes can read
## them; every other special token is skipped, as before.

import Family from "family"
import Inference from "../inference"
import Reasoning from "../completion/reasoning"
import ToolCalls from "../completion/tool_calls"
import Sample from "pkg/transformers/sample"
import Serving from "pkg/transformers/serving"
import Stepping from "pkg/transformers/decode/stepping"
import Chat from "pkg/transformers/chat"
import Bpe from "pkg/transformers/tokenizer/bpe"

## The tags of a reply that its decoding keeps as text.
REPLY_TAGS = [Reasoning.OPEN, Reasoning.CLOSE, ToolCalls.OPEN, ToolCalls.CLOSE]

## The stop ids of `tok`: the added tokens whose content is a stop word of `family`.
def stop_ids(tok: Bpe.ByteLevelBpe, family: Family.Family) -> List[Int]
  words = Family.profile(family).stops
  ids: List[Int] = []
  for a in tok.added
    if words.include?(a.content)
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
  family: Family.Family,
  max_positions: Int,
  default_max_tokens: Int,
  max_max_tokens: Int,
  stop: Optional[List[Int]] = none,
) -> Inference.Inference
  decisions = Family.profile(family)
  ends = stop.unwrap_or(stop_ids(tok, family))
  not_warmed = Stepping.NOT_WARMED
  placed: ATS[String, Int] = ATS.new()
  tags = special_tags(tok)
  Inference.Inference(
    model_name: model_name,
    template: decisions.template,
    max_positions: max_positions,
    default_max_tokens: default_max_tokens,
    max_max_tokens: max_max_tokens,
    not_warmed: not_warmed,
    turn_end: decisions.turn_end,
    thinks: decisions.thinks,
    calls: decisions.calls,
    apply: ->(turns: List[Inference.Turn], tools: List[Inference.Tool], thinking: Optional[Bool]) {
      messages = turns.map do |t|
        Chat.Message(
          role: t.role,
          content: t.content,
          tool_calls: t.calls.map do |c| Chat.ToolCall(name: c.name, arguments: c.arguments) end,
        )
      end

      Chat.apply(decisions.template, messages, true, thinking, tools)
    },
    encode: ->(text: String) { Bpe.encode(tok, text) },
    decode: ->(ids: List[Int]) { decode_reply(tok, tags, ids) },
    special_text: ->(turns: List[Inference.Turn], tools: List[Inference.Tool]) { special_text(tok, turns, tools) },
    submit: ->(prompt: List[Int], max_tokens: Int, sampling: Optional[Sample.Sampling], reply: Inference.Reply) {
      submit(servers, placed, ends, prompt, max_tokens, sampling, reply)
    },
    snapshots: -> { snapshots(servers) },
    replicas_ready: some(-> { servers.map { |s| !s.prepared.empty? } }),
  )
end

private

# The text of the ids of a reply: `Bpe.decode`, with the special tokens of `tags` (by id) written as their text.
def decode_reply(tok: Bpe.ByteLevelBpe, tags: Map[Int, String], ids: List[Int]) -> Result[String]
  return Bpe.decode(tok, ids) if tags.empty?
  pieces: List[String] = []
  run: List[Int] = []
  for id in ids
    case tags.get(id)
      some(tag) ->
        pieces = pieces.push(try Bpe.decode(tok, run)).push(tag)
        run = []
      none -> run = run.push(id)
    end
  end

  ok(pieces.push(try Bpe.decode(tok, run)).join(""))
end

# The special tokens of `tok` that are reply tags, by id: the ones `Bpe.decode` would skip.
def special_tags(tok: Bpe.ByteLevelBpe) -> Map[Int, String]
  tags: Map[Int, String] = {}
  for a in tok.added
    if a.special and REPLY_TAGS.include?(a.content)
      tags = tags.put(a.id, a.content)
    end
  end

  tags
end

## Why `turns` and `tools` cannot be encoded as they are: a text that holds the text of a control token of the
## tokenizer (`<|im_start|>`) would become its id, so a client could write the template's markers. A control token is
## one marked special or written `<|...|>` (`control?` of `qwen3_gguf`: a converter may mark a marker as user defined).
## The texts are the contents, the names and arguments of the calls, and the tools. Empty when none does. The tags that
## Qwen3 lists as added tokens that are not special (`<tool_call>`, `<tool_response>`, `<think>`) are allowed: a reply
## that is text holding one (a block that is not a call) comes back to the server in the next request, and a client
## says the same with the roles and calls it controls. The policy is the one of every route. Where the tokenizer marks
## the reply tags (`REPLY_TAGS`) special (Qwen4), the content of an assistant turn may still hold them: the server
## decodes them as their text, so a reply that holds one (a block that is not a call) comes back as it was made, and
## encoding it gives the ids the model wrote.
def special_text(tok: Bpe.ByteLevelBpe, turns: List[Inference.Turn], tools: List[Inference.Tool]) -> String
  control = tok.added.select { |a| a.special or (a.content.start_with?("<|") and a.content.end_with?("|>")) }
  for m in turns
    texts = [m.content] + m.calls.map do |c| c.name + JSON.encode(JSON.object(c.arguments)) end
    guarded = control
    if m.role == "assistant"
      guarded = control.select { |a| not REPLY_TAGS.include?(a.content) }
    end

    for a in guarded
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
    last = Serving.submit(servers[(first + k) % n], prompt, max_tokens, stop, reply.chan, sampling, some(reply.cached))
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
