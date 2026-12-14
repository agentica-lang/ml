## The chat template of the Qwen2.5, Qwen3, Qwen3.5 and Qwen4 MoE instruct models and of LFM3 (ChatML), as text:
## what Hugging Face's `apply_chat_template` makes of the same messages (`test/chat_golden.py`; with tools for Qwen3,
## Qwen4 MoE and LFM3 only). The text goes through the tokenizer, which knows `<|im_start|>` and `<|im_end|>`.

import Unicode from "tokenizer/unicode"
import Pyjson from "chat/pyjson"

## What the Qwen3.5 template writes for an image of a message: put it in the `content` where the image goes. The
## tokenizer makes three ids of it (`<|vision_start|>`, `<|image_pad|>`, `<|vision_end|>`), and `Mrope.expand` gives
## the middle one the tokens of the image. It is only text: a `content` that holds it has an image, whoever wrote it (the
## system message refuses it), and the `qwen2` and `qwen3` templates, which have no images, write it as the tags it is.
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"

## What the SmolVLM template writes for an image of a message: put it in the `content` where the image goes. The
## tokenizer makes one id of it (`<image>`), and `SmolVlmPrompt.expand` gives the tokens of the image's tiles.
SMOLVLM_IMAGE = "<image>"

## One turn: `role` is `system`, `user` or `assistant` (and `tool` for Qwen3, Qwen4 MoE and LFM3; LFM3 also reads the
## `thinking`).
struct Message
  role: String
  content: String
  ## The reasoning of an assistant message, as the template's `thinking` (LFM3).
  thinking: Optional[String] = none
  ## The calls of an assistant message (Qwen3, Qwen4 MoE and LFM3).
  tool_calls: List[ToolCall] = []
  ## The id of the call a `tool` message answers: consecutive answers with one id are one `<tool_response>` (LFM3;
  ## Qwen3 does not read it).
  tool_call_id: String = ""
end

## A call of a tool: its name and its arguments in the order given.
struct ToolCall
  name: String
  arguments: Map[String, JSON.Value] = {}
end

## An assistant message of qwen3 cut at its last `</think>`.
struct Reply
  reasoning: String
  content: String
end

## The prompt of `messages` for the model family of `model_type` (`qwen2`, `qwen3`, `qwen3_moe` (`qwen3`'s template),
## `qwen3_5`, `qwen4_moe`, `lfm3`, `idefics3` or `llama`, the `model_type` of its `config.json`). With
## `add_generation_prompt` it ends with the opening of the assistant's turn.
## `qwen3_moe` is an alias of `qwen3`: it holds for the template of the original `Qwen/Qwen3-30B-A3B` (revision
## `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, equal to that of `Qwen/Qwen3-0.6B` at `c1899de289a0`); the `-2507`
## checkpoints may have another one.
## `enable_thinking` (Qwen3, Qwen3.5 and Qwen4 MoE) decides whether that turn opens with `<think>` (`some(true)`) or with
## an empty think block, so the model answers without thinking (`some(false)`). Left at `none` it is what Hugging Face's
## template does when it is not told: thinking for `qwen3` and `qwen4_moe`, no thinking for `qwen3_5` (whose template
## thinks only when the option is exactly true).
## `reasoning_effort` (`qwen4_moe` only: `"xhigh"`, `"high"`, `"low"` or `"off"`, defaulting to `"high"`) sets the
## leading `"Reasoning effort is set to <effort>."` system turn and controls whether the generation prompt closes
## `<think>` (`"off"`). `enable_thinking: some(false)` sets effort to `"off"`, and conflicting combinations with
## `reasoning_effort` are errors.
##
## `qwen3` (and so `qwen3_moe`) takes `tools` (each a tool as the template reads it, usually `{"type": "function",
## "function": {"name": ..., "description": ..., "parameters": ...}}`, written with `json.dumps(ensure_ascii=False)`
## into the `<tools>` of the system turn), the `tool_calls` of an assistant message (written as `<tool_call>` blocks
## after its text, whose `arguments` are the object's JSON) and `tool` messages (the answers, grouped in one `user`
## turn of `<tool_response>` blocks). `qwen2` has the same in its own template and takes none of it here.
##
## `qwen2` puts "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." as the system turn when the first
## message is not one, and writes every message as it is (a `<think>` in one is text). `qwen3` puts none, and reads an
## assistant message as the template does: the text before a `</think>` is its reasoning and the text after it, without
## its leading newlines, its content. After the last user message the reasoning stays, in a think block (empty for the
## message that ends the conversation); before it the reasoning is dropped.
##
## `qwen3_5` trims every message, wants the system message first, puts a think block in every assistant message after
## the last user message (empty or not) and none in the earlier ones, and ends the prompt with `<think>\n` under
## `some(true)` or with the empty think block otherwise. It is an error to have no user message (a tool answer is not
## one). An image is `IMAGE` in the `content` of a user or an assistant message, not of the system one.
##
## `qwen4_moe` (`Qwen/Qwen4-35B-A3B` `tokenizer-compat/chat_template.jinja`) always opens with a system turn
## `"Reasoning effort is set to <effort>."`, keeps `system` and `user` contents verbatim (an image is `IMAGE`), trims
## every `assistant` message with `strip` and writes `<think></think>` before its content, and ends with
## `<|im_start|>assistant\n<think>` (or `<think></think>` when effort is `"off"`) when `add_generation_prompt` is
## true. Assistant `content` containing `<think>` or `</think>` is refused (reasoning history must be removed by the
## caller). With `tools` the system turn goes on with a `# Tools` section (each tool as `tojson` writes it, wrapped in
## `{"type": "function", "function": ...}` unless it is so already) and how to call; the calls of an assistant message
## follow its trimmed content as `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n
## </tool_call>` blocks (a text value as it is, any other as `tojson`), and a `tool` message is a turn of the role `tool`
## whose content ends with a line break. The answers keep their order: the template only reorders them by the ids of
## the calls, which a `ToolCall` has none of. Tokenizing the rendered string matches `tokenizer-compat`, and its token
## ids can differ from the official Qwen4 encoder (`allow_special=false`) when message content contains special-token
## text.
##
## `lfm3` (`LiquidAI/LFM3-1.7B`) starts with `<|startoftext|>`, takes `tools` (each a function as the template reads it:
## `{"name": ..., "description": ..., "parameters": ...}`, or that under a `function` key) into the system turn, writes
## the calls of an assistant message and the answers of `tool` messages, and thinks unless `enable_thinking` is
## `some(false)`. An assistant message keeps its reasoning (`thinking`, or an empty think block) after the last user
## message, or in every message with `preserve_thinking`; before it the text up to a `</think>` is dropped.
## `lfm3` writes any role as it is, as its template does.
##
## `idefics3` (SmolVLM) starts with `<|im_start|>` once, writes each message as its role with a capital (`User`,
## `Assistant`, `System`), a colon, the content and `<end_of_utterance>` with a newline, and ends the prompt with
## `Assistant:`. Its template takes a list of parts for a message with images and `content` is the text of that list,
## `SMOLVLM_IMAGE` where an image goes: a content that starts with the image has no space after the colon
## (`User:<image>What is it?`), any other has one (`User: What is in <image>?`), and an empty content is an error (the
## template reads its first part). No message is trimmed and the roles are the three below, in any order.
##
## `llama` (Llama 3.x) starts with `<|begin_of_text|>`, writes each message as
## `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`, and ends with
## `<|start_header_id|>assistant<|end_header_id|>\n\n` when `add_generation_prompt` is true.
##
## Formats plain text matching Hugging Face `apply_chat_template` without stripping control tokens from `content`.
##
## Errors: no messages, a role other than the three, a `tool` role (except for `qwen3`, `qwen4_moe` and `lfm3`),
## `enable_thinking: some(false)` for `qwen2`, `idefics3` and `llama`, `reasoning_effort` for a template other than
## `qwen4_moe` or with an unknown or conflicting value, tools, calls or a `tool_call_id` for a template other than
## `qwen3`'s, `qwen4_moe`'s and `lfm3`'s,
## and `preserve_thinking` or reasoning for a template other than `lfm3`'s.
def apply(
  model_type: String,
  messages: List[Message],
  add_generation_prompt: Bool = true,
  enable_thinking: Optional[Bool] = none,
  tools: List[Map[String, JSON.Value]] = [],
  preserve_thinking: Bool = false,
  reasoning_effort: Optional[String] = none,
) -> Result[String]
  if model_type == "qwen3_moe"
    return apply("qwen3", messages, add_generation_prompt, enable_thinking, tools, preserve_thinking, reasoning_effort)
  end

  if not ["qwen2", "qwen3", "qwen3_5", "qwen4_moe", "lfm3", "idefics3", "llama"].include?(model_type)
    return error(
      "no chat template for model_type #{model_type}, only qwen2, qwen3, qwen3_moe, qwen3_5, qwen4_moe, lfm3, " +
      "idefics3 and llama",
    )
  end

  return error("a conversation needs at least one message") if messages.empty?
  if reasoning_effort.some? and model_type != "qwen4_moe"
    return error("reasoning_effort is an option of qwen4_moe, not of #{model_type}")
  end

  if model_type == "lfm3"
    return lfm3(messages, tools, add_generation_prompt, enable_thinking.unwrap_or(true), preserve_thinking)
  end

  tooled = model_type == "qwen3" or model_type == "qwen4_moe"
  if (not tools.empty? and not tooled) or preserve_thinking or messages.any? { |m| lfm3_only?(m, tooled) }
    return error(
      "tools, tool calls, reasoning fields and preserve_thinking are options of lfm3 " +
      "(tools and calls also of qwen3 and qwen4_moe)",
    )
  end

  if (model_type == "qwen2" or model_type == "idefics3" or model_type == "llama") and enable_thinking == some(false)
    return error("enable_thinking is an option of qwen3, qwen3_5 and qwen4_moe, not of #{model_type}")
  end

  thinking = enable_thinking.unwrap_or(model_type != "qwen3_5")

  for m in messages
    return error("tools are not supported: a message with the role tool") if m.role == "tool" and not tooled

    if m.role != "system" and m.role != "user" and m.role != "assistant" and not (tooled and m.role == "tool")
      return error("a message role is system, user or assistant, got #{m.role}")
    end
  end

  return qwen35(messages, add_generation_prompt, thinking) if model_type == "qwen3_5"
  if model_type == "qwen4_moe"
    return qwen4_moe(messages, tools, add_generation_prompt, enable_thinking, reasoning_effort)
  end

  return idefics3(messages, add_generation_prompt) if model_type == "idefics3"
  return llama(messages, add_generation_prompt) if model_type == "llama"

  last_user = last_user_index(messages)
  text = ""
  if not tools.empty?
    text = tools_turn(messages[0], tools)
  elsif messages[0].role == "system"
    text = turn("system", messages[0].content)
  elsif model_type == "qwen2"
    text = turn("system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
  end

  for i in 0...messages.size
    next if i == 0 and messages[0].role == "system"
    m = messages[i]
    if m.role == "assistant" and model_type == "qwen3"
      reply = split_reply(m.content)
      if i > last_user and (i == messages.size - 1 or not reply.reasoning.empty?)
        thought = "<think>\n#{strip_newlines(reply.reasoning)}\n</think>\n\n"
        text = (
          text +
          "<|im_start|>assistant\n#{thought}#{trim_start(reply.content)}#{call_blocks(m, reply.content)}<|im_end|>\n"
        )
      else
        text = text + "<|im_start|>assistant\n#{reply.content}#{call_blocks(m, reply.content)}<|im_end|>\n"
      end
    elsif m.role == "tool"
      text = text + tool_turn(messages, i)
    else
      text = text + turn(m.role, m.content)
    end
  end

  if add_generation_prompt
    text = text + "<|im_start|>assistant\n"
    if not thinking
      text = text + "<think>\n\n</think>\n\n"
    end
  end

  ok(text)
end

private

CONTINUE_TAG = "CONTINUE_FINAL_MESSAGE_TAG "

TOOLS_HEAD = (
  "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with " +
  "function signatures within <tools></tools> XML tags:\n<tools>"
)

TOOLS_TAIL = (
  "\n</tools>\n\nFor each function call, return a json object with function name and arguments within " +
  "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n" +
  "</tool_call>"
)

QWEN4_TOOLS_HEAD = (
  "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with " +
  "function signatures within <tools></tools> XML tags:\n<tools>\n"
)

QWEN4_TOOLS_TAIL = (
  "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n" +
  "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>"
)

def lfm3_only?(m: Message, tooled: Bool) -> Bool
  return m.thinking.some? if tooled
  m.thinking.some? or not m.tool_calls.empty? or not m.tool_call_id.empty?
end

## The system turn of qwen3 with `tools`: the system message, if `first` is one, then the tools and how to call them.
def tools_turn(first: Message, tools: List[Map[String, JSON.Value]]) -> String
  head = ""
  if first.role == "system"
    head = first.content + "\n\n"
  end

  lines = tools.map { |t| "\n" + Pyjson.dumps(JSON.object(t)) }.join("")
  "<|im_start|>system\n#{head}#{TOOLS_HEAD}#{lines}#{TOOLS_TAIL}<|im_end|>\n"
end

## The `<tool_call>` blocks that follow the text of an assistant message of qwen3, the first after a line break only
## when there is text.
def call_blocks(m: Message, content: String) -> String
  text = ""
  for i in 0...m.tool_calls.size
    if i > 0 or not content.empty?
      text = text + "\n"
    end

    call = m.tool_calls[i]
    arguments = Pyjson.dumps(JSON.object(call.arguments))
    text = text + "<tool_call>\n{\"name\": \"#{call.name}\", \"arguments\": #{arguments}}\n</tool_call>"
  end

  text
end

## A `tool` message of qwen3: one `<tool_response>` in the `user` turn that the first of a run of them opens and the
## last closes.
def tool_turn(messages: List[Message], i: Int) -> String
  text = ""
  if i == 0 or messages[i - 1].role != "tool"
    text = "<|im_start|>user"
  end

  text = text + "\n<tool_response>\n#{messages[i].content}\n</tool_response>"
  if i == messages.size - 1 or messages[i + 1].role != "tool"
    text = text + "<|im_end|>\n"
  end

  text
end

def llama(messages: List[Message], add_generation_prompt: Bool) -> Result[String]
  text = "<|begin_of_text|>"
  for m in messages
    text = text + "<|start_header_id|>#{m.role}<|end_header_id|>\n\n#{m.content}<|eot_id|>"
  end

  if add_generation_prompt
    text = text + "<|start_header_id|>assistant<|end_header_id|>\n\n"
  end

  ok(text)
end

## The prompt of the Qwen3.5 template: no tools; an image is the text `IMAGE`.
def idefics3(messages: List[Message], add_generation_prompt: Bool) -> Result[String]
  text = "<|im_start|>"
  for m in messages
    return error("a message of idefics3 needs content (the template reads its first part)") if m.content.empty?
    colon = ": "
    if m.content.start_with?(SMOLVLM_IMAGE)
      colon = ":"
    end

    text = text + "#{capital(m.role)}#{colon}#{m.content}<end_of_utterance>\n"
  end

  if add_generation_prompt
    text = text + "Assistant:"
  end

  ok(text)
end

def capital(role: String) -> String = role.slice(0, 1).upcase + role.slice(1, role.size - 1)

def qwen35(messages: List[Message], add_generation_prompt: Bool, thinking: Bool) -> Result[String]
  query = -1
  for i in 0...messages.size
    if messages[i].role == "user" and not tool_text?(strip(messages[i].content))
      query = i
    end
  end

  return error("no user query found in the messages") if query < 0
  text = ""
  for i in 0...messages.size
    m = messages[i]
    content = strip(m.content)
    if m.role == "system"
      return error("the system message must be the first one") if i != 0
      return error("a system message cannot contain images") if content.include?(IMAGE)
      text = text + turn("system", content)
    elsif m.role == "user"
      text = text + turn("user", content)
    else
      reply = split_reply(content)
      if i > query
        thought = "<think>\n#{strip(reply.reasoning)}\n</think>\n\n"
        text = text + "<|im_start|>assistant\n#{thought}#{reply.content}<|im_end|>\n"
      else
        text = text + turn("assistant", reply.content)
      end
    end
  end

  if add_generation_prompt
    text = text + "<|im_start|>assistant\n<think>\n"
    if not thinking
      text = text + "\n</think>\n\n"
    end
  end

  ok(text)
end

def qwen4_moe(
  messages: List[Message],
  tools: List[Map[String, JSON.Value]],
  add_generation_prompt: Bool,
  enable_thinking: Optional[Bool],
  reasoning_effort: Optional[String],
) -> Result[String]
  effort = try qwen4_effort(enable_thinking, reasoning_effort)
  system = "Reasoning effort is set to #{effort}."
  if not tools.empty?
    system = system + "\n\n" + qwen4_tools(tools)
  end

  text = turn("system", system)
  for m in messages
    if m.role == "assistant"
      if m.content.include?("<think>") or m.content.include?("</think>")
        return error(
          "qwen4_moe assistant content must not include <think> or </think>: remove reasoning history first",
        )
      end

      text = text + "<|im_start|>assistant\n<think></think>#{strip(m.content)}#{qwen4_calls(m.tool_calls)}<|im_end|>\n"
    elsif m.role == "tool"
      text = text + "<|im_start|>tool\n#{m.content}\n<|im_end|>\n"
    else
      text = text + turn(m.role, m.content)
    end
  end

  if add_generation_prompt
    text = text + "<|im_start|>assistant\n<think>"
    if effort == "off"
      text = text + "</think>"
    end
  end

  ok(text)
end

# The `# Tools` section of the system turn of qwen4_moe: each tool as a function, then how to call one.
def qwen4_tools(tools: List[Map[String, JSON.Value]]) -> String
  lines = tools.map { |t| Pyjson.dumps(JSON.object(qwen4_function(t))) + "\n" }.join("")
  QWEN4_TOOLS_HEAD + lines + QWEN4_TOOLS_TAIL
end

# A tool as qwen4_moe writes it: as it is when it is `{"type": "function", "function": ...}`, else its
# function wrapped.
def qwen4_function(tool: Map[String, JSON.Value]) -> Map[String, JSON.Value]
  function = tool.get("function")
  case function
    some(f) ->
      return tool if tool.get("type") == some(JSON.from("function"))
      {"type": JSON.from("function"), "function": f}
    none -> {"type": JSON.from("function"), "function": JSON.object(tool)}
  end
end

# The `<tool_call>` blocks of the calls of an assistant message of qwen4_moe, with nothing between them.
def qwen4_calls(calls: List[ToolCall]) -> String
  blocks = calls.map do |call|
    parameters = call.arguments.keys.map do |key|
      "<parameter=#{key}>\n#{qwen4_value(call.arguments[key])}\n</parameter>\n"
    end

    "<tool_call>\n<function=#{call.name}>\n#{parameters.join("")}</function>\n</tool_call>"
  end

  blocks.join("")
end

# A value of a call as qwen4_moe writes it: a text as it is, any other as `tojson`.
def qwen4_value(value: JSON.Value) -> String
  case JSON.node(value)
    JSON.Node.String(s) -> s
    _ -> Pyjson.dumps(value)
  end
end

def qwen4_effort(enable_thinking: Optional[Bool], reasoning_effort: Optional[String]) -> Result[String]
  if reasoning_effort.some? and not ["xhigh", "high", "low", "off"].include?(reasoning_effort.unwrap!)
    return error("unexpected reasoning_effort #{reasoning_effort.unwrap!}, expected xhigh, high, low or off")
  end

  case enable_thinking
    none -> ok(reasoning_effort.unwrap_or("high"))
    some(thinking) ->
      if thinking
        if reasoning_effort == some("off")
          return error("conflicting thinking settings: enable_thinking=true with reasoning_effort=off")
        end

        ok(reasoning_effort.unwrap_or("high"))
      else
        if reasoning_effort.some? and reasoning_effort != some("off")
          return error(
            "conflicting thinking settings: enable_thinking=false with reasoning_effort=#{reasoning_effort.unwrap!}",
          )
        end

        ok("off")
      end
  end
end

## Python's `str.strip()`, which jinja's `|trim` calls: White_Space and U+001C to U+001F off both ends.
def strip(text: String) -> String
  chars = Unicode.codepoints(text)
  start = 0
  stop = chars.size
  while start < stop and blank?(chars[start])
    start += 1
  end

  while stop > start and blank?(chars[stop - 1])
    stop -= 1
  end

  Unicode.text_of(Unicode.span(chars, start, stop))
end

def blank?(c: Int) -> Bool = Unicode.space?(c) or (c >= 28 and c <= 31)

def turn(role: String, content: String) -> String = "<|im_start|>#{role}\n#{content}<|im_end|>\n"

## An assistant message of qwen3 as its template splits it at the last `</think>`.
def split_reply(text: String) -> Reply
  return Reply(reasoning: "", content: text) if not text.include?("</think>")

  parts = text.split("</think>")
  opened = trim_end(parts[0]).split("<think>")
  reasoning = ""
  if not opened.empty?
    reasoning = trim_start(opened[opened.size - 1])
  end

  Reply(reasoning: reasoning, content: trim_start(parts[parts.size - 1]))
end

def trim_start(text: String) -> String
  start = 0
  while start < text.size and text.slice(start, 1) == "\n"
    start += 1
  end

  text.slice(start, text.size - start)
end

def trim_end(text: String) -> String
  stop = text.size
  while stop > 0 and text.slice(stop - 1, 1) == "\n"
    stop -= 1
  end

  text.slice(0, stop)
end

def strip_newlines(text: String) -> String = trim_end(trim_start(text))

## A user message that carries a tool's answer, which the template does not count as the user's turn.
def tool_answer?(m: Message) -> Bool = tool_text?(m.content)

def tool_text?(content: String) -> Bool
  content.start_with?("<tool_response>") and content.end_with?("</tool_response>")
end

## The index of the last `user` message that is not a tool answer, or the last message when there is none (as the
## template does).
def last_user_index(messages: List[Message]) -> Int
  found = messages.size - 1
  for i in 0...messages.size
    if messages[i].role == "user" and not tool_answer?(messages[i])
      found = i
    end
  end

  found
end

## The prompt of LFM3's template.
def lfm3(
  messages: List[Message],
  tools: List[Map[String, JSON.Value]],
  add_generation_prompt: Bool,
  thinking: Bool,
  preserve_thinking: Bool,
) -> Result[String]
  turns = messages
  system = ""
  if messages[0].role == "system"
    system = messages[0].content
    turns = messages.drop(1)
  end

  lines: List[String] = []
  for tool in tools
    case try tool_line(tool)
      some(line) -> lines = lines.push(line)
      none -> 0
    end
  end

  if not lines.empty?
    if not system.empty?
      system = system + "\n\n"
    end

    system = system + "<tools>\n" + lines.join("\n") + "\n</tools>"
  end

  text = "<|startoftext|>"
  if not system.empty?
    text = text + turn("system", system)
  end

  last_user = -1
  for i in 0...turns.size
    if turns[i].role == "user"
      last_user = i
    end
  end

  answers: List[String] = []
  for i in 0...turns.size
    m = turns[i]
    items = answer_items(m)
    if joined_answer?(turns, i)
      answers = answers + items
    elsif m.role == "assistant"
      text = text + "<|im_start|>assistant\n" + assistant_text(m, preserve_thinking or i > last_user)
    elsif m.role == "tool"
      text = text + "<|im_start|>tool\n" + tool_response(m, answers) + "<|im_end|>\n"
      answers = []
    else
      text = text + turn(m.role, m.content)
    end
  end

  if add_generation_prompt
    text = text + "<|im_start|>assistant\n<think>"
    if not thinking
      text = text + "</think>"
    end
  end

  ok(text)
end

## The text of a tool as the template writes it, or none for a tool with `defer_loading`.
def tool_line(tool: Map[String, JSON.Value]) -> Result[Optional[String]]
  fn = tool
  if tool.key?("function")
    case JSON.node(tool["function"])
      JSON.Node.Object(fields) -> fn = fields
      _ -> return error("the function of a tool is not an object")
    end
  end

  return ok(none) if try deferred?(tool) or try deferred?(fn)

  ok(some(Pyjson.dumps(JSON.object(fn.delete("defer_loading")))))
end

## Whether a tool has `defer_loading: true`; a value that is not a Boolean is an error.
def deferred?(fields: Map[String, JSON.Value]) -> Result[Bool]
  case fields.get("defer_loading")
    some(v) -> JSON.bool(v)
    none -> ok(false)
  end
end

## The text of a `tool` message as a list item for a joined answer: none for an empty one.
def answer_items(m: Message) -> List[String]
  return [] if m.role != "tool" or m.content.empty?
  [m.content]
end

## Whether a `tool` message is the start or the middle of answers to one call, which are written as one.
def joined_answer?(turns: List[Message], i: Int) -> Bool
  m = turns[i]
  return false if m.role != "tool" or m.tool_call_id.empty? or i + 1 >= turns.size
  turns[i + 1].role == "tool" and turns[i + 1].tool_call_id == m.tool_call_id
end

## The `<tool_response>` of a message: its content, or the joined `pending` answers and its own when some are pending.
def tool_response(m: Message, pending: List[String]) -> String
  return "<tool_response>\n#{(pending + answer_items(m)).join("\n")}\n</tool_response>" if not pending.empty?

  return m.content if m.content.include?("<tool_response>")
  "<tool_response>\n#{m.content}\n</tool_response>"
end

## An assistant turn after its `<|im_start|>assistant\n`.
def assistant_text(m: Message, keep_thinking: Bool) -> String
  text = ""
  if keep_thinking
    case m.thinking
      some(thought) -> text = "<think>#{thought}</think>"
      none -> text = unthought(m.content)
    end
  end

  content = m.content
  if not keep_thinking
    if content.include?("</think>")
      parts = content.split("</think>")
      content = strip(parts[parts.size - 1])
    end

    content = "<think></think>" + content
  end

  continued = content.end_with?(CONTINUE_TAG)
  if continued
    content = content.slice(0, content.size - CONTINUE_TAG.size)
  end

  text = text + content + m.tool_calls.map { |c| call_text(c) }.join("\n\n")
  if continued
    text = text + CONTINUE_TAG
  end

  text + "<|im_end|>\n"
end

def call_text(call: ToolCall) -> String
  text = "<tool_call>\n<function=#{call.name}>\n"
  for name in call.arguments.keys
    text = text + "<parameter=#{name}>\n#{argument_text(call.arguments[name])}\n</parameter>\n"
  end

  text + "</function>\n</tool_call>"
end

## A string as it is, anything else as `json.dumps(ensure_ascii=False)` writes it.
def argument_text(value: JSON.Value) -> String
  case JSON.node(value)
    JSON.Node.String(s) -> s
    _ -> Pyjson.dumps(value)
  end
end

## The empty think block of a message that has no reasoning and none in its text.
def unthought(content: String) -> String
  return "" if content.include?("</think>")
  "<think></think>"
end
