## The `asr/` package: Whisper's model forward over `tensor/`, `nn/` and
## `hub/`, loaded from a Hugging Face checkpoint (`asr/DESIGN.md`).
##
## `encode` turns a log-mel batch into the encoder output; `decode` turns
## token ids and that output into logits; `listen` and `step` decode one token
## at a time with a KV cache; `transcribe` runs the log-mel frontend
## (`mel.agc`), the encoder and greedy decoding (`greedy.agc`) on audio of any
## length, in windows of 30 s that seek. Inference only. On `Ggml` each stage
## and each step is one compiled graph of the model's tensors as trace
## constants. `Config`, `Model`, `config`, `open`, `load`, `EPS` and `PREFIX` are defined in `model.agc`; `Kv`, `Cache`,
## `Heard`, `Forward`, `Grown`, `Stepped`, `Picked`, `Stamps`, `Advanced`, `step_inputs` and `cache_over` in
## `step_cache.agc`; `features`, `encode`, `decode` and `close_model` in `stages.agc`. All are exported here.

import Backend from "backend"
import StepCache from "step_cache"
import Greedy from "greedy"
import Padded from "pkg/nn/kv"
import Nn from "pkg/nn/nn"
import Lifted from "lifted"
import Mel from "mel"
import Plans from "plans"
import Stages from "stages"
import Whisper from "model"
import Tensor from "pkg/tensor/tensor"
import Tokenizer from "tokenizer"
import Trace from "pkg/tensor/trace"

export Whisper.EPS
export Whisper.PREFIX
export Whisper.Config
export Whisper.Model
export Whisper.config
export Whisper.open
export Whisper.load
export StepCache.Kv
export StepCache.Cache
export StepCache.Heard
export StepCache.Forward
export StepCache.Grown
export StepCache.Stepped
export StepCache.Picked
export StepCache.Stamps
export StepCache.Advanced
export StepCache.step_inputs
export StepCache.cache_over
export Stages.features
export Stages.encode
export Stages.decode
export Stages.close_model

## What `transcribe` does.
struct Options
  ## The language code, such as `es`; none detects it.
  language: Optional[String] = none
  ## Translate to English instead of transcribing.
  translate: Bool = false
  ## Timestamp tokens, and the segments they give.
  timestamps: Bool = true
  ## At most this many tokens after the prompt, at least 1; none decodes up to
  ## `max_target_positions`, as Hugging Face's `max_length` (448 for
  ## Whisper) does. OpenAI's `sample_len` is 224.
  max_tokens: Optional[Int] = none
  ## Audio over one window only: at most this many windows, at least 1; none is
  ## `2 * ceil(frames / window) + 2`, which a transcription that seeks normally
  ## never reaches (a window that advances less than half of itself on average
  ## does), so it stops a model that hallucinates (`Transcript.truncated`).
  max_windows: Optional[Int] = none
end

struct Transcript
  text: String
  language: String
  ## The softmax of `language` over the language tokens, one decoder step
  ## after `<|startoftranscript|>`; 1.0 when `Options.language` named it.
  language_probability: Float
  ## The ids emitted after the prompt, without `<|endoftext|>`. Over 30 s, the
  ## ids of the segments of every window, each window with its own timestamps.
  tokens: List[Int]
  ## Over 30 s, the times are from the start of the audio.
  segments: List[Greedy.Segment]
  ## OpenAI's `avg_logprob`: the log-probabilities of the emitted tokens and
  ## `<|endoftext|>` under the rules, summed, over `tokens.size + 1`. Over 30 s,
  ## summed over the windows, each one decoded to its end.
  avg_logprob: Float
  ## OpenAI's `no_speech_prob`: the softmax of the logits after
  ## `<|startoftranscript|>` at `<|nospeech|>` (0.0 without that token); over
  ## 30 s, that of the first window.
  no_speech_prob: Float
  ## Audio over one window only: true when `Options.max_windows` ran out before
  ## the end of the audio, so the transcript stops short of it.
  truncated: Bool = false
end

## The empty cache over `audio`, the `[1, frames, d_model]` output of
## `encode`: the cross-attention keys and values of every decoder block.
def listen(m: Whisper.Model, audio: Tensor.Tensor) -> Result[StepCache.Cache]
  heard = Tensor.shape(audio)
  if heard.size != 3 or heard[0] != 1 or heard[2] != m.config.d_model
    return error("listen needs audio [1, frames, #{m.config.d_model}] from encode, got #{heard}")
  end

  cross: List[StepCache.Heard] = []
  for i in 0...m.decoder.size
    case Stages.run(
      m,
      [audio],
      ->(model: Whisper.Model, xs: List[Tensor.Tensor]) { split_heads(model.decoder[i], xs[0]) },
    )
      ok(kv) -> cross = cross.push(StepCache.Heard(key: kv[0], value: kv[1]))
      error(e) ->
        Backend.close(cross.flat_map { |h| [h.key, h.value] })
        return error(e)
    end
  end

  ok(StepCache.Cache(cross: cross, own: [], length: 0, graphs: {}))
end

## `ids` fed after the tokens of `cache`: the logits of the last one, as
## `decode` gives them, and the cache that holds them all. Only an empty
## cache takes several ids at once (a prompt). The new cache's self-attention
## keys and values are new tensors: on libtorch the caller closes the old
## ones once it has no use for them (`transcribe` does).
##
## `spare` are the keys and values (`kept`) of a cache the caller is done with, that the step takes over: on `Ggml`, when
## they have the shape of the new ones, it writes them there instead of making new tensors, and otherwise it closes
## them. They must not be part of `cache`.
def step(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: List[Int],
  spare: List[Tensor.Tensor] = [],
) -> Result[StepCache.Stepped]
  try guard(checked(m, cache, ids), spare)
  backend = Tensor.backend(m.tokens.table)
  if Backend.compiled(backend)
    a = try advance(m, cache, ids, none, spare, none)
    read = System.Profile.measure("ml.readback") do floats(a.first) end
    Backend.close([a.first])
    case read
      ok(logits) -> return ok(StepCache.Stepped(logits: logits, cache: a.cache))
      error(e) ->
        StepCache.finish(a.cache)
        return error(e)
    end
  end

  Backend.close(spare)
  # The arena keeps the new keys and values alone (the libtorch ops are
  # `AN_FRESH`), so the step's intermediates die with it.
  grown: Result[StepCache.Grown] = Native.arena do
    f = try forward(m, cache, try ids_of(ids, backend))
    ok(StepCache.Grown(logits: try floats(f.logits), own: f.own))
  end

  g = try grown
  ok(
    StepCache.Stepped(
      logits: g.logits,
      cache: StepCache.Cache(cross: cache.cross, own: g.own, length: cache.length + ids.size, graphs: {}),
    ),
  )
end

## `step` for greedy decoding: the id with the largest logit once `mask` (`[vocab_size]`, `F32`: 0 for a token that
## may be emitted, `Greedy.FORBIDDEN` for one that may not) is added, the first one on a tie, and its log-probability
## under the masked logits. On `Ggml` the choice runs in the step's graph, so only those two numbers leave the device,
## not the logits. With `stamps` the timestamp rules are applied too (`Greedy.allowed` with `timestamps`), in the graph.
## `spare` is as for `step`.
def step_pick(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: List[Int],
  mask: Tensor.Tensor,
  spare: List[Tensor.Tensor] = [],
  stamps: Optional[StepCache.Stamps] = none,
) -> Result[StepCache.Picked]
  try guard(checked(m, cache, ids), spare)
  backend = Tensor.backend(m.tokens.table)
  want = [m.config.vocab_size]
  if Tensor.shape(mask) != want or Tensor.dtype(mask) != Tensor.Dtype.F32
    Backend.close(spare)
    return error("step_pick needs an F32 mask of #{want}, got #{Tensor.shape(mask)}")
  end

  case stamps
    some(st) ->
      if (
        Tensor.shape(st.state) != [4] or
        Tensor.dtype(st.state) != Tensor.Dtype.F32 or
        Tensor.backend(st.state) != backend
      )
        Backend.close(spare)
        return error("step_pick needs an F32 state of [4] on the model's backend, got #{Tensor.shape(st.state)}")
      end

    none -> nil
  end

  if Backend.compiled(backend)
    a = try advance(m, cache, ids, some(mask), spare, stamps)
    read = System.Profile.measure("ml.readback") do floats(a.first) end
    Backend.close([a.first])
    case read
      ok(pair) ->
        case chosen_id(pair[0], want[0])
          ok(id) -> return ok(StepCache.Picked(id: id, logprob: pair[1], cache: a.cache))
          error(e) ->
            StepCache.finish(a.cache)
            return error(e)
        end

      error(e) ->
        StepCache.finish(a.cache)
        return error(e)
    end
  end

  Backend.close(spare)
  grown: Result[StepCache.Grown] = Native.arena do
    f = try forward(m, cache, try ids_of(ids, backend))
    pair = try floats(try picked(try scored(f.logits, mask, stamps)))
    ok(StepCache.Grown(logits: pair, own: f.own))
  end

  g = try grown
  id = try chosen_id(g.logits[0], want[0])
  ok(
    StepCache.Picked(
      id: id,
      logprob: g.logits[1],
      cache: StepCache.Cache(cross: cache.cross, own: g.own, length: cache.length + ids.size, graphs: {}),
    ),
  )
end

## The text of `pcm` (16 kHz mono samples, about -1..1): the log-mel, the
## encoder and greedy decoding at temperature 0 with OpenAI's rules (`Greedy`).
## Without a language in `options`, one decoder step after
## `<|startoftranscript|>` picks the likeliest language token.
##
## Audio over one window (30 s for Whisper) is read as OpenAI's `transcribe`
## and Hugging Face's long-form `generate` do: the log-mel of the whole clip is
## computed once, the first window is its first 30 s, and each next window
## starts where the last timestamp of the one before said the segments end (at
## the end of the window when it ends with a lone timestamp). Every window is
## decoded alone, with no previous text in its prompt, and the language is the
## one of the first window. It needs `options.timestamps`.
def transcribe(
  m: Whisper.Model,
  tok: Tokenizer.Tokenizer,
  pcm: List[Float32],
  options: Options = Options(),
) -> Result[Transcript]
  frames = 2 * m.config.max_source_positions
  window = frames * HOP
  return error("transcribe needs samples, got none") if pcm.empty?
  longer = pcm.size >= window + HOP
  if longer and not options.timestamps
    return error(
      "transcribe needs timestamps for more than #{window / SAMPLE_RATE} s, got #{pcm.size / SAMPLE_RATE} s",
    )
  end

  if tok.vocab_size != m.config.vocab_size
    return error("the tokenizer has #{tok.vocab_size} ids and the model #{m.config.vocab_size}")
  end

  case options.max_tokens
    some(n) -> return error("transcribe needs max_tokens >= 1, got #{n}") if n < 1
    none -> nil
  end

  case options.max_windows
    some(n) -> return error("transcribe needs max_windows >= 1, got #{n}") if n < 1
    none -> nil
  end

  # A named language and the job are checked before the audio costs anything.
  _ = try Tokenizer.prompt(tok, options.language, job(options), options.timestamps)
  # On libtorch the call runs in a task of its own: when it ends, the task
  # closes what it opened, the encoder output and the cache included.
  call = Task.spawn do
    case longer
      true -> sought(m, tok, pcm, options, frames)
      _ -> decoded(m, tok, pcm, options, frames)
    end
  end

  Task.await(call)
end

## The scores a step picks from: `logits` with `mask` added, and with `stamps` Whisper's timestamp rules as
## `Greedy.allowed` applies them, built from `Greedy.state`'s four numbers: the timestamps below the first one that may
## come, all of them, the text tokens before `eot`, and (for the first token) the text tokens and the timestamps after
## `max_initial` are forbidden; and when the timestamps together are likelier than the best text token, no text token
## may come. A forbidden id adds `FORBIDDEN`, so the score is never above what the host's `FORBIDDEN` replaces.
def scored(logits: Tensor.Tensor, mask: Tensor.Tensor, stamps: Optional[StepCache.Stamps]) -> Result[Tensor.Tensor]
  v = Tensor.shape(mask)[0]
  x = try Tensor.add(try Tensor.reshape(logits, [v]), mask)
  case stamps
    none -> ok(x)
    some(st) ->
      r = st.rules
      dtype = Tensor.dtype(logits)
      backend = Tensor.backend(logits)
      ids = try Tensor.to_dtype(try Tensor.arange(0, v, 1, Tensor.Dtype.I32, backend), dtype)
      one = try Tensor.full([v], Tensor.Values.Float(1.0), dtype, backend)
      zero = try Tensor.full([v], Tensor.Values.Float(0.0), dtype, backend)
      text = try below(ids, r.timestamp_begin)
      stamp = try Tensor.sub(one, text)
      early = try Tensor.to_dtype(try Tensor.lt(ids, try state_at(st.state, 0, v)), dtype)
      late = try Tensor.sub(one, try below(ids, r.timestamp_begin + r.max_initial + 1))
      banned = try Tensor.add(
        try Tensor.add(try Tensor.mul(stamp, early), try Tensor.mul(stamp, try state_at(st.state, 1, v))),
        try Tensor.add(
          try Tensor.mul(try state_at(st.state, 2, v), try below(ids, r.eot)),
          try Tensor.mul(try state_at(st.state, 3, v), try Tensor.add(text, late)),
        ),
      )

      forbidden = try Tensor.full([v], Tensor.Values.Float(Greedy.FORBIDDEN), dtype, backend)
      x = try Tensor.add(x, try Tensor.mul(try Tensor.to_dtype(try Tensor.lt(zero, banned), dtype), forbidden))
      begin = r.timestamp_begin
      spoken = try Tensor.slice(x, [0], [begin])
      stamps_x = try Tensor.slice(x, [begin], [v])
      top = try Tensor.max(stamps_x, some([0]), true)
      sum = try Tensor.sum(
        try Tensor.exp(try Tensor.sub(stamps_x, try Tensor.broadcast_to(top, [v - begin]))),
        some([0]),
        true,
      )

      together = try Tensor.add(top, try Tensor.log(sum))
      likelier = try Tensor.to_dtype(try Tensor.lt(try Tensor.max(spoken, some([0]), true), together), dtype)
      cut = try Tensor.mul(try Tensor.mul(try Tensor.broadcast_to(likelier, [v]), text), forbidden)
      Tensor.add(x, cut)
  end
end

## The id and the log-probability of the likeliest token of `scores`, as `[2]` floats (the id is exact in F32 below
## 2^24): the first id of the maximum, found as `v` minus the largest of `v - id` over the ids that hold it, and
## `log(sum(exp(x - max)))` for the log-probability of the maximum, which is its negative.
def picked(scores: Tensor.Tensor) -> Result[Tensor.Tensor]
  v = Tensor.shape(scores)[0]
  dtype = Tensor.dtype(scores)
  backend = Tensor.backend(scores)
  top = try Tensor.broadcast_to(try Tensor.max(scores, some([0]), true), [v])
  hit = try Tensor.to_dtype(try Tensor.eq(scores, top), dtype)
  ids = try Tensor.to_dtype(try Tensor.arange(0, v, 1, Tensor.Dtype.I32, backend), dtype)
  count = try Tensor.full([v], Tensor.Values.Float(v.to_f), dtype, backend)
  best = try Tensor.max(try Tensor.mul(hit, try Tensor.sub(count, ids)), some([0]), true)
  id = try Tensor.sub(try Tensor.full([1], Tensor.Values.Float(v.to_f), dtype, backend), best)
  total = try Tensor.sum(try Tensor.exp(try Tensor.sub(scores, top)), some([0]), true)
  Tensor.concat([id, try Tensor.neg(try Tensor.log(total))], 0)
end

private

## 16 kHz audio, and one log-mel frame every 160 samples (`mel.agc`).
SAMPLE_RATE = 16000
HOP = 160

## What greedy decoding chose: the ids after the prompt (without `eot`) and the sum of their log-probabilities,
## `eot`'s included.
struct Decided
  tokens: List[Int]
  logprob: Float
end

## What one window of audio gave: the language, the probability of the language token, `no_speech_prob`, and what
## greedy decoding chose.
struct Spoken
  language: String
  probability: Float
  no_speech: Float
  decided: Decided
end

## `transcribe` of up to one window, once its arguments are checked. Each step's self-attention keys and values are
## closed once the next step replaced them, so a call holds one cache at a time.
def decoded(
  m: Whisper.Model,
  tok: Tokenizer.Tokenizer,
  pcm: List[Float32],
  options: Options,
  frames: Int,
) -> Result[Transcript]
  mel = try Stages.features(m, pcm, frames)
  audio = try Stages.encode(m, mel)
  Backend.close([mel])
  spoken = try speak(m, tok, audio, options, options.language, true)
  emitted = spoken.decided.tokens
  average = spoken.decided.logprob / (emitted.size + 1).to_f
  duration = pcm.size.to_f / SAMPLE_RATE.to_f
  ok(
    Transcript(
      text: try Tokenizer.decode(tok, emitted),
      language: spoken.language,
      language_probability: spoken.probability,
      tokens: emitted,
      segments: try Greedy.segments(tok, emitted, duration, average),
      avg_logprob: average,
      no_speech_prob: spoken.no_speech,
    ),
  )
end

## `transcribe` of more than one window: the log-mel of the whole of `pcm`, then a window at a time from `seek`, in
## frames: the next 30 s of it, padded with zeros when fewer remain (Hugging Face pads the features, not the audio),
## decoded as `decoded` does, and `seek` moves on as `Greedy.window` says, for at most the budget of windows. The language
## is detected in the first window and kept; the segments' times are the window's plus its start.
def sought(
  m: Whisper.Model,
  tok: Tokenizer.Tokenizer,
  pcm: List[Float32],
  options: Options,
  frames: Int,
) -> Result[Transcript]
  total = pcm.size / HOP
  everything = try Mel.features(pcm, m.config.num_mel_bins, total, Tensor.backend(m.tokens.table), none)
  known = options.language
  budget = options.max_windows.unwrap_or(2 * ((total + frames - 1) / frames) + 2)
  windows = 0
  first: Optional[Spoken] = none
  tokens: List[Int] = []
  segments: List[Greedy.Segment] = []
  logprob = 0.0
  count = 0
  seek = 0
  while seek < total and windows < budget
    windows += 1
    size = [frames, total - seek].min.unwrap!
    mel = try cut(everything, seek, size, frames)
    audio = try Stages.encode(m, mel)
    Backend.close([mel])
    spoken = try speak(m, tok, audio, options, known, first.none?)
    emitted = spoken.decided.tokens
    average = spoken.decided.logprob / (emitted.size + 1).to_f
    found = try Greedy.window(tok, emitted, size, average)
    start = (seek.to_f * Greedy.STEP) / 2.0
    for s in found.segments
      segments = segments.push(s.with(start: start + s.start, stop: start + s.stop))
    end

    tokens = tokens + found.kept
    logprob += spoken.decided.logprob
    count += emitted.size + 1
    seek += found.advance
    known = some(spoken.language)
    if first.none?
      first = some(spoken)
    end
  end

  Backend.close([everything])
  head = first.unwrap!
  ok(
    Transcript(
      text: try Tokenizer.decode(tok, tokens),
      language: head.language,
      language_probability: head.probability,
      tokens: tokens,
      segments: segments,
      avg_logprob: logprob / count.to_f,
      no_speech_prob: head.no_speech,
      truncated: seek < total,
    ),
  )
end

## The window `[1, mels, frames]` of the log-mel `everything` `[1, mels, total]` from frame `seek`, `size` frames of it,
## then zeros up to `frames`. On `Ggml` a graph of its own, which is not kept: it differs for every `seek`.
def cut(everything: Tensor.Tensor, seek: Int, size: Int, frames: Int) -> Result[Tensor.Tensor]
  if not Backend.compiled(Tensor.backend(everything))
    return Native.arena do windowed(everything, seek, size, frames) end
  end

  out = try Trace.eval_many(
    [everything],
    ->(xs: List[Tensor.Tensor]) { ok([try windowed(xs[0], seek, size, frames)]) },
    false,
  )

  ok(out[0])
end

def windowed(everything: Tensor.Tensor, seek: Int, size: Int, frames: Int) -> Result[Tensor.Tensor]
  mels = Tensor.shape(everything)[1]
  part = try Tensor.slice(everything, [0, 0, seek], [1, mels, seek + size])
  return ok(part) if size == frames
  zeros = try Tensor.full(
    [1, mels, frames - size],
    Tensor.Values.Float(0.0),
    Tensor.dtype(everything),
    Tensor.backend(everything),
  )

  Tensor.concat([part, zeros], 2)
end

## The language, the no-speech probability and the greedy decoding of one window of `audio` (the output of `encode`,
## which it closes). `known` is the language, none to detect it. `read` is whether to read the step after `sot` alone
## (the language and `no_speech_prob`): only the first window of a clip does.
def speak(
  m: Whisper.Model,
  tok: Tokenizer.Tokenizer,
  audio: Tensor.Tensor,
  options: Options,
  known: Optional[String],
  read: Bool,
) -> Result[Spoken]
  cache = try listen(m, audio)
  Backend.close([audio])
  language = known.unwrap_or("en")
  probability = 1.0
  no_speech = 0.0
  detect = known == none and tok.multilingual
  # One step after `sot` alone, only when something reads its logits.
  if detect or (read and tok.no_speech != none)
    first = try step(m, cache, [tok.sot])
    Backend.close(StepCache.kept(first.cache))
    case tok.no_speech
      some(id) -> no_speech = Greedy.probability(first.logits, id)
      none -> nil
    end

    if detect
      scores = tok.languages.map { |l| first.logits[l.id] }
      best = Greedy.pick(scores)
      language = tok.languages[best].code
      probability = Greedy.probability(scores, best)
    end
  end

  prompt = try Tokenizer.prompt(tok, some(language), job(options), options.timestamps)
  rules = Greedy.rules(tok, m.config.suppress_tokens, m.config.begin_suppress_tokens, options.timestamps)
  limit = m.config.max_target_positions - prompt.size
  limit = [limit, options.max_tokens.unwrap_or(limit)].min.unwrap!
  decided = try decide(m, tok, rules, cache, prompt, limit)
  Backend.close(cache.cross.flat_map { |h| [h.key, h.value] })
  ok(Spoken(language: language, probability: probability, no_speech: no_speech, decided: decided))
end

## Greedy decoding of up to `limit` ids after `prompt`, with the rules `rules`. On `Ggml` the choice, timestamp rules
## included, is made in each step's graph (`step_pick`), and only an id and a log-probability leave the device;
## elsewhere the logits come back to `Greedy`.
def decide(
  m: Whisper.Model,
  tok: Tokenizer.Tokenizer,
  rules: Greedy.Rules,
  cache: StepCache.Cache,
  prompt: List[Int],
  limit: Int,
) -> Result[Decided]
  backend = Tensor.backend(m.tokens.table)
  emitted: List[Int] = []
  logprob = 0.0
  spent: List[Tensor.Tensor] = []
  if Backend.compiled(backend)
    size = m.config.vocab_size
    first = try masked(Greedy.mask(rules, size, true), backend)
    rest = try masked(Greedy.mask(rules, size, false), backend)
    picked = try guard(pick_next(m, rules, cache, prompt, first, [], emitted), [first, rest])
    while emitted.size < limit
      logprob += picked.logprob
      break if picked.id == tok.eot
      emitted = emitted.push(picked.id)
      break if emitted.size == limit
      next = try abandon(
        pick_next(m, rules, picked.cache, [picked.id], rest, spent, emitted),
        picked.cache,
        [first, rest],
      )

      spent = StepCache.kept(picked.cache)
      picked = next
    end

    StepCache.finish(picked.cache)
    Backend.close(spent)
    Backend.close([first, rest])
    return ok(Decided(tokens: emitted, logprob: logprob))
  end

  stepped = try step(m, cache, prompt)
  while emitted.size < limit
    allowed = Greedy.allowed(rules, stepped.logits, emitted)
    id = Greedy.pick(allowed)
    logprob += Greedy.log_probability(allowed, id)
    break if id == tok.eot
    emitted = emitted.push(id)
    break if emitted.size == limit
    next = try abandon(step(m, stepped.cache, [id], spent), stepped.cache, [])
    spent = StepCache.kept(stepped.cache)
    stepped = next
  end

  StepCache.finish(stepped.cache)
  Backend.close(spent)
  ok(Decided(tokens: emitted, logprob: logprob))
end

## `step_pick` with the timestamp rules of `rules`, if it has them, over the tokens `emitted` so far.
def pick_next(
  m: Whisper.Model,
  rules: Greedy.Rules,
  cache: StepCache.Cache,
  ids: List[Int],
  mask: Tensor.Tensor,
  spare: List[Tensor.Tensor],
  emitted: List[Int],
) -> Result[StepCache.Picked]
  return step_pick(m, cache, ids, mask, spare) if not rules.timestamps
  state = try guard(masked(Greedy.state(rules, emitted), Tensor.backend(mask)), spare)
  got = step_pick(m, cache, ids, mask, spare, some(StepCache.Stamps(rules: rules, state: state)))
  Backend.close([state])
  got
end

## `r`, finishing `cache` and closing `held` first when it is an error.
def abandon[T](r: Result[T], cache: StepCache.Cache, held: List[Tensor.Tensor]) -> Result[T]
  case r
    ok(v) -> ok(v)
    error(e) ->
      StepCache.finish(cache)
      Backend.close(held)
      error(e)
  end
end

## `r`, closing `held` first when it is an error.
def guard[T](r: Result[T], held: List[Tensor.Tensor]) -> Result[T]
  case r
    ok(v) -> ok(v)
    error(e) ->
      Backend.close(held)
      error(e)
  end
end

def masked(values: List[Float], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  Tensor.from_list(values.map { |x| Tensor.Values.Float(x) }, [values.size], Tensor.Dtype.F32, backend)
end

def job(options: Options) -> Tokenizer.Job
  return Tokenizer.Job.Translate if options.translate
  Tokenizer.Job.Transcribe
end

## The cross-attention key and value of `block` over the encoder output `audio`, each `[1, heads, frames, head_width]`.
def split_heads(block: Nn.DecoderBlock, audio: Tensor.Tensor) -> Result[List[Tensor.Tensor]]
  a = block.cross_attention
  ok([try by_head(try Nn.dense(a.key, audio), a.heads), try by_head(try Nn.dense(a.value, audio), a.heads)])
end

## `x` `[1, n, d]` as `[1, heads, n, d / heads]`.
def by_head(x: Tensor.Tensor, heads: Int) -> Result[Tensor.Tensor]
  shape = Tensor.shape(x)
  Tensor.permute(try Tensor.reshape(x, [1, shape[1], heads, shape[2] / heads]), [0, 2, 1, 3])
end

## The forward of the integer ids `ids` (`[n]`) after the tokens of `cache`.
## With `slots`, the cache is padded (`Ggml`): the new rows are written at
## their positions, and the mask hides the later positions and the padding.
def forward(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: Tensor.Tensor,
  slots: Optional[Padded.Slots] = none,
) -> Result[StepCache.Forward]
  n = Tensor.shape(ids)[0]
  d = m.config.d_model
  rows = try Nn.embedding(m.tokens, ids)
  positions = case slots
    some(s) -> try Nn.embedding(m.decoder_positions, s.positions)
    none -> try Tensor.slice(m.decoder_positions.table, [cache.length, 0], [cache.length + n, d])
  end

  h = try Tensor.reshape(try Tensor.add(rows, positions), [1, n, d])
  mask: Optional[Tensor.Tensor] = none
  spread: Optional[Tensor.Tensor] = none
  case slots
    some(s) ->
      mask = some(try Padded.padded_mask(s, Tensor.dtype(h)))
      spread = some(try Padded.spread_of(s, Tensor.dtype(h)))
    none ->
      if n > 1
        mask = some(try Nn.causal_mask(n, Tensor.dtype(h), Tensor.backend(h)))
      end
  end

  keys: List[Tensor.Tensor] = []
  values: List[Tensor.Tensor] = []
  own: List[StepCache.Kv] = []
  for i in 0...m.decoder.size
    block = m.decoder[i]
    a = block.self_attention
    x = try Nn.layer_norm(block.norm1, h)
    k = try Nn.dense(a.key, x)
    v = try Nn.dense(a.value, x)
    keys = keys.push(k)
    values = values.push(v)
    case spread
      some(p) ->
        mine: Optional[StepCache.Kv] = none
        if i < cache.own.size
          mine = some(cache.own[i])
        end

        k = try Padded.written(mine.map { |kv| kv.key }, k, p, 1)
        v = try Padded.written(mine.map { |kv| kv.value }, v, p, 1)
      none ->
        if cache.length > 0
          k = try Tensor.concat([cache.own[i].key, k], 1)
          v = try Tensor.concat([cache.own[i].value, v], 1)
        end
    end

    own = own.push(StepCache.Kv(key: k, value: v))
    h = try Tensor.add(
      h,
      try Nn.dense(a.output, try Tensor.multi_head_attention(try Nn.dense(a.query, x), k, v, a.heads, mask)),
    )

    c = block.cross_attention
    x = try Nn.layer_norm(block.norm2, h)
    heard = try Tensor.attention(
      try by_head(try Nn.dense(c.query, x), c.heads),
      cache.cross[i].key,
      cache.cross[i].value,
    )

    heard = try Tensor.reshape(try Tensor.permute(heard, [0, 2, 1, 3]), [1, n, d])
    h = try Tensor.add(h, try Nn.dense(c.output, heard))
    h = try Tensor.add(h, try Nn.mlp(block.mlp, try Nn.layer_norm(block.norm3, h)))
  end

  last = try Tensor.slice(h, [0, n - 1, 0], [1, n, d])
  logits = try Nn.dense(m.logits, try Nn.layer_norm(m.decoder_norm, last))
  ok(StepCache.Forward(logits: logits, keys: keys, values: values, own: own))
end

## A step as one graph: the logits (or, when `picking`, the pick of `xs[2]`'s mask, with the timestamp rules `stamps`
## over `xs[3]`'s state), then the keys of every block, then the values.
def stepped_graph(
  m: Whisper.Model,
  cache: StepCache.Cache,
  xs: List[Tensor.Tensor],
  room: Int,
  picking: Bool,
  stamps: Optional[Greedy.Rules],
) -> Result[List[Tensor.Tensor]]
  f = try forward(m, cache, xs[0], some(Padded.Slots(positions: xs[1], capacity: room)))
  head = f.logits
  if picking
    over: Optional[StepCache.Stamps] = none
    case stamps
      some(r) -> over = some(StepCache.Stamps(rules: r, state: xs[3]))
      none -> nil
    end

    head = try picked(try scored(f.logits, xs[2], over))
  end

  ok([head] + f.own.map { |kv| kv.key } + f.own.map { |kv| kv.value })
end

## The id the graph found as an `Int`; an error when it is no id of the vocabulary, which is what a NaN in the logits
## gives (no score equals the maximum).
def chosen_id(found: Float, size: Int) -> Result[Int]
  id = try found.to_i
  return error("the pick found no id in a vocabulary of #{size}: the logits hold a NaN") if id < 0 or id >= size
  ok(id)
end

## An error unless `ids` may follow `cache`.
def checked(m: Whisper.Model, cache: StepCache.Cache, ids: List[Int]) -> Result[Void]
  n = ids.size
  return error("step needs ids") if n == 0
  return error("step takes one id after the first call, got #{n}") if n > 1 and cache.length > 0
  if cache.length + n > m.config.max_target_positions
    return error("step needs at most #{m.config.max_target_positions} tokens, got #{cache.length + n}")
  end

  ok()
end

def ids_of(ids: List[Int], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  Tensor.from_list(ids.map { |i| Tensor.Values.Int(i) }, [ids.size], Tensor.Dtype.I32, backend)
end

## One step on a backend that compiles (`Ggml` or XLA): the graph of the logits, or of the pick when `mask` is given, and
## of the new cache. A one-token step after the first runs a graph compiled for its cache rows and capacity
## (`Cache.graphs`), the prompt traces its own.
def advance(
  m: Whisper.Model,
  cache: StepCache.Cache,
  ids: List[Int],
  mask: Optional[Tensor.Tensor],
  spare: List[Tensor.Tensor],
  stamps: Optional[StepCache.Stamps],
) -> Result[StepCache.Advanced]
  n = ids.size
  backend = Tensor.backend(m.tokens.table)
  made: Result[List[Tensor.Tensor]] = System.Profile.measure("ml.inputs") do
    at = try ids_of(ids, backend)
    where = (cache.length...(cache.length + n)).map { |i| Tensor.Values.Int(i) }
    ok([at, try Tensor.from_list(where, [n], Tensor.Dtype.I32, backend)])
  end

  fed = try guard(made, spare)
  head = 2
  picking = false
  rules: Optional[Greedy.Rules] = none
  case mask
    some(t) ->
      fed = fed.push(t)
      head = 3
      picking = true
    none -> nil
  end

  case stamps
    some(st) ->
      fed = fed.push(st.state)
      head += 1
      rules = some(st.rules)
    none -> nil
  end

  room = Padded.capacity(cache.length + n, m.config.max_target_positions)
  graphs = cache.graphs
  got: Result[List[Tensor.Tensor]] = error("no step ran")
  reuse = false
  case backend
    Tensor.Backend.Ggml(_) -> reuse = n == 1 and cache.length > 0 and StepCache.fits(spare, cache, room)
    _ -> nil
  end

  if !reuse
    Backend.close(spare)
  end

  if n == 1 and cache.length > 0
    key = "#{Tensor.shape(cache.own[0].key)[1]} #{room} #{picking} #{stamped(rules)}"
    if !graphs.has_key?(key)
      built = Plans.planned(
        m,
        key,
        (fed + StepCache.step_inputs(cache)).map { |t| Trace.spec_of(t) },
        ->(xs: List[Tensor.Tensor]) {
          stepped_graph(
            Lifted.traced(m),
            StepCache.cache_over(cache, xs.drop(head)),
            xs.take(head),
            room,
            picking,
            rules,
          )
        },
      )

      case built
        ok(c) -> graphs = graphs.put(key, c)
        error(e) ->
          Backend.close(fed.take(2))
          if reuse
            Backend.close(spare)
          end

          return error(e)
      end
    end

    into: List[Optional[Tensor.Tensor]] = []
    if reuse
      lead: List[Optional[Tensor.Tensor]] = [none]
      layers = spare.size / 2
      into = lead + (0...layers).map { |i| some(spare[2 * i]) } + (0...layers).map { |i| some(spare[2 * i + 1]) }
    end

    got = Trace.run(graphs[key], fed + StepCache.step_inputs(cache), into)
    if !got.ok?
      Trace.close(graphs[key])
      if reuse
        Backend.close(spare)
      end
    end
  else
    got = Trace.eval_many(
      fed,
      ->(xs: List[Tensor.Tensor]) {
        stepped_graph(Lifted.traced(m), StepCache.traced_cache(cache), xs, room, picking, rules)
      },
    )
  end

  Backend.close(fed.take(2))
  outs = try got
  layers = m.decoder.size
  own = (0...layers).map { |i| StepCache.Kv(key: outs[1 + i], value: outs[1 + layers + i]) }
  ok(
    StepCache.Advanced(
      first: outs[0],
      cache: StepCache.Cache(cross: cache.cross, own: own, length: cache.length + n, graphs: graphs),
    ),
  )
end

## What identifies the timestamp rules in the key of a compiled step.
def stamped(rules: Optional[Greedy.Rules]) -> String
  case rules
    some(r) -> "#{r.timestamp_begin} #{r.eot} #{r.max_initial}"
    none -> "-"
  end
end

## 1 where `ids` is below `n`, 0 elsewhere.
def below(ids: Tensor.Tensor, n: Int) -> Result[Tensor.Tensor]
  at = try Tensor.full(Tensor.shape(ids), Tensor.Values.Float(n.to_f), Tensor.dtype(ids), Tensor.backend(ids))
  Tensor.to_dtype(try Tensor.lt(ids, at), Tensor.dtype(ids))
end

## Number `k` of `state`, repeated `v` times.
def state_at(state: Tensor.Tensor, k: Int, v: Int) -> Result[Tensor.Tensor]
  Tensor.broadcast_to(try Tensor.slice(state, [k], [k + 1]), [v])
end

def floats(t: Tensor.Tensor) -> Result[List[Float]]
  out: List[Float] = []
  for v in try Tensor.to_list(t)
    case v
      Tensor.Values.Float(f) -> out = out.push(f)
      _ -> return error("expected Float values, got #{v}")
    end
  end

  ok(out)
end
