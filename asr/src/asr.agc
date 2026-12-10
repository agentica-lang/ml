## The `asr/` package: Whisper's model forward over `tensor/`, `nn/` and
## `hub/`, loaded from a Hugging Face checkpoint (`asr/DESIGN.md`).
##
## `encode` turns a log-mel batch into the encoder output; `decode` turns
## token ids and that output into logits; `listen` and `step` decode one token
## at a time with a KV cache; `transcribe` runs the log-mel frontend
## (`mel.agc`), the encoder and greedy decoding (`greedy.agc`) on audio of any
## length, in windows of 30 s that seek. Inference only. On `Ggml` each stage
## and each step is one compiled graph of the model's tensors as trace
## constants. The public names are exported here from the modules that define them: `Config`, `Model`, `config`,
## `open`, `load`, `EPS` and `PREFIX` from `model.agc`; `Kv`, `Cache`, `Heard`, `Forward`, `Grown`, `Stepped`,
## `Picked`, `Stamps`, `Advanced`, `step_inputs` and `cache_over` from `step_cache.agc`; `features`, `encode`,
## `decode` and `close_model` from `stages.agc`; `scored` and `picked` from `pick.agc`; `listen`, `step` and `step_pick`
## from `decoder.agc`.

import Backend from "backend"
import Decoder from "decoder"
import StepCache from "step_cache"
import Greedy from "greedy"
import Mel from "mel"
import Pick from "pick"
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
export Pick.scored
export Pick.picked
export Decoder.listen
export Decoder.step
export Decoder.step_pick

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
  cache = try Decoder.listen(m, audio)
  Backend.close([audio])
  language = known.unwrap_or("en")
  probability = 1.0
  no_speech = 0.0
  detect = known == none and tok.multilingual
  # One step after `sot` alone, only when something reads its logits.
  if detect or (read and tok.no_speech != none)
    first = try Decoder.step(m, cache, [tok.sot])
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
    picked = try Decoder.guard(pick_next(m, rules, cache, prompt, first, [], emitted), [first, rest])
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

  stepped = try Decoder.step(m, cache, prompt)
  while emitted.size < limit
    allowed = Greedy.allowed(rules, stepped.logits, emitted)
    id = Greedy.pick(allowed)
    logprob += Greedy.log_probability(allowed, id)
    break if id == tok.eot
    emitted = emitted.push(id)
    break if emitted.size == limit
    next = try abandon(Decoder.step(m, stepped.cache, [id], spent), stepped.cache, [])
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
  return Decoder.step_pick(m, cache, ids, mask, spare) if not rules.timestamps
  state = try Decoder.guard(masked(Greedy.state(rules, emitted), Tensor.backend(mask)), spare)
  got = Decoder.step_pick(m, cache, ids, mask, spare, some(StepCache.Stamps(rules: rules, state: state)))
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

def masked(values: List[Float], backend: Tensor.Backend) -> Result[Tensor.Tensor]
  Tensor.from_list(values.map { |x| Tensor.Values.Float(x) }, [values.size], Tensor.Dtype.F32, backend)
end

def job(options: Options) -> Tokenizer.Job
  return Tokenizer.Job.Translate if options.translate
  Tokenizer.Job.Transcribe
end
