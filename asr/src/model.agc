## Whisper's model definition: `Config`, `Model` and the loading of a Hugging Face checkpoint into it, with the checks
## of the checkpoint's names and shapes against `config.json`. `asr.agc` runs the model; the plans a loaded model
## carries (`Model.plans`, `Model.mel`) are made here because `load` is what builds them.

import Hub from "pkg/hub/hub"
import Load from "pkg/hub/load"
import Mel from "mel"
import Nn from "pkg/nn/nn"
import Tensor from "pkg/tensor/tensor"
import Trace from "pkg/tensor/trace"

## Whisper's layer norms use PyTorch's default.
EPS = 0.00001

## The prefix of every tensor `WhisperForConditionalGeneration` stores.
PREFIX = "model."

## The fields of Hugging Face's `config.json` the forward needs.
struct Config
  d_model: Int
  encoder_layers: Int
  decoder_layers: Int
  encoder_attention_heads: Int
  decoder_attention_heads: Int
  num_mel_bins: Int
  vocab_size: Int
  max_source_positions: Int
  max_target_positions: Int
  ## The ids greedy decoding never emits, and those it does not emit first;
  ## `Greedy.rules` has the defaults.
  suppress_tokens: Optional[List[Int]] = none
  begin_suppress_tokens: Optional[List[Int]] = none
  ## `gelu` (the exact form, as Whisper's checkpoints say) or `gelu_new` (the
  ## tanh approximation).
  activation_function: String = "gelu"
end

struct Model
  config: Config
  ## The GELU of `config.activation_function`, in the conv stem and the MLPs.
  activation: Nn.Activation
  conv1: Nn.Conv1d
  conv2: Nn.Conv1d
  encoder_positions: Nn.Embedding
  encoder: List[Nn.EncoderBlock]
  encoder_norm: Nn.LayerNorm
  tokens: Nn.Embedding
  decoder_positions: Nn.Embedding
  decoder: List[Nn.DecoderBlock]
  decoder_norm: Nn.LayerNorm
  ## The output projection, tied to `tokens`: its table as `[out, in]`, no bias.
  logits: Nn.Dense
  ## The compiled functions of this model that its transcriptions share (`planned`): a channel of one value, the map,
  ## which a task takes to read or change it and puts back at once.
  plans: Channel[Map[String, Trace.Compiled]]
  ## On `Ggml`, the compiled log-mel graph (`compile_mel`), made once by `load`: its constants and its pin belong to the
  ## task that opened the model. A plain field and not an entry of `plans`, because a lost map would lose a plan that
  ## no transcription's task can build again.
  mel: Optional[Trace.Compiled] = none
end

## Hugging Face's `config.json` at `path`.
def config(path: String) -> Result[Config] = within(path, JSON.decode(try File.read_text(path), Config))

## The checkpoint at `path` (a `.safetensors` file or the `.index.json` of a
## sharded one) with the `config.json` of its folder.
def open(path: String, backend: Tensor.Backend, weights: Tensor.Dtype = Tensor.Dtype.F32) -> Result[Model]
  parts = path.split("/")
  config_path = parts.take(parts.size - 1).push("config.json").join("/")
  load(try Hub.open(path), try config(config_path), backend, weights)
end

## The model from an open checkpoint, its shapes checked against `config`.
def load(
  c: Hub.Checkpoint,
  config: Config,
  backend: Tensor.Backend,
  weights: Tensor.Dtype = Tensor.Dtype.F32,
) -> Result[Model]
  e = "#{PREFIX}encoder."
  d = "#{PREFIX}decoder."
  width = config.d_model
  activation = try activation_of(config.activation_function)
  try expect_heads("encoder", width, config.encoder_attention_heads)
  try expect_heads("decoder", width, config.decoder_attention_heads)
  conv1 = try Load.conv1d(c, "#{e}conv1", 1, 1, backend)
  try expect_shape("#{e}conv1.weight", conv1.weight, [width, config.num_mel_bins, 3])
  conv2 = try Load.conv1d(c, "#{e}conv2", 2, 1, backend)
  try expect_shape("#{e}conv2.weight", conv2.weight, [width, width, 3])
  encoder_positions = try Load.embedding(c, "#{e}embed_positions.weight", backend)
  try expect_shape("#{e}embed_positions.weight", encoder_positions.table, [config.max_source_positions, width])
  tokens = try Load.embedding(c, "#{d}embed_tokens.weight", backend, weights)
  try expect_shape("#{d}embed_tokens.weight", tokens.table, [config.vocab_size, width])
  decoder_positions = try Load.embedding(c, "#{d}embed_positions.weight", backend)
  try expect_shape("#{d}embed_positions.weight", decoder_positions.table, [config.max_target_positions, width])

  encoder: List[Nn.EncoderBlock] = []
  for i in 0...config.encoder_layers
    names = encoder_names("#{e}layers.#{i}.")
    encoder = encoder.push(
      try Load.encoder_block(c, names, config.encoder_attention_heads, activation, EPS, backend, weights),
    )
  end

  decoder: List[Nn.DecoderBlock] = []
  for i in 0...config.decoder_layers
    names = decoder_names("#{d}layers.#{i}.")
    decoder = decoder.push(
      try Load.decoder_block(c, names, config.decoder_attention_heads, activation, EPS, backend, weights),
    )
  end

  m = Model(
    config: config,
    activation: activation,
    conv1: conv1,
    conv2: conv2,
    encoder_positions: encoder_positions,
    encoder: encoder,
    encoder_norm: try Load.layer_norm(c, "#{e}layer_norm", EPS, backend),
    tokens: tokens,
    decoder_positions: decoder_positions,
    decoder: decoder,
    decoder_norm: try Load.layer_norm(c, "#{d}layer_norm", EPS, backend),
    logits: Nn.Dense(w: tokens.table, b: none, out_in: true),
    plans: try shared_plans(),
    mel: try compile_mel(config, backend),
  )

  ok(m)
end

## Whether `backend` runs model computation through whole traced graphs (`Ggml` and XLA).
def compiled(backend: Tensor.Backend) -> Bool
  case backend
    Tensor.Backend.Ggml(_) -> true
    Tensor.Backend.Xla(_) -> true
    _ -> false
  end
end

private

## On `Ggml`, the log-mel graph compiled for the model's window. It runs in the task that opens the model, which is why
## it is made here: a transcription's task closes what it opens, and the DFT basis and the mel filters are constants of
## the graph. The plan keeps its pin, so the graph stays in ggml's cache and is not built again from its program on
## every transcription; the pin belongs to this task and lives as long as the model does. `load` pays about 35 ms of
## Agentica to make the basis, plus the upload of the constants.
def compile_mel(config: Config, backend: Tensor.Backend) -> Result[Optional[Trace.Compiled]]
  return ok(none) if !compiled(backend)
  mels = config.num_mel_bins
  frames = 2 * config.max_source_positions
  ok(
    some(
      try Trace.compile(
        Mel.specs(frames, backend),
        ->(xs: List[Tensor.Tensor]) { Mel.graph(xs, mels, frames, backend) },
      ),
    ),
  )
end

def shared_plans() -> Result[Channel[Map[String, Trace.Compiled]]]
  cell: Channel[Map[String, Trace.Compiled]] = Channel.new(1)
  empty: Map[String, Trace.Compiled] = {}
  try cell.send(empty, 1000)
  ok(cell)
end

## Whisper's names for encoder block `p` (`model.encoder.layers.N.`).
def encoder_names(p: String) -> Load.BlockNames
  Load.BlockNames(
    norm1: "#{p}self_attn_layer_norm",
    query: "#{p}self_attn.q_proj",
    key: "#{p}self_attn.k_proj",
    value: "#{p}self_attn.v_proj",
    output: "#{p}self_attn.out_proj",
    norm2: "#{p}final_layer_norm",
    up: "#{p}fc1",
    down: "#{p}fc2",
  )
end

## Whisper's names for decoder block `p` (`model.decoder.layers.N.`).
def decoder_names(p: String) -> Load.DecoderBlockNames
  Load.DecoderBlockNames(
    norm1: "#{p}self_attn_layer_norm",
    query: "#{p}self_attn.q_proj",
    key: "#{p}self_attn.k_proj",
    value: "#{p}self_attn.v_proj",
    output: "#{p}self_attn.out_proj",
    norm2: "#{p}encoder_attn_layer_norm",
    cross_query: "#{p}encoder_attn.q_proj",
    cross_key: "#{p}encoder_attn.k_proj",
    cross_value: "#{p}encoder_attn.v_proj",
    cross_output: "#{p}encoder_attn.out_proj",
    norm3: "#{p}final_layer_norm",
    up: "#{p}fc1",
    down: "#{p}fc2",
  )
end

## The activation `config.json` names.
def activation_of(name: String) -> Result[Nn.Activation]
  return ok(Nn.Activation.GeluErf) if name == "gelu"
  return ok(Nn.Activation.Gelu) if name == "gelu_new"
  error("the activation #{name} is not gelu or gelu_new")
end

def expect_heads(stack: String, width: Int, heads: Int) -> Result[Void]
  if heads < 1 or width % heads != 0
    return error("the #{stack} needs heads >= 1 dividing d_model #{width}, got #{heads}")
  end

  ok()
end

def expect_shape(name: String, t: Tensor.Tensor, want: List[Int]) -> Result[Void]
  return error("#{name}: the config needs #{want}, got #{Tensor.shape(t)}") if Tensor.shape(t) != want
  ok()
end

## `r`, with `prefix: ` before its error.
def within[T](prefix: String, r: Result[T]) -> Result[T]
  case r
    ok(v) -> ok(v)
    error(e) -> error("#{prefix}: #{e.message}")
  end
end
