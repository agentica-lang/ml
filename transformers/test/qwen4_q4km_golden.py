"""Writes `test/fixtures/qwen4_gguf_q4km.gguf` and `test/fixtures/qwen4_gguf_q4km_golden.json`: a tiny random `qwen4_moe`
model sized for real K-quant and Q5_0 blocks (`hidden_size = 256`, `moe_intermediate_size = 256`, 4 layers: 3 linear
+ 1 indexed QSA, PLE on layer 2 with `row_dim = 64` in `Q5_0`, 2 key heads / 4 linear value heads so V-head reordering
is asymmetric, 4 experts, 2 per token, untied head), converted to F32 GGUF by llama.cpp's converter at the pinned
commit below and quantized to `Q4_K_M` by `llama-quantize`.

The golden records:
- Hugging Face `Qwen4MoeForCausalLM` (`float32`) forward logits and greedy decode;
- `llama.cpp` CPU reference forward logits, greedy decode, and per-step decode logits on the SAME `Q4_K_M` GGUF, via
  a tiny `libllama` dumper compiled against the pinned checkout.

Manual, not run by the tests (they read the committed fixtures):

    git init ~/.cache/ml-qwen4/llama.cpp
    git -C ~/.cache/ml-qwen4/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C ~/.cache/ml-qwen4/llama.cpp fetch --depth 1 origin 74e7f44650e264c311e777cd894e24f9847dc050
    git -C ~/.cache/ml-qwen4/llama.cpp checkout FETCH_HEAD
    cmake -S ~/.cache/ml-qwen4/llama.cpp -B ~/.cache/ml-qwen4/llama.cpp/build -DCMAKE_BUILD_TYPE=Release \\
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF
    cmake --build ~/.cache/ml-qwen4/llama.cpp/build --target llama-quantize llama -j2
    ~/.cache/ml-qwen4/v526/bin/python -I test/qwen4_q4km_golden.py
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import transformers
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

LLAMA_CPP_COMMIT = "74e7f44650e264c311e777cd894e24f9847dc050"
LLAMA_CPP_DIR = Path.home() / ".cache/ml-qwen4/llama.cpp"
ROOT = Path(__file__).resolve().parents[1]

SHAPE = dict(
    hidden_size=256, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=64, vocab_size=32, max_position_embeddings=64, rms_norm_eps=1e-6, hidden_act="silu",
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    linear_conv_kernel_dim=4, linear_key_head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_value_head_dim=64, attention_bias=False, tie_word_embeddings=False,
    hc_count=2, hc_lowrank=4, ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=3, ngram_size=3,
    heads_per_ngram=2, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=8, seed=1234,
    split_ngram_parts=2, eos_token_id=2,
    indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=4, indexer_compress_ratio=2,
    num_experts=4, num_experts_per_tok=2, moe_intermediate_size=256, shared_expert_intermediate_size=256,
    norm_topk_prob=True, output_gate_type="sigmoid",
)
ROPE = {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2],
        "mrope_interleaved": True}
ROWS = [[3, 1, 4, 1, 5, 2, 9, 2, 6, 5, 3, 5], [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5]]
NEW = 14

LLAMA_DUMPER_C = r"""
#include <stdio.h>
#include <stdlib.h>
#include "llama.h"

static int argmax(const float *x, int n) {
  int best = 0;
  for (int i = 1; i < n; i++) {
    if (x[i] > x[best]) best = i;
  }
  return best;
}

int main(int argc, char **argv) {
  if (argc < 4) return 2;
  const char *model_path = argv[1];
  const char *ids_path = argv[2];
  int max_new = atoi(argv[3]);

  llama_backend_init();
  struct llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  struct llama_model *model = llama_model_load_from_file(model_path, mp);
  if (!model) return 1;
  int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

  FILE *f = fopen(ids_path, "r");
  if (!f) return 1;
  char line[4096];
  printf("{\"cases\": [");
  int first_case = 1;
  while (fgets(line, sizeof(line), f)) {
    int ids[256];
    int n = 0;
    char *p = line, *end;
    while (n < 256) {
      long v = strtol(p, &end, 10);
      if (end == p) break;
      ids[n++] = (int)v;
      p = end;
    }
    if (n == 0) continue;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)(n + max_new + 4);
    cp.n_batch = (uint32_t)n;
    cp.n_ubatch = (uint32_t)n;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    struct llama_batch batch = llama_batch_init(n > 1 ? n : 1, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; i++) {
      batch.token[i] = ids[i];
      batch.pos[i] = i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = 1;
    }
    if (llama_decode(ctx, batch) != 0) return 1;

    printf("%s{\"logits\": [", first_case ? "" : ", ");
    first_case = 0;
    for (int i = 0; i < n; i++) {
      const float *lg = llama_get_logits_ith(ctx, i);
      for (int k = 0; k < n_vocab; k++) {
        printf("%s%.9g", (i == 0 && k == 0) ? "" : ", ", (double)lg[k]);
      }
    }
    printf("], \"generated\": [");
    llama_free(ctx);
    struct llama_context_params cp_gen = cp;
    cp_gen.type_k = GGML_TYPE_F16;
    cp_gen.type_v = GGML_TYPE_F16;
    ctx = llama_init_from_model(model, cp_gen);
    if (!ctx) return 1;
    batch.n_tokens = n;
    for (int i = 0; i < n; i++) {
      batch.token[i] = ids[i];
      batch.pos[i] = i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = (i == n - 1) ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0) return 1;
    int gen_ids[64];
    const float *step_lg = llama_get_logits_ith(ctx, n - 1);
    int cur = argmax(step_lg, n_vocab);
    printf("%d", cur);
    gen_ids[0] = cur;
    for (int s = 1; s < max_new; s++) {
      batch.n_tokens = 1;
      batch.token[0] = cur;
      batch.pos[0] = n + s - 1;
      batch.n_seq_id[0] = 1;
      batch.seq_id[0][0] = 0;
      batch.logits[0] = 1;
      if (llama_decode(ctx, batch) != 0) return 1;
      step_lg = llama_get_logits_ith(ctx, 0);
      cur = argmax(step_lg, n_vocab);
      gen_ids[s] = cur;
      printf(", %d", cur);
    }
    printf("], \"scores\": [");
    /* Re-run step-by-step with F16 KV cache (matching Generate on ggml) to collect logits */
    llama_free(ctx);
    ctx = llama_init_from_model(model, cp_gen);
    if (!ctx) return 1;
    batch.n_tokens = n;
    for (int i = 0; i < n; i++) {
      batch.token[i] = ids[i];
      batch.pos[i] = i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = (i == n - 1) ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0) return 1;
    for (int s = 0; s < max_new; s++) {
      const float *lg = llama_get_logits_ith(ctx, (s == 0) ? (n - 1) : 0);
      printf("%s[", s ? ", " : "");
      for (int k = 0; k < n_vocab; k++) printf("%s%.9g", k ? ", " : "", (double)lg[k]);
      printf("]");
      if (s + 1 == max_new) break;
      batch.n_tokens = 1;
      batch.token[0] = gen_ids[s];
      batch.pos[0] = n + s;
      batch.n_seq_id[0] = 1;
      batch.seq_id[0][0] = 0;
      batch.logits[0] = 1;
      if (llama_decode(ctx, batch) != 0) return 1;
    }
    printf("]}");
    llama_batch_free(batch);
    llama_free(ctx);
  }
  printf("]}\n");
  fclose(f);
  llama_model_free(model);
  llama_backend_free();
  return 0;
}
"""


def check_environment():
    assert torch.__version__.startswith("2.15.0"), torch.__version__
    assert transformers.__version__ == "5.26.0", transformers.__version__
    for name in ("fla", "causal_conv1d"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed: its kernel is not the reference"
    head = subprocess.check_output(["git", "-C", str(LLAMA_CPP_DIR), "rev-parse", "HEAD"], text=True).strip()
    assert head == LLAMA_CPP_COMMIT, f"llama.cpp at {head}, expected {LLAMA_CPP_COMMIT}"
    quantize = LLAMA_CPP_DIR / "build/bin/llama-quantize"
    assert quantize.is_file(), f"missing {quantize}; build llama-quantize and llama first"


def flat(t):
    return [round(x, 8) for x in t.detach().reshape(-1).tolist()]


TIES = []


def watched(topk):
    def run(values, k, *args, **kwargs):
        dim = kwargs.get("dim", args[0] if args else -1)
        if k < values.shape[dim]:
            top = torch.sort(values.detach().float(), dim=dim, descending=True).values
            gap = top.narrow(dim, k - 1, 1) - top.narrow(dim, k, 1)
            if bool((gap <= 1e-4).any()):
                TIES.append(tuple(values.shape))
        return topk(values, k, *args, **kwargs)

    return run


def seeded(seed):
    TIES.clear()
    torch.manual_seed(seed)
    config = Qwen4MoeTextConfig(**SHAPE, rope_parameters=ROPE, attn_implementation="eager")
    model = Qwen4MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            scale = 0.2 if "norm" in name else 0.08
            p.copy_((torch.randn_like(p) * scale).double().round(decimals=8).float())
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                a_log = layer.linear_attn.A_log
                a_log.copy_((torch.randn_like(a_log) * 0.5).double().round(decimals=8).float())
        ids = torch.tensor(ROWS)
        logits = model(ids).logits
        model.generation_config.eos_token_id = None
        made = model.generate(ids[:1], do_sample=False, max_new_tokens=NEW, output_scores=True,
                              return_dict_in_generate=True, pad_token_id=0)
    return None if TIES else (model, logits, made)


def write_minimal_tokenizer(folder: Path):
    vocab = {f"t{i}": i for i in range(SHAPE["vocab_size"] - 1) if i != SHAPE["eos_token_id"]}
    vocab["t0t1"] = SHAPE["vocab_size"] - 1
    tok = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [{"id": SHAPE["eos_token_id"], "content": "<|endoftext|>", "single_word": False,
                          "lstrip": False, "rstrip": False, "normalized": False, "special": True}],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": vocab, "merges": ["t0 t1"]},
    }
    (folder / "tokenizer.json").write_text(json.dumps(tok))
    (folder / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}))


def convert_to_f32_gguf(folder: Path, out_gguf: Path):
    sys.path.insert(0, str(LLAMA_CPP_DIR / "gguf-py"))
    sys.path.insert(0, str(LLAMA_CPP_DIR))
    import gguf
    import convert_hf_to_gguf  # noqa: F401
    from conversion.qwen4exp import Qwen4ExpTextModel

    class TinyQwen4ExpTextModel(Qwen4ExpTextModel):
        model_arch = gguf.MODEL_ARCH.QWEN4EXP
        no_mtp = True

        def get_vocab_base_pre(self, tokenizer) -> str:
            return "qwen4"

    TinyQwen4ExpTextModel(folder, gguf.LlamaFileType.ALL_F32, out_gguf, is_big_endian=False).write()


def quantize_to_q4km(f32_gguf: Path, out_gguf: Path):
    quantize = LLAMA_CPP_DIR / "build/bin/llama-quantize"
    # Match ggml-org/Qwen4-35B-A3B-GGUF tensor types: Q5_0 on the n-gram table, Q4_K on attn_qkv_gate,
    # unquantized hyper-connections / beta_alpha / ple_conv1d, and Q4_K/Q6_K across projections and experts.
    subprocess.check_call([
        str(quantize),
        "--tensor-type", r"per_layer_token_embd\.weight=q5_0",
        "--tensor-type", r"attn_qkv_gate\.weight=q4_k",
        "--tensor-type", "hc_=f32",
        "--tensor-type", "ssm_beta_alpha=f32",
        "--tensor-type", "ple_conv1d=f32",
        str(f32_gguf), str(out_gguf), "Q4_K_M", "2",
    ])


def dump_llama_logits(gguf_path: Path, folder: Path) -> dict:
    c_file = folder / "dump.c"
    bin_file = folder / "dump"
    ids_file = folder / "ids.txt"
    c_file.write_text(LLAMA_DUMPER_C)
    build_bin = LLAMA_CPP_DIR / "build/bin"
    subprocess.check_call([
        "cc", "-O2", "-o", str(bin_file), str(c_file),
        f"-I{LLAMA_CPP_DIR / 'include'}",
        f"-I{LLAMA_CPP_DIR / 'ggml/include'}",
        f"-L{build_bin}",
        "-lllama", "-lggml", "-lggml-base",
        f"-Wl,-rpath,{build_bin}",
    ])
    ids_file.write_text("\n".join(" ".join(str(x) for x in r) for r in ROWS) + "\n")
    return json.loads(subprocess.check_output([str(bin_file), str(gguf_path), str(ids_file), str(NEW)], text=True))


def main():
    check_environment()
    torch.topk = watched(torch.topk)
    torch.Tensor.topk = watched(torch.Tensor.topk)
    for seed in range(13, 500):
        found = seeded(seed)
        if found is not None:
            break
    else:
        raise AssertionError("every seed met a tie")

    model, logits, made = found
    out_gguf = ROOT / "test/fixtures/qwen4_gguf_q4km.gguf"
    out_json = ROOT / "test/fixtures/qwen4_gguf_q4km_golden.json"
    with tempfile.TemporaryDirectory() as folder_str:
        folder = Path(folder_str)
        model.save_pretrained(folder)
        write_minimal_tokenizer(folder)
        f32_gguf = folder / "f32.gguf"
        convert_to_f32_gguf(folder, f32_gguf)
        quantize_to_q4km(f32_gguf, out_gguf)
        llama_dump = dump_llama_logits(out_gguf, folder)

    llama_logits = llama_dump["cases"][0]["logits"] + llama_dump["cases"][1]["logits"]
    hf_logits = flat(logits)
    max_q_err = max(abs(a - b) for a, b in zip(llama_logits, hf_logits))
    out_json.write_text(json.dumps({
        "rows": ROWS,
        "llama_logits": llama_logits,
        "llama_generated": llama_dump["cases"][0]["generated"],
        "llama_scores": llama_dump["cases"][0]["scores"],
        "hf_logits": hf_logits,
        "hf_generated": made.sequences[0, len(ROWS[0]):].tolist(),
        "hf_scores": [flat(step[0]) for step in made.scores],
    }) + "\n")
    print(f"wrote {out_gguf} ({out_gguf.stat().st_size} bytes) and {out_json} ({out_json.stat().st_size} bytes)")
    print(f"max |llama(Q4_K_M) - hf(F32)| = {max_q_err:.4f}")


if __name__ == "__main__":
    main()
