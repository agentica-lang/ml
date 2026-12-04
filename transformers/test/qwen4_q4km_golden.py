"""Writes `test/fixtures/qwen4_gguf_q4km.gguf` and `test/fixtures/qwen4_gguf_q4km_golden.json`: a tiny random `qwen4_moe`
model sized for real K-quant and Q5_0 blocks (`hidden_size = 256`, `moe_intermediate_size = 256`, 2 layers: 1 linear
+ PLE on layer 0 (`ple_layer_ids=[1]`) with `row_dim = 64` in `Q5_0`, 1 indexed QSA, 2 key heads / 4 linear value heads
so V-head reordering is asymmetric, 3 experts, 2 per token, shared expert width 32 with `Q8_0` fallback on down,
untied head), converted to F32 GGUF by llama.cpp's converter at the pinned commit below and quantized to `Q4_K_M` by
`llama-quantize`.

The generator searches seeds and prompt tokens automatically under a live top-k tie guard over BOTH Hugging Face
(`float32`) and `llama.cpp` (`Q4_K_M`): every MoE router `top_k` and QSA indexer `top_k` across the forward prompt,
greedy decode, and teacher-forced decode must keep a margin >= `ROUTER_MARGIN` (in router logits) and >=
`INDEXER_MARGIN` (in QSA indexer scores) between the k-th and (k+1)-th candidates, preventing cross-kernel drift from
flipping discrete top-k choices.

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

import contextlib
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import transformers
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4_mod

LLAMA_CPP_COMMIT = "74e7f44650e264c311e777cd894e24f9847dc050"
LLAMA_CPP_DIR = Path.home() / ".cache/ml-qwen4/llama.cpp"
ROOT = Path(__file__).resolve().parents[1]

SHAPE = dict(
    hidden_size=256, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    head_dim=64, vocab_size=32, max_position_embeddings=64, rms_norm_eps=1e-6, hidden_act="silu",
    layer_types=["linear_attention", "full_attention"],
    linear_conv_kernel_dim=4, linear_key_head_dim=64, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_value_head_dim=64, attention_bias=False, tie_word_embeddings=False,
    hc_count=2, hc_lowrank=4, ple_layer_ids=[1], ple_embed_dim=256, ple_conv_kernel_size=3, ngram_size=3,
    heads_per_ngram=2, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=8, seed=1234,
    split_ngram_parts=2, eos_token_id=2,
    indexer_n_heads=1, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=4, indexer_compress_ratio=2,
    num_experts=3, num_experts_per_tok=2, moe_intermediate_size=256, shared_expert_intermediate_size=32,
    norm_topk_prob=True, output_gate_type="sigmoid",
)
ROPE = {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2],
        "mrope_interleaved": True}
PROMPT_LEN = 12
NEW = 14
ROUTER_MARGIN = 0.10
INDEXER_MARGIN = 0.10
ROUTER_K = SHAPE["num_experts_per_tok"]
INDEXER_K = SHAPE["indexer_budget"] // SHAPE["indexer_compress_ratio"]
MISSING_GAP_SENTINEL = 1e9

LLAMA_DUMPER_C = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

static int argmax(const float *x, int n) {
  int best = 0;
  for (int i = 1; i < n; i++) {
    if (x[i] > x[best]) best = i;
  }
  return best;
}

struct gap_stats {
  int active;
  int router_k;
  int indexer_k;
  double min_router_gap;
  double min_indexer_gap;
  double *buf;
  size_t cap;
};

static int cmp_desc(const void *a, const void *b) {
  double da = *(const double *)a;
  double db = *(const double *)b;
  if (da > db) return -1;
  if (da < db) return 1;
  return 0;
}

static bool cb_eval(struct ggml_tensor *t, bool ask, void *user_data) {
  struct gap_stats *st = (struct gap_stats *)user_data;
  if (!st || !st->active) return false;
  bool is_router = strncmp(t->name, "ffn_moe_logits", 14) == 0;
  bool is_indexer = strncmp(t->name, "indexer_score", 13) == 0;
  if (ask) return is_router || is_indexer;
  if (!is_router && !is_indexer) return true;
  if (t->type != GGML_TYPE_F32) return true;

  size_t n_elems = (size_t)ggml_nelements(t);
  size_t n_bytes = n_elems * sizeof(float);
  float *tmp = (float *)malloc(n_bytes);
  if (!tmp) return false;
  ggml_backend_tensor_get(t, tmp, 0, n_bytes);

  int64_t cols = t->ne[0];
  int64_t rows = t->ne[1];
  int k = is_router ? st->router_k : st->indexer_k;
  if (cols > st->cap) {
    st->buf = (double *)realloc(st->buf, (size_t)cols * sizeof(double));
    st->cap = (size_t)cols;
  }

  for (int64_t r = 0; r < rows; r++) {
    int n_valid = 0;
    for (int64_t c = 0; c < cols; c++) {
      float v = tmp[r * cols + c];
      if (isfinite(v) && v > -1e30f) {
        st->buf[n_valid++] = (double)v;
      }
    }
    if (n_valid > k) {
      qsort(st->buf, (size_t)n_valid, sizeof(double), cmp_desc);
      double gap = st->buf[k - 1] - st->buf[k];
      if (is_router && gap < st->min_router_gap) st->min_router_gap = gap;
      if (is_indexer && gap < st->min_indexer_gap) st->min_indexer_gap = gap;
    }
  }

  free(tmp);
  return true;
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

  struct gap_stats st = {0};
  st.active = 1;
  st.router_k = __ROUTER_K__;
  st.indexer_k = __INDEXER_K__;
  st.min_router_gap = __SENTINEL__;
  st.min_indexer_gap = __SENTINEL__;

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
    st.min_router_gap = __SENTINEL__;
    st.min_indexer_gap = __SENTINEL__;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)(n + max_new + 4);
    cp.n_batch = (uint32_t)n;
    cp.n_ubatch = (uint32_t)n;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &st;

    st.active = 1;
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
    st.active = 0;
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
    if (max_new == 0) {
      printf("], \"scores\": [], \"r_gap\": %.9g, \"i_gap\": %.9g}",
             st.min_router_gap, st.min_indexer_gap);
      llama_batch_free(batch);
      llama_free(ctx);
      continue;
    }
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
    /* Re-run step-by-step with F16 KV cache and cb_eval active (matching Generate on ggml) */
    llama_free(ctx);
    st.active = 1;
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
    printf("], \"r_gap\": %.9g, \"i_gap\": %.9g}", st.min_router_gap, st.min_indexer_gap);
    llama_batch_free(batch);
    llama_free(ctx);
  }
  printf("]}\n");
  free(st.buf);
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


def _indexer_topk_gaps(
    scores: torch.Tensor, attention_mask: torch.Tensor, budget: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (per-position top-k vs (k+1)-th gap, valid mask) where valid candidate groups exceed k."""
    am = torch.atleast_2d(attention_mask)
    counts = am[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size
    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= complete_groups)
    masked = scores.masked_fill(invalid, float("-inf"))
    k = budget // group_size
    need = torch.isfinite(masked).sum(dim=-1) > k
    if not need.any():
        return None
    sv, _ = masked.float().sort(dim=-1, descending=True)
    return sv[..., k - 1] - sv[..., k], need


@contextlib.contextmanager
def watch_topk_margins():
    """Live tie guard recording minimum k-th vs (k+1)-th gap on MoE routers, QSA indexers, and torch.topk."""
    stats = {"router": float("inf"), "indexer": float("inf")}
    orig_router = qwen4_mod.Qwen4MoeTextTopKRouter.forward
    orig_sel = qwen4_mod.select_compression_indices
    orig_topk = torch.topk

    def guarded_router(self, hidden_states):
        logits, scores, indices = orig_router(self, hidden_states)
        sv, _ = logits.float().sort(dim=-1, descending=True)
        gap = (sv[..., self.top_k - 1] - sv[..., self.top_k]).min().item()
        if gap < stats["router"]:
            stats["router"] = gap
        return logits, scores, indices

    def guarded_sel(scores, attention_mask, budget, group_size, include_tail=True):
        res = _indexer_topk_gaps(scores, attention_mask, budget, group_size)
        if res is not None:
            gaps, need = res
            gap = gaps[need].min().item()
            if gap < stats["indexer"]:
                stats["indexer"] = gap
        return orig_sel(scores, attention_mask, budget, group_size, include_tail=include_tail)

    def guarded_topk(x, k, dim=-1, largest=True, sorted=True, **kw):
        finite = torch.isfinite(x)
        n_valid = finite.sum(dim=dim)
        if largest and (n_valid > k).any():
            vals = x.float().sort(dim=dim, descending=True).values
            gaps = (vals.select(dim, k - 1) - vals.select(dim, k))[n_valid > k]
            assert (gaps > 0).all(), f"exact torch.topk tie detected: {gaps.min().item()}"
        return orig_topk(x, k, dim=dim, largest=largest, sorted=sorted, **kw)

    qwen4_mod.Qwen4MoeTextTopKRouter.forward = guarded_router
    qwen4_mod.select_compression_indices = guarded_sel
    torch.topk = guarded_topk
    try:
        yield stats
    finally:
        qwen4_mod.Qwen4MoeTextTopKRouter.forward = orig_router
        qwen4_mod.select_compression_indices = orig_sel
        torch.topk = orig_topk


def build_model(seed: int) -> Qwen4MoeForCausalLM:
    torch.manual_seed(seed)
    config = Qwen4MoeTextConfig(**SHAPE, rope_parameters=ROPE, attn_implementation="eager")
    model = Qwen4MoeForCausalLM(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "mlp.gate.weight" in name:
                # F32 router gate weights [3, 256]: keep router logits O(1) so quantization drift cannot flip top-k.
                scale = 0.40
            elif "indexer" in name and "norm" in name:
                # QSA multiplies q_norm * k_norm before /sqrt(d): 0.8 avoids 0.2*0.2=0.04 signal attenuation.
                scale = 0.80
            elif "norm" in name:
                scale = 0.2
            else:
                scale = 0.08
            p.copy_((torch.randn_like(p) * scale).double().round(decimals=8).float())
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                a_log = layer.linear_attn.A_log
                a_log.copy_((torch.randn_like(a_log) * 0.5).double().round(decimals=8).float())
    return model


def batch_hf_margins(
    model: Qwen4MoeForCausalLM, seqs: list[list[int]], gen_len: int = 0, tf_tails: list[list[int]] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure per-sequence minimum MoE router and QSA indexer top-k gaps on Hugging Face in batch."""
    n = len(seqs)
    r_mins = torch.full((n,), 1e9)
    i_mins = torch.full((n,), 1e9)
    orig_router = qwen4_mod.Qwen4MoeTextTopKRouter.forward
    orig_sel = qwen4_mod.select_compression_indices

    def spy_router(self, hidden_states):
        logits, scores, indices = orig_router(self, hidden_states)
        sv, _ = logits.float().view(n, -1, self.num_experts).sort(dim=-1, descending=True)
        gaps = (sv[..., self.top_k - 1] - sv[..., self.top_k]).min(dim=1).values.cpu()
        torch.minimum(r_mins, gaps, out=r_mins)
        return logits, scores, indices

    def spy_sel(scores, attention_mask, budget, group_size, include_tail=True):
        res = _indexer_topk_gaps(scores, attention_mask, budget, group_size)
        if res is not None:
            gaps, need = res
            batch_gaps = gaps.masked_fill(~need, 1e9).min(dim=1).values.cpu()
            torch.minimum(i_mins, batch_gaps, out=i_mins)
        return orig_sel(scores, attention_mask, budget, group_size, include_tail=include_tail)

    qwen4_mod.Qwen4MoeTextTopKRouter.forward = spy_router
    qwen4_mod.select_compression_indices = spy_sel
    try:
        with torch.no_grad():
            ids = torch.tensor(seqs)
            if gen_len > 0:
                model.generation_config.eos_token_id = None
                _ = model.generate(ids, do_sample=False, max_new_tokens=gen_len, pad_token_id=0)
            else:
                _ = model(ids)
            if tf_tails is not None:
                tf = [seqs[b] + tf_tails[b][:-1] for b in range(n)]
                _ = model(torch.tensor(tf))
    finally:
        qwen4_mod.Qwen4MoeTextTopKRouter.forward = orig_router
        qwen4_mod.select_compression_indices = orig_sel
    return r_mins, i_mins


def find_clean_seed_and_rows(start_seed: int = 1, max_seed: int = 200):
    """Search seeds and prompt rows until BOTH HF and llama.cpp clear ROUTER_MARGIN and INDEXER_MARGIN."""
    vocab = SHAPE["vocab_size"]
    torch.manual_seed(0)
    for seed in range(start_seed, max_seed):
        model = build_model(seed)
        p8 = torch.randint(0, vocab, (1024, 8)).tolist()
        hr8, hi8 = batch_hf_margins(model, p8, gen_len=0)
        ov8 = torch.minimum(hr8, hi8)
        top8 = [p8[int(i)] for i in torch.topk(ov8, 64).indices.tolist()]
        tails = torch.randint(0, vocab, (512, PROMPT_LEN - 8)).tolist()
        p12 = [top8[i % 64] + tails[i] for i in range(512)]
        hr12, hi12 = batch_hf_margins(model, p12, gen_len=NEW)
        ov12 = torch.minimum(hr12, hi12)
        if float(hr12.max()) < ROUTER_MARGIN or float(ov12.max()) < INDEXER_MARGIN:
            continue

        top12 = [p12[int(i)] for i in torch.topk(ov12, 64).indices.tolist()]
        with tempfile.TemporaryDirectory() as folder_str:
            folder = Path(folder_str)
            model.save_pretrained(folder)
            write_minimal_tokenizer(folder)
            f32_gguf = folder / "f32.gguf"
            q4_gguf = folder / "q4.gguf"
            convert_to_f32_gguf(folder, f32_gguf)
            quantize_to_q4km(f32_gguf, q4_gguf)
            lres = dump_llama_logits(q4_gguf, folder, top12, max_new=NEW, quiet=True)["cases"]
            hr_tf, hi_tf = batch_hf_margins(model, top12, gen_len=NEW, tf_tails=[c["generated"] for c in lres])
            valid0 = [
                k for k in range(len(top12))
                if min(lres[k]["r_gap"], float(hr_tf[k])) >= ROUTER_MARGIN
                and min(lres[k]["i_gap"], float(hi_tf[k])) >= INDEXER_MARGIN
            ]
            if not valid0:
                continue
            b0 = max(valid0, key=lambda k: min(lres[k]["r_gap"], lres[k]["i_gap"], float(hr_tf[k]), float(hi_tf[k])))
            row0 = top12[b0]

            # Find row1 with distinct initial token and high forward margins
            p1_8 = torch.randint(0, vocab, (512, 8)).tolist()
            for r in p1_8:
                if r[0] == row0[0]:
                    r[0] = (row0[0] + 1) % vocab
            hr1_8, hi1_8 = batch_hf_margins(model, p1_8, gen_len=0)
            ov1_8 = torch.minimum(hr1_8, hi1_8)
            t1_8 = [p1_8[int(i)] for i in torch.topk(ov1_8, 32).indices.tolist()]
            t1_12 = [t1_8[i % 32] + torch.randint(0, vocab, (PROMPT_LEN - 8,)).tolist() for i in range(256)]
            hr1, hi1 = batch_hf_margins(model, t1_12, gen_len=0)
            ov1 = torch.minimum(hr1, hi1)
            top1_idx = torch.topk(ov1, 32).indices.tolist()
            c1s = [t1_12[int(i)] for i in top1_idx]
            lr1 = dump_llama_logits(q4_gguf, folder, c1s, max_new=0, quiet=True)["cases"]
            valid1 = [
                k for k in range(len(c1s))
                if min(lr1[k]["r_gap"], float(hr1[top1_idx[k]])) >= ROUTER_MARGIN
                and min(lr1[k]["i_gap"], float(hi1[top1_idx[k]])) >= INDEXER_MARGIN
            ]
            if not valid1:
                continue
            b1 = max(valid1, key=lambda k: min(lr1[k]["r_gap"], lr1[k]["i_gap"], float(hr1[top1_idx[k]]), float(hi1[top1_idx[k]])))
            return seed, [row0, c1s[b1]], model
    raise RuntimeError(f"no tie-free seed found in {start_seed}..{max_seed}")


def measure_hf_all(model: Qwen4MoeForCausalLM, rows: list[list[int]], llama_generated: list[int]):
    with torch.no_grad(), watch_topk_margins() as stats:
        ids = torch.tensor(rows)
        logits = model(ids).logits
        model.generation_config.eos_token_id = None
        made = model.generate(ids[:1], do_sample=False, max_new_tokens=NEW, output_scores=True,
                              return_dict_in_generate=True, pad_token_id=0)
        # Also verify teacher-forced history of llama_generated tokens
        tf_ids = torch.tensor([rows[0] + llama_generated[:-1]])
        _ = model(tf_ids)
    assert stats["router"] >= ROUTER_MARGIN, f"HF router gap {stats['router']:.4f} < {ROUTER_MARGIN}"
    assert stats["indexer"] >= INDEXER_MARGIN, f"HF indexer gap {stats['indexer']:.4f} < {INDEXER_MARGIN}"
    return logits, made, stats["router"], stats["indexer"]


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
        "--tensor-type", r"ffn_down_shexp\.weight=q8_0",
        "--tensor-type", r"attn_output\.weight=q8_0",
        "--tensor-type", "hc_=f32",
        "--tensor-type", "ssm_beta_alpha=f32",
        "--tensor-type", "ple_conv1d=f32",
        str(f32_gguf), str(out_gguf), "Q4_K_M", "2",
    ])


def dump_llama_logits(
    gguf_path: Path, folder: Path, rows: list[list[int]], max_new: int = NEW, quiet: bool = False
) -> dict:
    c_file = folder / "dump.c"
    bin_file = folder / "dump"
    ids_file = folder / "ids.txt"
    if not bin_file.exists():
        c_src = (
            LLAMA_DUMPER_C
            .replace("__ROUTER_K__", str(ROUTER_K))
            .replace("__INDEXER_K__", str(INDEXER_K))
            .replace("__SENTINEL__", repr(MISSING_GAP_SENTINEL))
        )
        c_file.write_text(c_src)
        build_bin = LLAMA_CPP_DIR / "build/bin"
        subprocess.check_call([
            "cc", "-O2", "-o", str(bin_file), str(c_file),
            f"-I{LLAMA_CPP_DIR / 'include'}",
            f"-I{LLAMA_CPP_DIR / 'ggml/include'}",
            f"-L{build_bin}",
            "-lllama", "-lggml", "-lggml-base",
            f"-Wl,-rpath,{build_bin}",
        ])
    ids_file.write_text("\n".join(" ".join(str(x) for x in r) for r in rows) + "\n")
    data = json.loads(
        subprocess.check_output(
            [str(bin_file), str(gguf_path), str(ids_file), str(max_new)],
            text=True,
            stderr=subprocess.DEVNULL if quiet else None,
        )
    )
    for idx, case in enumerate(data["cases"]):
        if case["r_gap"] >= MISSING_GAP_SENTINEL or case["i_gap"] >= MISSING_GAP_SENTINEL:
            raise RuntimeError(
                f"llama.cpp case {idx} did not observe router/indexer tensors "
                f"(r_gap={case['r_gap']}, i_gap={case['i_gap']})"
            )
    return data


def main():
    check_environment()
    out_gguf = ROOT / "test/fixtures/qwen4_gguf_q4km.gguf"
    out_json = ROOT / "test/fixtures/qwen4_gguf_q4km_golden.json"
    attempt_seed = 1
    while attempt_seed < 200:
        seed, rows, model = find_clean_seed_and_rows(start_seed=attempt_seed, max_seed=200)
        attempt_seed = seed + 1
        with tempfile.TemporaryDirectory() as folder_str:
            folder = Path(folder_str)
            model.save_pretrained(folder)
            write_minimal_tokenizer(folder)
            f32_gguf = folder / "f32.gguf"
            q4_gguf = folder / "q4.gguf"
            convert_to_f32_gguf(folder, f32_gguf)
            quantize_to_q4km(f32_gguf, q4_gguf)
            llama_dump = dump_llama_logits(q4_gguf, folder, rows)

            llama_r = min(llama_dump["cases"][0]["r_gap"], llama_dump["cases"][1]["r_gap"])
            llama_i = min(llama_dump["cases"][0]["i_gap"], llama_dump["cases"][1]["i_gap"])
            if llama_r < ROUTER_MARGIN or llama_i < INDEXER_MARGIN:
                print(f"seed {seed} failed llama.cpp tie guard (router={llama_r:.4f}, indexer={llama_i:.4f}), retrying")
                continue

            logits, made, hf_r, hf_i = measure_hf_all(model, rows, llama_dump["cases"][0]["generated"])
            llama_logits = llama_dump["cases"][0]["logits"] + llama_dump["cases"][1]["logits"]
            hf_logits = flat(logits)
            max_q_err = max(abs(a - b) for a, b in zip(llama_logits, hf_logits))
            min_router_gap = min(hf_r, llama_r)
            min_indexer_gap = min(hf_i, llama_i)
            out_gguf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(q4_gguf, out_gguf)
            gguf_sha256 = hashlib.sha256(out_gguf.read_bytes()).hexdigest()
            out_json.write_text(json.dumps({
                "seed": seed,
                "gguf_sha256": gguf_sha256,
                "rows": rows,
                "router_margin": ROUTER_MARGIN,
                "indexer_margin": INDEXER_MARGIN,
                "min_router_gap": min_router_gap,
                "min_indexer_gap": min_indexer_gap,
                "hf_min_router_gap": hf_r,
                "hf_min_indexer_gap": hf_i,
                "llama_min_router_gap": llama_r,
                "llama_min_indexer_gap": llama_i,
                "llama_logits": llama_logits,
                "llama_generated": llama_dump["cases"][0]["generated"],
                "llama_scores": llama_dump["cases"][0]["scores"],
                "hf_logits": hf_logits,
                "hf_generated": made.sequences[0, len(rows[0]):].tolist(),
                "hf_scores": [flat(step[0]) for step in made.scores],
            }) + "\n")
        print(f"seed={seed} rows={rows}")
        print(f"wrote {out_gguf} ({out_gguf.stat().st_size} bytes) and {out_json} ({out_json.stat().st_size} bytes)")
        print(f"min_router_gap={min_router_gap:.4f} (hf={hf_r:.4f}, llama={llama_r:.4f})")
        print(f"min_indexer_gap={min_indexer_gap:.4f} (hf={hf_i:.4f}, llama={llama_i:.4f})")
        print(f"max |llama(Q4_K_M) - hf(F32)| = {max_q_err:.4f}")
        return
    raise RuntimeError("no seed cleared both HF and llama.cpp tie guards")


if __name__ == "__main__":
    main()
