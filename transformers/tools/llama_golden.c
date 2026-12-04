/* The golden of `qwen_check.agc` and `qwen4_slice_check.agc` made by llama.cpp from a GGUF file: for each line of
   IDS_FILE (token ids, separated by spaces) the logits of the last position, and the ids of the five largest logits
   of every position, as JSON.
   Manual, not built by CI: it needs a llama.cpp checkout and its build (libllama), pinned at commit
   74e7f44650e264c311e777cd894e24f9847dc050 (`~/.cache/ml-qwen4/llama.cpp`):

     cc -O2 -o /tmp/llama_golden tools/llama_golden.c -I$LLAMA/include -I$LLAMA/ggml/include \
        -L$BUILD/bin -lllama -lggml -lggml-base -Wl,-rpath,$BUILD/bin
     ./llama_golden [--ple-ids] [--last-bin OUT.bin] MODEL.gguf IDS_FILE > GOLDEN.json
     WEIGHTS=q8_0 QUANTIZED=1 agentica tools/qwen_check.agc MODEL.gguf GOLDEN.json cpu

   Optional flags:
     --ple-ids        capture the int32 PLE n-gram row indices from llama.cpp's ggml_get_rows input
     --last-bin PATH  write the last case's final-position logits as little-endian F32

   It runs on the CPU, with the same quantized products (Q8_0, Q4_K, Q6_K) as ggml's CPU backend in `tensor/`. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#define MAX_IDS 4096

typedef struct {
  int want;
  int32_t *ids;
  size_t count;
} PleCapture;

static bool ple_cb_eval(struct ggml_tensor *t, bool ask, void *user_data) {
  PleCapture *cap = (PleCapture *)user_data;
  if (!cap->want) return true;
  if (ask) {
    return t->op == GGML_OP_GET_ROWS && t->src[0] != NULL && t->src[1] != NULL &&
           strcmp(t->src[0]->name, "per_layer_token_embd.weight") == 0;
  }
  if (cap->ids == NULL && t->src[1] != NULL && t->src[1]->type == GGML_TYPE_I32) {
    size_t n = (size_t)ggml_nelements(t->src[1]);
    cap->ids = (int32_t *)malloc(n * sizeof(int32_t));
    if (cap->ids != NULL) {
      ggml_backend_tensor_get(t->src[1], cap->ids, 0, n * sizeof(int32_t));
      cap->count = n;
    }
  }
  return true;
}

static void top5(const float *logits, int n, int out[5]) {
  int i, k, j;

  for (k = 0; k < 5; k++) out[k] = -1;
  for (i = 0; i < n; i++) {
    for (k = 0; k < 5; k++) {
      if (out[k] < 0 || logits[i] > logits[out[k]]) {
        for (j = 4; j > k; j--) out[j] = out[j - 1];
        out[k] = i;
        break;
      }
    }
  }
}

int main(int argc, char **argv) {
  struct llama_model_params mp = llama_model_default_params();
  struct llama_context_params cp = llama_context_default_params();
  struct llama_model *model;
  struct llama_context *ctx;
  const struct llama_vocab *vocab;
  FILE *in;
  char *line = (char *)malloc(MAX_IDS * 12);
  int first = 1, n_vocab, argi = 1, want_ple = 0;
  const char *last_bin_path = NULL;
  const char *model_path = NULL;
  const char *ids_path = NULL;

  while (argi < argc && argv[argi][0] == '-') {
    if (strcmp(argv[argi], "--ple-ids") == 0) {
      want_ple = 1;
      argi++;
    } else if (strcmp(argv[argi], "--last-bin") == 0 && argi + 1 < argc) {
      last_bin_path = argv[argi + 1];
      argi += 2;
    } else {
      fprintf(stderr, "usage: llama_golden [--ple-ids] [--last-bin PATH] MODEL.gguf IDS_FILE\n");
      return 2;
    }
  }
  if (argc - argi != 2 || line == NULL) {
    fprintf(stderr, "usage: llama_golden [--ple-ids] [--last-bin PATH] MODEL.gguf IDS_FILE\n");
    return 2;
  }
  model_path = argv[argi];
  ids_path = argv[argi + 1];
  in = fopen(ids_path, "r");
  if (in == NULL) {
    fprintf(stderr, "llama_golden: cannot open %s\n", ids_path);
    return 1;
  }
  llama_backend_init();
  mp.n_gpu_layers = 0;
  model = llama_model_load_from_file(model_path, mp);
  if (model == NULL) {
    fprintf(stderr, "llama_golden: cannot load %s\n", model_path);
    return 1;
  }
  vocab = llama_model_get_vocab(model);
  n_vocab = llama_vocab_n_tokens(vocab);
  printf("{\"cases\": [");
  while (fgets(line, MAX_IDS * 12, in) != NULL) {
    llama_token ids[MAX_IDS];
    struct llama_batch batch;
    PleCapture ple_cap = {want_ple, NULL, 0};
    int n = 0, i, k;
    char *p = line, *end;
    size_t len = strlen(line);

    if (len == MAX_IDS * 12 - 1 && line[len - 1] != '\n') {
      fprintf(stderr, "llama_golden: a line is longer than %d bytes\n", MAX_IDS * 12 - 1);
      return 1;
    }
    while (n < MAX_IDS && (ids[n] = (llama_token)strtol(p, &end, 10), end != p)) {
      n++;
      p = end;
    }
    if (n == MAX_IDS && (strtol(p, &end, 10), end != p)) {
      fprintf(stderr, "llama_golden: a case has more than %d ids\n", MAX_IDS);
      return 1;
    }
    if (n == 0) continue;
    cp.n_ctx = (uint32_t)n;
    cp.n_batch = (uint32_t)n;
    cp.n_ubatch = (uint32_t)n;
    cp.cb_eval = want_ple ? ple_cb_eval : NULL;
    cp.cb_eval_user_data = want_ple ? &ple_cap : NULL;
    ctx = llama_init_from_model(model, cp);
    if (ctx == NULL) {
      fprintf(stderr, "llama_golden: no context for %d tokens\n", n);
      return 1;
    }
    batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (i = 0; i < n; i++) {
      batch.token[i] = ids[i];
      batch.pos[i] = i;
      batch.n_seq_id[i] = 1;
      batch.seq_id[i][0] = 0;
      batch.logits[i] = 1;
    }
    if (llama_decode(ctx, batch) != 0) {
      fprintf(stderr, "llama_golden: decode failed\n");
      return 1;
    }
    printf("%s{\"ids\": [", first ? "" : ", ");
    first = 0;
    for (i = 0; i < n; i++) printf("%s%d", i ? ", " : "", (int)ids[i]);
    printf("], \"last\": [");
    for (k = 0; k < n_vocab; k++) printf("%s%.9g", k ? ", " : "", (double)llama_get_logits_ith(ctx, n - 1)[k]);
    printf("], \"top5\": [");
    for (i = 0; i < n; i++) {
      int best[5];

      top5(llama_get_logits_ith(ctx, i), n_vocab, best);
      printf("%s[%d, %d, %d, %d, %d]", i ? ", " : "", best[0], best[1], best[2], best[3], best[4]);
    }
    printf("]");
    if (want_ple && ple_cap.ids != NULL) {
      size_t j;
      printf(", \"ple_ids\": [");
      for (j = 0; j < ple_cap.count; j++) printf("%s%d", j ? ", " : "", (int)ple_cap.ids[j]);
      printf("]");
    }
    printf("}");
    if (last_bin_path != NULL) {
      FILE *bin = fopen(last_bin_path, "wb");
      if (bin == NULL) {
        fprintf(stderr, "llama_golden: cannot open %s for writing\n", last_bin_path);
        return 1;
      }
      if (fwrite(llama_get_logits_ith(ctx, n - 1), sizeof(float), (size_t)n_vocab, bin) != (size_t)n_vocab) {
        fprintf(stderr, "llama_golden: short write to %s\n", last_bin_path);
        fclose(bin);
        return 1;
      }
      fclose(bin);
    }
    free(ple_cap.ids);
    llama_batch_free(batch);
    llama_free(ctx);
  }
  printf("]}\n");
  llama_model_free(model);
  llama_backend_free();
  fclose(in);
  free(line);
  return 0;
}
