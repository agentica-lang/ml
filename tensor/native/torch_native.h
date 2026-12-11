/* The C side of `extern module "torch"` in native.agc, made by native-gen.
   Do not edit it: change the .agc and make it again. */
#ifndef TORCH_NATIVE_H
#define TORCH_NATIVE_H

#include "agentica_native.h"

#if AN_API_MAJOR != 1
#error "torch_native.h needs version 1 of the native API (agentica_native.h)"
#endif
#if AN_API_MINOR < 5
#error "torch_native.h needs version 1.5 or later of the native API (agentica_native.h)"
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* A String or Bytes argument, borrowed for the call: copy it to keep it. String data is UTF-8 with no NUL at its
   end. Every header of this version of native-gen has these two, so one file can include several. */
#ifndef NATIVE_GEN_SLICES_1
#define NATIVE_GEN_SLICES_1
typedef struct {
  const char *data;
  size_t len;
} ng_str;
typedef struct {
  const uint8_t *data;
  size_t len;
} ng_buf;
#endif

/* The rows of the resource table: the TYPE of an_resource_new and an_get_resource. */
enum { TORCH_RESOURCE_TensorHandle = 0 };

/* A tensor on the libtorch backend (the CPU, or a CUDA device of a CUDA libtorch). The state owns a `torch::Tensor`
   made with `new`; `native/torch.c` deletes it in the free hook.

   Define it, and TORCH_TensorHandle_FREE (a void (*)(void *state), or NULL), before TORCH_NATIVE_MODULE.
   A parameter of this type is its state. _new makes one, with zeroed state. _get gives the state of a term
   that is an argument of this call, and NULL for any other, one made by _new in the same call included. The
   state is valid until the call returns: do not keep the pointer. */
struct torch_TensorHandle_state;
static inline struct torch_TensorHandle_state *torch_TensorHandle_new(an_env *env, an_term *out) {
  return (struct torch_TensorHandle_state *)an_resource_new(env, TORCH_RESOURCE_TensorHandle, out);
}
static inline struct torch_TensorHandle_state *torch_TensorHandle_get(an_env *env, an_term t) {
  void *state;
  return an_get_resource(env, t, TORCH_RESOURCE_TensorHandle, &state) ? (struct torch_TensorHandle_state *)state : NULL;
}

/* The Lists, Maps, Optionals and Results. A List or Map that is read is a cursor: _next gives 1 for an item, 0 at
   the end, and -1 when the item does not decode: the call has then failed with the path of the item in its own
   List or Map (an item of a List or Map read from another has the path from the inner one, `List[Float].1`),
   after `argument N: ` when the cursor came from an argument (`argument` is then N; it is 0 after _open), and
   every later _next gives -1 too, as after a failed _open. A builder makes one: _begin, then _push (_put for a
   Map), then _end. Cursors and builders hold terms: keep them in C locals, for this call only. An Optional or
   Result that is read is a struct, whose value is zero when there is none and whose error is borrowed as a String
   argument is; _get reads one held as a term. One that is made has _some or _ok (an_none and an_error make the
   others). */

typedef struct {
  an_term term;
  an_list_cursor cursor;
  size_t len;
  size_t at;
  bool failed;
  int argument; /* 1 + the index of the argument of the call it was opened for, or 0 (_open) */
} torch_list_Int;
bool torch_list_Int_open(an_env *env, an_term t, torch_list_Int *out);
int torch_list_Int_next(an_env *env, torch_list_Int *list, int64_t *out);

typedef struct {
  an_term term;
  an_list_cursor cursor;
  size_t len;
  size_t at;
  bool failed;
  int argument; /* 1 + the index of the argument of the call it was opened for, or 0 (_open) */
} torch_list_Float;
bool torch_list_Float_open(an_env *env, an_term t, torch_list_Float *out);
int torch_list_Float_next(an_env *env, torch_list_Float *list, double *out);

an_term torch_result_TensorHandle_ok(an_env *env, an_term value);

typedef struct {
  an_list_builder builder;
} torch_list_Float_builder;
void torch_list_Float_begin(an_env *env, torch_list_Float_builder *b, size_t hint);
void torch_list_Float_push(an_env *env, torch_list_Float_builder *b, double value);
an_term torch_list_Float_end(an_env *env, torch_list_Float_builder *b);

an_term torch_result_list_Float_ok(an_env *env, an_term value);

an_term torch_result_Void_ok(an_env *env, an_term value);

/* A tensor of `shape` from row-major `data` in the dtype `dtype` names
   (`TorchDtypes.code`). The values cross as doubles; an integer dtype must hold
   integral values in range, which the callers of `create` check first. */
an_term torch_create(an_env *env, int64_t device, torch_list_Int shape, torch_list_Float data, int64_t dtype);

/* A tensor of `shape` whose every element is `value`, in the dtype `dtype`
   names (`TorchDtypes.code`). No list crosses, so the element count is not
   capped by one. An integer dtype must get an integral `value` in range,
   which the callers of `fill` check first. */
an_term torch_fill(an_env *env, int64_t device, torch_list_Int shape, double value, int64_t dtype);

/* An `F32` tensor of `shape` from the little-endian floats of `format` (a
   code of `Types.file_code`) that start at byte `offset` of the file `path`.
   C reads the file into the tensor's own memory, so no value crosses as a
   list; a range past the end of the file is an error. */
an_term torch_load(an_env *env, int64_t device, ng_str path, int64_t offset, torch_list_Int shape, int64_t format, int64_t dtype);

/* The same from `data`, the bytes of the range that Agentica read
   (`TENSOR_LOAD=agentica`): the call reads them in place and widens them into
   the tensor's own memory. `data` must be exactly the range, or the call is
   an error. */
an_term torch_from_bytes(an_env *env, int64_t device, ng_buf data, torch_list_Int shape, int64_t format, int64_t dtype);

/* An `F32` tensor `[ids.size, width]` of the rows `ids` (each `row_bytes` bytes in `format`, starting at `offset` of
   `path`), read by `pread` in C. When `has_rows` is true, every id must be below `rows` and the table must fit in the
   file. */
an_term torch_load_rows(an_env *env, int64_t device, ng_str path, int64_t offset, int64_t row_bytes, int64_t format, torch_list_Int ids, bool has_rows, int64_t rows);

/* Elementwise `a + b`, two tensors of one shape. */
an_term torch_add(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* Elementwise `a * b`, two tensors of one shape. */
an_term torch_mul(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* Elementwise `a - b`, two tensors of one shape. */
an_term torch_sub(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* Elementwise `a / b`, two tensors of one shape; a zero divisor is an
   error, never an infinity that travels on as a value. */
an_term torch_div(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* Elementwise `-x`. */
an_term torch_neg(an_env *env, struct torch_TensorHandle_state *a);

/* The rank-2 product `[rows, inner] . [inner, cols]`. */
an_term torch_matmul(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* The batched product `[B..., m, k] . [B..., k, n]`: one rank of 2 or more and one batch shape. */
an_term torch_batch_matmul(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* `a . bᵀ` for `a` `[rows, inner]` and `b` `[cols, inner]`: libtorch's `linear`
   without a bias, which reads `b` as it is (no transposed copy). */
an_term torch_linear(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* `max(0, x)`, elementwise. */
an_term torch_relu(an_env *env, struct torch_TensorHandle_state *a);

/* `exp(x)`, elementwise, finite inputs only: a non-finite value is an
   error here rather than a `NaN` in the result. */
an_term torch_exp(an_env *env, struct torch_TensorHandle_state *a);

/* `log(x)`, elementwise, finite positive inputs only. */
an_term torch_log(an_env *env, struct torch_TensorHandle_state *a);

/* `sqrt(x)`, elementwise, finite inputs with `x >= 0` only. */
an_term torch_sqrt(an_env *env, struct torch_TensorHandle_state *a);

/* `base ** exponent`, elementwise over two tensors of one shape, finite
   inputs with `base > 0` only. */
an_term torch_pow(an_env *env, struct torch_TensorHandle_state *base, struct torch_TensorHandle_state *exponent);

/* Sigmoid, elementwise, finite inputs only. */
an_term torch_sigmoid(an_env *env, struct torch_TensorHandle_state *a);

/* Tanh, elementwise, finite inputs only. */
an_term torch_tanh(an_env *env, struct torch_TensorHandle_state *a);

/* The tanh approximation of GELU, elementwise, finite inputs only. */
an_term torch_gelu_tanh_approx(an_env *env, struct torch_TensorHandle_state *a);

/* The exact (erf) GELU, elementwise, finite inputs only. */
an_term torch_gelu_erf(an_env *env, struct torch_TensorHandle_state *a);

/* `a == b` elementwise as a `Bool` tensor, two tensors of one shape. */
an_term torch_eq(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* `a < b` elementwise as a `Bool` tensor, two tensors of one shape. */
an_term torch_lt(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* `cond ? a : b`: a `Bool` condition and the two same-shape, same-dtype
   tensors it picks between. */
an_term torch_where(an_env *env, struct torch_TensorHandle_state *cond, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b);

/* One step of Adam over `F32` tensors of one shape, in one pass: the weight `p`, its gradient `g` and its moments `m`
   and `v` are read, and the new weight and moments come out stacked, `[3, ...shape]`, in one new tensor. The
   arithmetic is that of `Tensor.adam_composed`, operation by operation in `F32`. A new weight or moment that is not
   finite is an error (the composition computes it and the trace's check refuses it later). */
an_term torch_adam_step(an_env *env, struct torch_TensorHandle_state *p, struct torch_TensorHandle_state *g, struct torch_TensorHandle_state *m, struct torch_TensorHandle_state *v, double lr, double beta1, double beta2, double eps, double decay, double correct1, double correct2);

/* Elementwise clamp to `[lo, hi]`, `lo <= hi`. */
an_term torch_clamp(an_env *env, struct torch_TensorHandle_state *a, double lo, double hi);

/* The sum over `axes`, dropping them or keeping them as `1` as `keep_dims`
   asks. `[]` is no reduction at all, never "every axis". */
an_term torch_sum(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int axes, bool keep_dims);

/* The mean over `axes`, same conventions as `sum`; zero reduced elements
   is an error, as in the reference, not a `NaN`. */
an_term torch_mean(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int axes, bool keep_dims);

/* The largest value over `axes`, same conventions as `sum`; an empty tensor
   is an error, as the reference says, never `-inf`. */
an_term torch_max(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int axes, bool keep_dims);

/* The first position of the largest value over `axes`, as `I64`; `[]`
   reduces nothing and answers zeros, as the reference does. */
an_term torch_argmax(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int axes, bool keep_dims);

/* The same values with `shape`; the element counts must agree. */
an_term torch_reshape(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int shape);

/* Drops the size-1 axes `axes` names, or every size-1 axis for `[]`. */
an_term torch_squeeze(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int axes);

/* Inserts a size-1 axis at `axis`. */
an_term torch_unsqueeze(an_env *env, struct torch_TensorHandle_state *a, int64_t axis);

/* The `[starts[i], ends[i])` window per axis, row-major in the result. */
an_term torch_slice(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int starts, torch_list_Int ends);

/* `a` and `b` joined along `axis`: one rank, one dtype, every other
   dimension equal. */
an_term torch_concat(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *b, int64_t axis);

/* `a` widened to `shape`: trailing axes align, size-1 axes widen. */
an_term torch_broadcast_to(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int shape);

/* The rows of `a` at the integer tensor `indices`:
   `indices.dims ++ a.dims[1:]`. */
an_term torch_gather(an_env *env, struct torch_TensorHandle_state *a, struct torch_TensorHandle_state *indices);

/* The inverse of `gather`: the rows of the float tensor `updates`
   (`indices.dims ++ tail`) added into `rows` zero rows of `tail`, each at
   the row its integer index names. A repeated index sums its rows. */
an_term torch_scatter_add(an_env *env, struct torch_TensorHandle_state *indices, struct torch_TensorHandle_state *updates, int64_t rows);

/* Reverses every axis, as the reference's `transpose` does (rank 2 swaps
   rows and columns; below rank 2 nothing changes). */
an_term torch_transpose(an_env *env, struct torch_TensorHandle_state *a);

/* The axes of `a` in the order `axes` names (output axis `i` is input axis
   `axes[i]`), copied into row-major order. */
an_term torch_permute(an_env *env, struct torch_TensorHandle_state *a, torch_list_Int axes);

/* `softmax(scale * q k^T) v` over `q` `[B, H, Sq, D]`, `k` `[B, Hkv, Sk, D]` and
   `v` `[B, Hkv, Sk, Dv]`, `Hkv` dividing `H` (query head `h` reads kv head
   `h / (H / Hkv)`). */
an_term torch_attention(an_env *env, struct torch_TensorHandle_state *q, struct torch_TensorHandle_state *k, struct torch_TensorHandle_state *v, double scale);

/* The same with the additive `mask` (`[Sq, Sk]`, or `[Bm, Hm, Sq, Sk]` with
   `Bm` in `{1, B}` and `Hm` in `{1, H}`) added to the scaled scores. */
an_term torch_attention_masked(an_env *env, struct torch_TensorHandle_state *q, struct torch_TensorHandle_state *k, struct torch_TensorHandle_state *v, struct torch_TensorHandle_state *mask, double scale);

/* Rotary embedding of `x` `[..., S, D]` by the integer `positions` `[S]`: the
   first `dims` columns turn in pairs by `positions[s] * base^(-2i/dims)`,
   the pair being `(i, i + dims/2)` with `neox` and `(2i, 2i + 1)` without,
   the other way round with `inverse`. */
an_term torch_rope(an_env *env, struct torch_TensorHandle_state *x, struct torch_TensorHandle_state *positions, double base, int64_t dims, bool neox, bool inverse);

/* `a` in the dtype `dtype` names: float to int truncates towards zero and
   range-checks, anything nonzero becomes `true`, an int width that cannot
   hold a value is an error. */
an_term torch_to_dtype(an_env *env, struct torch_TensorHandle_state *a, int64_t dtype);

/* A copy that shares no buffer with `a`. */
an_term torch_copy(an_env *env, struct torch_TensorHandle_state *a);

/* `a` in row-major order, copied when it is not already. */
an_term torch_contiguous(an_env *env, struct torch_TensorHandle_state *a);

/* `a` on `device` (`-1` CPU, `i >= 0` CUDA device `i`): the CPU <-> CUDA move of a CUDA libtorch. */
an_term torch_transfer(an_env *env, struct torch_TensorHandle_state *a, int64_t device);

/* The cross-correlation of `input` with `weight` over the last axis, moved
   by `stride`, with `padding` zeros on each side. */
an_term torch_conv1d(an_env *env, struct torch_TensorHandle_state *input, struct torch_TensorHandle_state *weight, int64_t stride, int64_t padding);

/* The mean over a window of `kernel` positions, moved by `stride`, with
   `padding` zeros on each side and a divisor of `kernel`. */
an_term torch_avg_pool1d(an_env *env, struct torch_TensorHandle_state *input, int64_t kernel, int64_t stride, int64_t padding);

/* The cross-correlation of the `[N, C, H, W]` `input` with `weight` over the last two axes, moved by `stride` with
   `padding` zeros on each side, in `groups` groups of channels. */
an_term torch_conv2d(an_env *env, struct torch_TensorHandle_state *input, struct torch_TensorHandle_state *weight, int64_t stride, int64_t padding, int64_t groups);

/* The maximum over each window of `kernel` by `kernel` positions of the `[N, C, H, W]` `input`, moved by `stride`. */
an_term torch_max_pool2d(an_env *env, struct torch_TensorHandle_state *input, int64_t kernel, int64_t stride, int64_t padding);

/* The mean over each window of `kernel` by `kernel` positions, with a divisor of `kernel * kernel`. */
an_term torch_avg_pool2d(an_env *env, struct torch_TensorHandle_state *input, int64_t kernel, int64_t stride, int64_t padding);

/* Host readback: the row-major values as storage doubles, which the caller
   tags with the tensor's dtype. `I64` values past 2^53 lose precision. */
an_term torch_readback(an_env *env, struct torch_TensorHandle_state *a);

/* How many CUDA devices this libtorch sees: 0 on a CPU build of libtorch (no CUDA compiled in), so a CUDA
   device is simply not available there. It opens no device. */
an_term torch_cuda_devices(an_env *env);

/* `[live, peak]`: the bytes of the storages that live tensors hold, and the most they held since the last call
   with `reset` true (a view shares its base's storage, which counts once). For the tests that a run frees what it is
   done with. */
an_term torch_memory(an_env *env, bool reset);

/* Appends the values of the `F32` tensor `a`, row-major and little-endian, to the existing file `path`: C writes
   them, so no value crosses as a list. */
an_term torch_append_file(an_env *env, struct torch_TensorHandle_state *a, ng_str path);

#ifdef __cplusplus
}
#endif

#endif

/* Outside the include guard, so a file that included the header before it defined the switch still gets this
   part; its own guard keeps it to one copy. */
#if defined(TORCH_NATIVE_IMPLEMENTATION) && !defined(TORCH_NATIVE_IMPLEMENTATION_DONE)
#define TORCH_NATIVE_IMPLEMENTATION_DONE
/* Declared with C linkage, so a module built as C++ exports it under its C name. */
#ifdef __cplusplus
extern "C" {
#endif
AN_EXPORT const an_module *agentica_native_init(const an_api *api);
#ifdef __cplusplus
}
#endif

#ifndef NATIVE_GEN_FAIL_1
#define NATIVE_GEN_FAIL_1
#include <stdio.h>
#include <string.h>

/* Where a decode failed: the path from the outer value in, and the type that was expected there. */
typedef struct {
  char path[192];
  size_t len;
  bool cut;
  const char *expected;
} ng_fail;

static inline bool ng_expected(ng_fail *fail, const char *expected) {
  fail->path[0] = '\0';
  fail->len = 0;
  fail->cut = false;
  fail->expected = expected;
  return false;
}

/* Puts SEGMENT in front of the path. The first one that does not fit becomes "..." and ends the path, which
   keeps its inner part. */
static inline bool ng_at(ng_fail *fail, const char *segment) {
  size_t n = strlen(segment), dot = fail->len > 0 ? 1 : 0;
  if (fail->cut) return false;
  if (n + dot + fail->len >= sizeof fail->path) {
    fail->cut = true;
    segment = "...";
    n = 3;
    if (n + dot + fail->len >= sizeof fail->path) return false;
  }
  memmove(fail->path + n + dot, fail->path, fail->len + 1);
  memcpy(fail->path, segment, n);
  if (dot) fail->path[n] = '.';
  fail->len += n + dot;
  return false;
}

static inline bool ng_leaf(ng_fail *fail, const char *expected, const char *segment) {
  ng_expected(fail, expected);
  return ng_at(fail, segment);
}

/* Fails the call with "WHERE TYPE.PATH: expected X". */
static inline bool ng_raise(an_env *env, const char *where, const char *type, ng_fail *fail) {
  char message[256];
  ng_at(fail, type);
  snprintf(message, sizeof message, "%s%s: expected %s", where, fail->path, fail->expected);
  an_raise(env, message);
  return false;
}

/* Fails the call at item INDEX (and PART of it, "key" or "value", or NULL) of a List or Map; -1 for _next. */
static inline int ng_fail_item(an_env *env, ng_fail *fail, const char *type, size_t index, const char *part) {
  char segment[48];
  if (part)
    snprintf(segment, sizeof segment, "%zu.%s", index, part);
  else
    snprintf(segment, sizeof segment, "%zu", index);
  ng_at(fail, segment);
  ng_raise(env, "", type, fail);
  return -1;
}

static inline an_term ng_fail_argument(an_env *env, ng_fail *fail, const char *type, int index) {
  char where[32];
  snprintf(where, sizeof where, "argument %d: ", index + 1);
  ng_raise(env, where, type, fail);
  return an_void(env);
}
#endif

/* A block of its own: the block above is the same in every header since 0.1.0, so a file that includes an older
   header first keeps that copy, and this one still comes in. */
#ifndef NATIVE_GEN_FAIL_ITEM_2
#define NATIVE_GEN_FAIL_ITEM_2
/* As ng_fail_item, with the "argument N: " prefix when ARGUMENT (1 + the index of the argument the cursor was
   opened for) is not 0. */
static inline int ng_fail_cursor_item(an_env *env, ng_fail *fail, const char *type, int argument, size_t index,
                                      const char *part) {
  char segment[48];
  char where[32] = "";
  if (part)
    snprintf(segment, sizeof segment, "%zu.%s", index, part);
  else
    snprintf(segment, sizeof segment, "%zu", index);
  if (argument) snprintf(where, sizeof where, "argument %d: ", argument);
  ng_at(fail, segment);
  ng_raise(env, where, type, fail);
  return -1;
}
#endif

static bool torch_native_item_Int(an_env *env, an_term x, int64_t *out, ng_fail *fail) {
  return an_get_int(env, x, &(*out)) || ng_expected(fail, "Int");
}

static bool torch_native_open_list_Int(an_env *env, an_term t, torch_list_Int *out, ng_fail *fail) {
  memset(out, 0, sizeof *out);
  out->term = t;
  if (an_list_cursor_begin(env, t, &out->cursor, &out->len)) return true;
  out->failed = true;
  return ng_expected(fail, "List[Int]");
}

bool torch_list_Int_open(an_env *env, an_term t, torch_list_Int *out) {
  ng_fail fail;
  return torch_native_open_list_Int(env, t, out, &fail) || ng_raise(env, "", "List[Int]", &fail);
}

int torch_list_Int_next(an_env *env, torch_list_Int *list, int64_t *out) {
  an_term x;
  ng_fail fail;
  size_t at = list->at;
  if (list->failed) return -1;
  if (!an_list_next(env, &list->cursor, &x)) return 0;
  list->at++;
  if (torch_native_item_Int(env, x, out, &fail)) return 1;
  list->failed = true;
  return ng_fail_cursor_item(env, &fail, "List[Int]", list->argument, at, NULL);
}

static bool torch_native_item_Float(an_env *env, an_term x, double *out, ng_fail *fail) {
  return an_get_float(env, x, &(*out)) || ng_expected(fail, "Float");
}

static bool torch_native_open_list_Float(an_env *env, an_term t, torch_list_Float *out, ng_fail *fail) {
  memset(out, 0, sizeof *out);
  out->term = t;
  if (an_list_cursor_begin(env, t, &out->cursor, &out->len)) return true;
  out->failed = true;
  return ng_expected(fail, "List[Float]");
}

bool torch_list_Float_open(an_env *env, an_term t, torch_list_Float *out) {
  ng_fail fail;
  return torch_native_open_list_Float(env, t, out, &fail) || ng_raise(env, "", "List[Float]", &fail);
}

int torch_list_Float_next(an_env *env, torch_list_Float *list, double *out) {
  an_term x;
  ng_fail fail;
  size_t at = list->at;
  if (list->failed) return -1;
  if (!an_list_next(env, &list->cursor, &x)) return 0;
  list->at++;
  if (torch_native_item_Float(env, x, out, &fail)) return 1;
  list->failed = true;
  return ng_fail_cursor_item(env, &fail, "List[Float]", list->argument, at, NULL);
}

an_term torch_result_TensorHandle_ok(an_env *env, an_term value) {
  return an_ok(env, value);
}

void torch_list_Float_begin(an_env *env, torch_list_Float_builder *b, size_t hint) { an_list_begin(env, &b->builder, hint); }

void torch_list_Float_push(an_env *env, torch_list_Float_builder *b, double value) {
  an_list_push(env, &b->builder, an_float(env, value));
}

an_term torch_list_Float_end(an_env *env, torch_list_Float_builder *b) { return an_list_end(env, &b->builder); }

an_term torch_result_list_Float_ok(an_env *env, an_term value) {
  return an_ok(env, value);
}

an_term torch_result_Void_ok(an_env *env, an_term value) {
  return an_ok(env, value);
}

static an_term torch_native_create(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  int64_t a0;
  if (!an_get_int(env, argv[0], &a0)) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  torch_list_Float a2;
  if (!torch_native_open_list_Float(env, argv[2], &a2, &fail))
    return ng_fail_argument(env, &fail, "List[Float]", 2);
  a2.argument = 3;
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  return torch_create(env, a0, a1, a2, a3);
}

static an_term torch_native_fill(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  int64_t a0;
  if (!an_get_int(env, argv[0], &a0)) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  double a2;
  if (!an_get_float(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  return torch_fill(env, a0, a1, a2, a3);
}

static an_term torch_native_load(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  int64_t a0;
  if (!an_get_int(env, argv[0], &a0)) return an_badarg(env, 0);
  ng_str a1;
  if (!an_get_string(env, argv[1], &a1.data, &a1.len)) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  torch_list_Int a3;
  if (!torch_native_open_list_Int(env, argv[3], &a3, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 3);
  a3.argument = 4;
  int64_t a4;
  if (!an_get_int(env, argv[4], &a4)) return an_badarg(env, 4);
  int64_t a5;
  if (!an_get_int(env, argv[5], &a5)) return an_badarg(env, 5);
  return torch_load(env, a0, a1, a2, a3, a4, a5);
}

static an_term torch_native_from_bytes(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  int64_t a0;
  if (!an_get_int(env, argv[0], &a0)) return an_badarg(env, 0);
  ng_buf a1;
  if (!an_get_bytes(env, argv[1], &a1.data, &a1.len)) return an_badarg(env, 1);
  torch_list_Int a2;
  if (!torch_native_open_list_Int(env, argv[2], &a2, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 2);
  a2.argument = 3;
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  int64_t a4;
  if (!an_get_int(env, argv[4], &a4)) return an_badarg(env, 4);
  return torch_from_bytes(env, a0, a1, a2, a3, a4);
}

static an_term torch_native_load_rows(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  int64_t a0;
  if (!an_get_int(env, argv[0], &a0)) return an_badarg(env, 0);
  ng_str a1;
  if (!an_get_string(env, argv[1], &a1.data, &a1.len)) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  int64_t a4;
  if (!an_get_int(env, argv[4], &a4)) return an_badarg(env, 4);
  torch_list_Int a5;
  if (!torch_native_open_list_Int(env, argv[5], &a5, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 5);
  a5.argument = 6;
  bool a6;
  if (!an_get_bool(env, argv[6], &a6)) return an_badarg(env, 6);
  int64_t a7;
  if (!an_get_int(env, argv[7], &a7)) return an_badarg(env, 7);
  return torch_load_rows(env, a0, a1, a2, a3, a4, a5, a6, a7);
}

static an_term torch_native_add(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_add(env, a0, a1);
}

static an_term torch_native_mul(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_mul(env, a0, a1);
}

static an_term torch_native_sub(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_sub(env, a0, a1);
}

static an_term torch_native_div(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_div(env, a0, a1);
}

static an_term torch_native_neg(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_neg(env, a0);
}

static an_term torch_native_matmul(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_matmul(env, a0, a1);
}

static an_term torch_native_batch_matmul(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_batch_matmul(env, a0, a1);
}

static an_term torch_native_linear(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_linear(env, a0, a1);
}

static an_term torch_native_relu(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_relu(env, a0);
}

static an_term torch_native_exp(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_exp(env, a0);
}

static an_term torch_native_log(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_log(env, a0);
}

static an_term torch_native_sqrt(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_sqrt(env, a0);
}

static an_term torch_native_pow(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_pow(env, a0, a1);
}

static an_term torch_native_sigmoid(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_sigmoid(env, a0);
}

static an_term torch_native_tanh(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_tanh(env, a0);
}

static an_term torch_native_gelu_tanh_approx(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_gelu_tanh_approx(env, a0);
}

static an_term torch_native_gelu_erf(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_gelu_erf(env, a0);
}

static an_term torch_native_eq(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_eq(env, a0, a1);
}

static an_term torch_native_lt(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_lt(env, a0, a1);
}

static an_term torch_native_where(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  struct torch_TensorHandle_state *a2 = torch_TensorHandle_get(env, argv[2]);
  if (!a2) return an_badarg(env, 2);
  return torch_where(env, a0, a1, a2);
}

static an_term torch_native_adam_step(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  struct torch_TensorHandle_state *a2 = torch_TensorHandle_get(env, argv[2]);
  if (!a2) return an_badarg(env, 2);
  struct torch_TensorHandle_state *a3 = torch_TensorHandle_get(env, argv[3]);
  if (!a3) return an_badarg(env, 3);
  double a4;
  if (!an_get_float(env, argv[4], &a4)) return an_badarg(env, 4);
  double a5;
  if (!an_get_float(env, argv[5], &a5)) return an_badarg(env, 5);
  double a6;
  if (!an_get_float(env, argv[6], &a6)) return an_badarg(env, 6);
  double a7;
  if (!an_get_float(env, argv[7], &a7)) return an_badarg(env, 7);
  double a8;
  if (!an_get_float(env, argv[8], &a8)) return an_badarg(env, 8);
  double a9;
  if (!an_get_float(env, argv[9], &a9)) return an_badarg(env, 9);
  double a10;
  if (!an_get_float(env, argv[10], &a10)) return an_badarg(env, 10);
  return torch_adam_step(env, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10);
}

static an_term torch_native_clamp(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  double a1;
  if (!an_get_float(env, argv[1], &a1)) return an_badarg(env, 1);
  double a2;
  if (!an_get_float(env, argv[2], &a2)) return an_badarg(env, 2);
  return torch_clamp(env, a0, a1, a2);
}

static an_term torch_native_sum(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  bool a2;
  if (!an_get_bool(env, argv[2], &a2)) return an_badarg(env, 2);
  return torch_sum(env, a0, a1, a2);
}

static an_term torch_native_mean(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  bool a2;
  if (!an_get_bool(env, argv[2], &a2)) return an_badarg(env, 2);
  return torch_mean(env, a0, a1, a2);
}

static an_term torch_native_max(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  bool a2;
  if (!an_get_bool(env, argv[2], &a2)) return an_badarg(env, 2);
  return torch_max(env, a0, a1, a2);
}

static an_term torch_native_argmax(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  bool a2;
  if (!an_get_bool(env, argv[2], &a2)) return an_badarg(env, 2);
  return torch_argmax(env, a0, a1, a2);
}

static an_term torch_native_reshape(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  return torch_reshape(env, a0, a1);
}

static an_term torch_native_squeeze(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  return torch_squeeze(env, a0, a1);
}

static an_term torch_native_unsqueeze(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  int64_t a1;
  if (!an_get_int(env, argv[1], &a1)) return an_badarg(env, 1);
  return torch_unsqueeze(env, a0, a1);
}

static an_term torch_native_slice(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  torch_list_Int a2;
  if (!torch_native_open_list_Int(env, argv[2], &a2, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 2);
  a2.argument = 3;
  return torch_slice(env, a0, a1, a2);
}

static an_term torch_native_concat(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  return torch_concat(env, a0, a1, a2);
}

static an_term torch_native_broadcast_to(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  return torch_broadcast_to(env, a0, a1);
}

static an_term torch_native_gather(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  return torch_gather(env, a0, a1);
}

static an_term torch_native_scatter_add(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  return torch_scatter_add(env, a0, a1, a2);
}

static an_term torch_native_transpose(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_transpose(env, a0);
}

static an_term torch_native_permute(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  ng_fail fail;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  torch_list_Int a1;
  if (!torch_native_open_list_Int(env, argv[1], &a1, &fail))
    return ng_fail_argument(env, &fail, "List[Int]", 1);
  a1.argument = 2;
  return torch_permute(env, a0, a1);
}

static an_term torch_native_attention(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  struct torch_TensorHandle_state *a2 = torch_TensorHandle_get(env, argv[2]);
  if (!a2) return an_badarg(env, 2);
  double a3;
  if (!an_get_float(env, argv[3], &a3)) return an_badarg(env, 3);
  return torch_attention(env, a0, a1, a2, a3);
}

static an_term torch_native_attention_masked(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  struct torch_TensorHandle_state *a2 = torch_TensorHandle_get(env, argv[2]);
  if (!a2) return an_badarg(env, 2);
  struct torch_TensorHandle_state *a3 = torch_TensorHandle_get(env, argv[3]);
  if (!a3) return an_badarg(env, 3);
  double a4;
  if (!an_get_float(env, argv[4], &a4)) return an_badarg(env, 4);
  return torch_attention_masked(env, a0, a1, a2, a3, a4);
}

static an_term torch_native_rope(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  double a2;
  if (!an_get_float(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  bool a4;
  if (!an_get_bool(env, argv[4], &a4)) return an_badarg(env, 4);
  bool a5;
  if (!an_get_bool(env, argv[5], &a5)) return an_badarg(env, 5);
  return torch_rope(env, a0, a1, a2, a3, a4, a5);
}

static an_term torch_native_to_dtype(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  int64_t a1;
  if (!an_get_int(env, argv[1], &a1)) return an_badarg(env, 1);
  return torch_to_dtype(env, a0, a1);
}

static an_term torch_native_copy(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_copy(env, a0);
}

static an_term torch_native_contiguous(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_contiguous(env, a0);
}

static an_term torch_native_transfer(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  int64_t a1;
  if (!an_get_int(env, argv[1], &a1)) return an_badarg(env, 1);
  return torch_transfer(env, a0, a1);
}

static an_term torch_native_conv1d(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  return torch_conv1d(env, a0, a1, a2, a3);
}

static an_term torch_native_avg_pool1d(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  int64_t a1;
  if (!an_get_int(env, argv[1], &a1)) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  return torch_avg_pool1d(env, a0, a1, a2, a3);
}

static an_term torch_native_conv2d(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  struct torch_TensorHandle_state *a1 = torch_TensorHandle_get(env, argv[1]);
  if (!a1) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  int64_t a4;
  if (!an_get_int(env, argv[4], &a4)) return an_badarg(env, 4);
  return torch_conv2d(env, a0, a1, a2, a3, a4);
}

static an_term torch_native_max_pool2d(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  int64_t a1;
  if (!an_get_int(env, argv[1], &a1)) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  return torch_max_pool2d(env, a0, a1, a2, a3);
}

static an_term torch_native_avg_pool2d(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  int64_t a1;
  if (!an_get_int(env, argv[1], &a1)) return an_badarg(env, 1);
  int64_t a2;
  if (!an_get_int(env, argv[2], &a2)) return an_badarg(env, 2);
  int64_t a3;
  if (!an_get_int(env, argv[3], &a3)) return an_badarg(env, 3);
  return torch_avg_pool2d(env, a0, a1, a2, a3);
}

static an_term torch_native_readback(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  return torch_readback(env, a0);
}

static an_term torch_native_cuda_devices(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  (void)argv;
  return torch_cuda_devices(env);
}

static an_term torch_native_memory(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  bool a0;
  if (!an_get_bool(env, argv[0], &a0)) return an_badarg(env, 0);
  return torch_memory(env, a0);
}

static an_term torch_native_append_file(an_env *env, int argc, const an_term *argv) {
  (void)argc;
  struct torch_TensorHandle_state *a0 = torch_TensorHandle_get(env, argv[0]);
  if (!a0) return an_badarg(env, 0);
  ng_str a1;
  if (!an_get_string(env, argv[1], &a1.data, &a1.len)) return an_badarg(env, 1);
  return torch_append_file(env, a0, a1);
}

static const an_function torch_native_functions[] = {
  {"create", "(Int, List[Int], List[Float], Int) -> Result[TensorHandle]", torch_native_create, AN_DIRTY | AN_FRESH},
  {"fill", "(Int, List[Int], Float, Int) -> Result[TensorHandle]", torch_native_fill, AN_DIRTY | AN_FRESH},
  {"load", "(Int, String, Int, List[Int], Int, Int) -> Result[TensorHandle]", torch_native_load, AN_DIRTY | AN_FRESH},
  {"from_bytes", "(Int, Bytes, List[Int], Int, Int) -> Result[TensorHandle]", torch_native_from_bytes, AN_DIRTY | AN_FRESH},
  {"load_rows", "(Int, String, Int, Int, Int, List[Int], Bool, Int) -> Result[TensorHandle]", torch_native_load_rows, AN_DIRTY | AN_FRESH},
  {"add", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_add, AN_DIRTY | AN_FRESH},
  {"mul", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_mul, AN_DIRTY | AN_FRESH},
  {"sub", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_sub, AN_DIRTY | AN_FRESH},
  {"div", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_div, AN_DIRTY | AN_FRESH},
  {"neg", "(TensorHandle) -> Result[TensorHandle]", torch_native_neg, AN_DIRTY | AN_FRESH},
  {"matmul", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_matmul, AN_DIRTY | AN_FRESH},
  {"batch_matmul", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_batch_matmul, AN_DIRTY | AN_FRESH},
  {"linear", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_linear, AN_DIRTY | AN_FRESH},
  {"relu", "(TensorHandle) -> Result[TensorHandle]", torch_native_relu, AN_DIRTY | AN_FRESH},
  {"exp", "(TensorHandle) -> Result[TensorHandle]", torch_native_exp, AN_DIRTY | AN_FRESH},
  {"log", "(TensorHandle) -> Result[TensorHandle]", torch_native_log, AN_DIRTY | AN_FRESH},
  {"sqrt", "(TensorHandle) -> Result[TensorHandle]", torch_native_sqrt, AN_DIRTY | AN_FRESH},
  {"pow", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_pow, AN_DIRTY | AN_FRESH},
  {"sigmoid", "(TensorHandle) -> Result[TensorHandle]", torch_native_sigmoid, AN_DIRTY | AN_FRESH},
  {"tanh", "(TensorHandle) -> Result[TensorHandle]", torch_native_tanh, AN_DIRTY | AN_FRESH},
  {"gelu_tanh_approx", "(TensorHandle) -> Result[TensorHandle]", torch_native_gelu_tanh_approx, AN_DIRTY | AN_FRESH},
  {"gelu_erf", "(TensorHandle) -> Result[TensorHandle]", torch_native_gelu_erf, AN_DIRTY | AN_FRESH},
  {"eq", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_eq, AN_DIRTY | AN_FRESH},
  {"lt", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_lt, AN_DIRTY | AN_FRESH},
  {"where", "(TensorHandle, TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_where, AN_DIRTY | AN_FRESH},
  {"adam_step", "(TensorHandle, TensorHandle, TensorHandle, TensorHandle, Float, Float, Float, Float, Float, Float, Float) -> Result[TensorHandle]", torch_native_adam_step, AN_DIRTY | AN_FRESH},
  {"clamp", "(TensorHandle, Float, Float) -> Result[TensorHandle]", torch_native_clamp, AN_DIRTY | AN_FRESH},
  {"sum", "(TensorHandle, List[Int], Bool) -> Result[TensorHandle]", torch_native_sum, AN_DIRTY | AN_FRESH},
  {"mean", "(TensorHandle, List[Int], Bool) -> Result[TensorHandle]", torch_native_mean, AN_DIRTY | AN_FRESH},
  {"max", "(TensorHandle, List[Int], Bool) -> Result[TensorHandle]", torch_native_max, AN_DIRTY | AN_FRESH},
  {"argmax", "(TensorHandle, List[Int], Bool) -> Result[TensorHandle]", torch_native_argmax, AN_DIRTY | AN_FRESH},
  {"reshape", "(TensorHandle, List[Int]) -> Result[TensorHandle]", torch_native_reshape, AN_DIRTY | AN_FRESH},
  {"squeeze", "(TensorHandle, List[Int]) -> Result[TensorHandle]", torch_native_squeeze, AN_DIRTY | AN_FRESH},
  {"unsqueeze", "(TensorHandle, Int) -> Result[TensorHandle]", torch_native_unsqueeze, AN_DIRTY | AN_FRESH},
  {"slice", "(TensorHandle, List[Int], List[Int]) -> Result[TensorHandle]", torch_native_slice, AN_DIRTY | AN_FRESH},
  {"concat", "(TensorHandle, TensorHandle, Int) -> Result[TensorHandle]", torch_native_concat, AN_DIRTY | AN_FRESH},
  {"broadcast_to", "(TensorHandle, List[Int]) -> Result[TensorHandle]", torch_native_broadcast_to, AN_DIRTY | AN_FRESH},
  {"gather", "(TensorHandle, TensorHandle) -> Result[TensorHandle]", torch_native_gather, AN_DIRTY | AN_FRESH},
  {"scatter_add", "(TensorHandle, TensorHandle, Int) -> Result[TensorHandle]", torch_native_scatter_add, AN_DIRTY | AN_FRESH},
  {"transpose", "(TensorHandle) -> Result[TensorHandle]", torch_native_transpose, AN_DIRTY | AN_FRESH},
  {"permute", "(TensorHandle, List[Int]) -> Result[TensorHandle]", torch_native_permute, AN_DIRTY | AN_FRESH},
  {"attention", "(TensorHandle, TensorHandle, TensorHandle, Float) -> Result[TensorHandle]", torch_native_attention, AN_DIRTY | AN_FRESH},
  {"attention_masked", "(TensorHandle, TensorHandle, TensorHandle, TensorHandle, Float) -> Result[TensorHandle]", torch_native_attention_masked, AN_DIRTY | AN_FRESH},
  {"rope", "(TensorHandle, TensorHandle, Float, Int, Bool, Bool) -> Result[TensorHandle]", torch_native_rope, AN_DIRTY | AN_FRESH},
  {"to_dtype", "(TensorHandle, Int) -> Result[TensorHandle]", torch_native_to_dtype, AN_DIRTY | AN_FRESH},
  {"copy", "(TensorHandle) -> Result[TensorHandle]", torch_native_copy, AN_DIRTY | AN_FRESH},
  {"contiguous", "(TensorHandle) -> Result[TensorHandle]", torch_native_contiguous, AN_DIRTY | AN_FRESH},
  {"transfer", "(TensorHandle, Int) -> Result[TensorHandle]", torch_native_transfer, AN_DIRTY | AN_FRESH},
  {"conv1d", "(TensorHandle, TensorHandle, Int, Int) -> Result[TensorHandle]", torch_native_conv1d, AN_DIRTY | AN_FRESH},
  {"avg_pool1d", "(TensorHandle, Int, Int, Int) -> Result[TensorHandle]", torch_native_avg_pool1d, AN_DIRTY | AN_FRESH},
  {"conv2d", "(TensorHandle, TensorHandle, Int, Int, Int) -> Result[TensorHandle]", torch_native_conv2d, AN_DIRTY | AN_FRESH},
  {"max_pool2d", "(TensorHandle, Int, Int, Int) -> Result[TensorHandle]", torch_native_max_pool2d, AN_DIRTY | AN_FRESH},
  {"avg_pool2d", "(TensorHandle, Int, Int, Int) -> Result[TensorHandle]", torch_native_avg_pool2d, AN_DIRTY | AN_FRESH},
  {"readback", "(TensorHandle) -> Result[List[Float]]", torch_native_readback, AN_DIRTY},
  {"cuda_devices", "() -> Int", torch_native_cuda_devices, AN_DIRTY},
  {"memory", "(Bool) -> Result[List[Float]]", torch_native_memory, AN_DIRTY},
  {"append_file", "(TensorHandle, String) -> Result[Void]", torch_native_append_file, AN_DIRTY},
};

/* Ends the module's one .c file: the tables and agentica_native_init. LOAD is NULL or a const char *(*)(void)
   that runs once at the first call, and refuses the module with the message it returns. */
#define TORCH_NATIVE_MODULE(LOAD) \
  static const an_resource_type torch_native_resources[] = { \
    {"TensorHandle", sizeof(struct torch_TensorHandle_state), TORCH_TensorHandle_FREE}, \
  }; \
  AN_MODULE_TABLES("torch", torch_native_functions, 57, NULL, 0, torch_native_resources, 1, LOAD)
#endif
