/* What `ggml.c` (tensors, devices) and `ggml_graph.c` (compiled graphs)
   share. Not generated: native-gen makes `ggml_native.h`. */
#ifndef TENSOR_GGML_SHARED_H
#define TENSOR_GGML_SHARED_H

#include "cchecker.h"
#include "ggml_native.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <pthread.h>

/* What a tensor holds, the code of `Types.held_code`: F32 or F16, or the blocks of a Q8_0, Q4_K or Q6_K weight. */
enum { HELD_F32 = 0, HELD_F16 = 1, HELD_Q8_0 = 2, HELD_Q4_K = 3, HELD_Q6_K = 4, HELD_BF16 = 5 };

static inline enum ggml_type held_type(int64_t held) {
  switch (held) {
    case HELD_BF16: return GGML_TYPE_BF16;
    case HELD_F16: return GGML_TYPE_F16;
    case HELD_Q8_0: return GGML_TYPE_Q8_0;
    case HELD_Q4_K: return GGML_TYPE_Q4_K;
    case HELD_Q6_K: return GGML_TYPE_Q6_K;
    default: return GGML_TYPE_F32;
  }
}

/* A queued `fn(arg)`, embedded in what it frees so queuing needs no memory. */
struct deferred {
  void (*fn)(void *);
  void *arg;
  struct deferred *next;
};

/* The memory of one tensor, shared by the handle that made it and by every graph that is bound to it: it is freed
   (under the device lock, deferred) when the last of them lets go, so a handle that is closed while a run holds it
   leaves the run its data. */
struct tg_storage {
  int refs; /* atomic */
  int kept; /* atomic: the leaves of cached graphs that stay bound to it between runs (`ggml_graph.c`) */
  int closed; /* atomic: its handle is closed */
  int32_t *mirror; /* the values of a small I32 tensor as `upload` got them, NULL once a graph writes the tensor; read
                      and dropped under the device lock */
  struct ggml_context *ctx;
  ggml_backend_buffer_t buffer;
  int64_t device;
  size_t size_asked;
  void *map; /* the file mapping that the data of a mapped tensor lives in (`ggml_map`), unmapped last; else NULL */
  size_t map_len;
  bool read_only; /* its data is a read-only mapping: a graph that writes a tensor in place refuses it (`ggml_run`) */
  struct deferred link;
};

struct ggml_TensorHandle_state {
  struct ggml_context *ctx;
  struct ggml_tensor *t;
  ggml_backend_buffer_t buffer;
  bool gpu; /* on a Vulkan or CUDA device (not the CPU): buffer operations take the device lock, loads copy through the host */
  struct tg_storage *store; /* owns ctx and buffer; NULL for a handle that was never made */
};

/* One more holder of `s`. */
CC_SHORT void tg_storage_retain(struct tg_storage *s);
/* One holder less: the last one queues the free of the memory. Never waits (a free hook calls it). */
CC_SHORT void tg_storage_release(struct tg_storage *s);
/* The handle of a tensor that graphs keep bound is closed (`closed` is set): the idle graphs let go of it
   (`ggml_graph.c`). Never waits (a free hook calls it). */
CC_SHORT void tg_closed(void);

/* The device lock: the device table, the registry, every graph build and
   run and every Vulkan buffer operation. Taking it first does the frees that
   free hooks deferred (`tg_defer`), since a hook must never wait for a graph.
   CPU and Vulkan graphs share it, so they run one at a time. */
CC_LOCK_LEVEL(1) extern pthread_mutex_t tg_device_lock;
CC_ACQUIRES(tg_device_lock) void tg_lock_device(void);
CC_RELEASES(tg_device_lock) void tg_unlock_device(void);

/* Runs `d->fn(d->arg)` under the device lock, the next time anyone takes it. */
void tg_defer(struct deferred *d);

an_term tg_error(an_env *env, const char *message);

/* The backend of `device` (a code above), opened once for the process, or
   NULL with the reason in `why`. Call under the device lock. */
ggml_backend_t tg_backend(int64_t device, char *why, size_t len);

/* Whether the process chose fp16 products on Vulkan (`ggml_vulkan_fp16`, true by default); on CUDA the same
   choice governs flash attention (exact mode skips it). */
bool tg_fp16(void);

/* Whether `scatter_add` may use the masked matmul on Vulkan: false when TENSOR_SCATTER_ADD=get_rows_back (a benchmark
   switch), read once when the process fixes its precision. */
bool tg_masked_scatter(void);

/* A fresh tensor of `ne` and `type` on `device` into `state`; false with the
   error term in `failure`. Takes the device lock itself. */
bool tg_new_tensor(an_env *env, int64_t device, const int64_t ne[4], enum ggml_type type,
                   struct ggml_TensorHandle_state *state, an_term *failure);

/* Copies `src` into `dst`, converting between F32 and I32 through the host
   when their types differ; NULL, or why it did not (an element count that
   differs, an integer beyond 2^24). `mirror` is NULL or the values of an I32
   `src` on the host, which then is not read back from its device. Call under
   the device lock. */
const char *tg_copy(struct ggml_tensor *src, struct ggml_tensor *dst, const int32_t *mirror);

/* Device codes crossing from Agentica (`src/ggml.agc`): -1 is the CPU, a
   Vulkan device i is i (0...TG_VULKAN_MAX-1) and a CUDA device i is
   TG_CUDA_BASE + i (0...TG_CUDA_MAX-1). A code's slot in the per-device
   tables (`backends` in `ggml.c`, `devices` in `ggml_graph.c`) is code + 1,
   so both tables have TG_SLOTS entries. */
#define TG_VULKAN_MAX 8
#define TG_CUDA_BASE TG_VULKAN_MAX
#define TG_CUDA_MAX 8
#define TG_SLOTS (1 + TG_VULKAN_MAX + TG_CUDA_MAX)

/* A held graph of the cache (`ggml_graph.c`). */
struct entry;
struct ggml_Lease_state {
  struct entry *e;
  bool resumed; /* this lease asked for the kept leaves of its graph (`ggml_resume`), or kept them itself */
};

void ggml_Lease_free(void *state);

/* A pin on a graph of the cache (`ggml_pin`). `id` names it among every pin of the process (0 for a pin that holds
   nothing): the graph keeps the constants of one pin bound. */
struct ggml_Pin_state {
  struct entry *e;
  int64_t id;
};

void ggml_Pin_free(void *state);

#endif
