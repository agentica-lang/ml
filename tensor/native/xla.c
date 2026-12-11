/* The thin C layer of `src/xla/native.agc`: XLA through the PJRT C API of a plugin loaded with `dlopen`, our CPU
   plugin or AWS Neuron's (`src/xla/device.agc`)
   (`tensor/DESIGN.md` §7). Nothing of XLA is linked at build time; `pjrt_c_api.h` is the header of the API the
   plugin speaks, vendored with its notice: the header is PJRT 0.81 and a plugin may speak a later minor (0.117 in the
   release xla-c9276de87e15), which `load_plugin` accepts.

   One client serves the process, with every device it can address; a `device` argument is an index into them. A
   buffer lives on one device, and a program is compiled for one and runs there, or for several (`parts`,
   ml#250): XLA's SPMD partitioner splits it as its Shardy annotations (`sdy.sharding`) say, and a run takes each
   device's shards. A buffer and a program are
   refcounted, so a run (`Call`) holds what it reads even when its handle is closed meanwhile. */
#if !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#define XLA_NATIVE_IMPLEMENTATION
#include "cchecker.h"
#include "xla_native.h"

#include "float_file.h"
#include "pjrt_c_api.h"

#include <dlfcn.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* The dtype codes of `src/xla.agc` (`code_of`), in order. */
enum { DT_F32, DT_F64, DT_I32, DT_I64, DT_I16, DT_I8, DT_U8, DT_BOOL, DT_F16, DT_BF16, DT_F8E4M3, DT_COUNT };
static const PJRT_Buffer_Type TYPES[DT_COUNT] = {
    PJRT_Buffer_Type_F32, PJRT_Buffer_Type_F64, PJRT_Buffer_Type_S32, PJRT_Buffer_Type_S64,
    PJRT_Buffer_Type_S16, PJRT_Buffer_Type_S8,  PJRT_Buffer_Type_U8,  PJRT_Buffer_Type_PRED,
    PJRT_Buffer_Type_F16, PJRT_Buffer_Type_BF16, PJRT_Buffer_Type_F8E4M3,
};
static const size_t SIZES[DT_COUNT] = {4, 8, 4, 8, 2, 1, 1, 1, 2, 2, 1};

#define MAX_RANK 16
#define FP8_MAX 240.0f

/* Set once by `xla_open`, under `open_lock`; `api` is published last (release), so a reader that sees it sees the
   client and the devices. */
CC_LOCK_LEVEL(1) static pthread_mutex_t open_lock = PTHREAD_MUTEX_INITIALIZER;
static const PJRT_Api *api; /* atomic */
static PJRT_Client *client;
static PJRT_Device **devices; /* the addressable devices, `ndevices` of them */
static int64_t *device_ids;   /* the global id of each, for a device assignment */
static size_t ndevices;
static char *opened_path;
static int64_t opened_cpu_devices;
static const PJRT_Api *initialized; /* the plugin whose Plugin_Initialize ran, under `open_lock` */
static int64_t live_buffers; /* atomic: for a test (`xla_buffers`) */
/* The bytes of the buffers alive (`xla_buffer_bytes`), all atomic and relaxed: a buffer is freed on finalizer paths,
   which never block. The peak is raised by a compare-and-swap; a read is not one snapshot of the three. */
static int64_t live_bytes;
static int64_t peak_bytes;
static int64_t unknown_buffers; /* the buffers alive whose size the plugin did not tell */
static int64_t unknown_seen;    /* 1 when a buffer of unknown size lived since the last read */

/* What the host asked of the plugin since the process began, for the host-gap benchmark (`xla_stats`): the
   counts and the ns spent inside the plugin's calls. Atomic and relaxed, one clock read at each end of a call. */
enum { ST_UPLOADS, ST_READBACKS, ST_EXECUTES, ST_BUFFERS, ST_UPLOAD_NS, ST_READBACK_NS, ST_EXECUTE_NS, ST_COUNT };
static int64_t stats[ST_COUNT];

static void stat_add(int what, int64_t n) { __atomic_add_fetch(&stats[what], n, __ATOMIC_RELAXED); }

static int64_t now_ns(void) {
  struct timespec t;

  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

/* Neuron's plugin (C++, no Python) reads NEURON_CC_FLAGS for `neuronx-cc`, and its compile cache keys a module by a
   hash of the flags; that it reads the variable at each compile, not once, is still to be checked on inf2 (ml#490).
   So a compile whose flags differ from `opened_cc_flags` sets the variable to them and puts the opened value back
   after it; a compile with the opened flags leaves the environment alone. While the variable is set, another thread's
   `getenv` races the `setenv` (no lock orders them), and a process started then inherits it: the cost of the one way
   to pass the flags that the plugin has. `opened_cc_flags` is the variable when the plugin opened; both are set by `xla_open`.
   A CPU or CUDA plugin reads no such variable: `sets_cc_flags` is false and the environment is left alone, unless
   AGENTICA_ML_XLA_CC_FLAGS=1 asks for it (a test, `xla_flags_test.agc`). NEURON_SCRATCHPAD_PAGE_SIZE, which
   `xla_scratchpad` sets before the plugin opens, races other threads' `getenv` the same way. */
static char *opened_cc_flags;
static bool opened_cc_flags_set; /* the variable was there, maybe empty: else a compile unsets it after */
static bool sets_cc_flags;
/* NEURON_SCRATCHPAD_PAGE_SIZE (MB) when the plugin opened, 0 unset, -1 not a positive number: Neuron's runtime reads
   it then, and a program's `--hbm-scratchpad-page-size` must match it (`xla_scratchpad`). Set before `api` is
   published, so read without a lock once `loaded()`. */
static int64_t opened_page_mb;
static int64_t page_mb(void);
static int64_t positive_env(const char *name, int64_t otherwise);
static int64_t cpus_half(void);
/* Whether the plugin compiles a program for no device in particular (`compile_portable_executable`), run on the
   device of its call: 0 not known yet, 1 it does, -1 it does not and each device compiles its own (atomic). It turns
   -1 when a portable compile is refused, when a portable run fails, or at open under AGENTICA_ML_XLA_PORTABLE=0 or
   on Neuron's plugin. */
static int portable;
/* The gate of the compiles while `sets_cc_flags` (minutes each on Neuron, ml#521): the compiles inside it all have
   the flags `gate_flags`, which NEURON_CC_FLAGS holds, so no compile sees another's flags. A compile with those flags
   joins the ones running, up to `gate_bound` at once; one with other flags waits until none runs, then sets the
   variable. While one waits for other flags, a compile that came after it does not join, and when the gate empties
   only such a waiter goes in, so it is not starved; those that waited before the last switch of the flags still join
   (`gate_era`). The last to leave puts the opened value back, and `gate_flags` keeps the last flags. */
CC_LOCK_LEVEL(3) static pthread_mutex_t gate_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gate_changed = PTHREAD_COND_INITIALIZER;
static char *gate_flags;      /* the flags of the compiles inside, or of the last ones; NULL before the first */
static size_t gate_inside;
static size_t gate_switchers; /* waiting compiles whose flags are not `gate_flags` */
static uint64_t gate_era;     /* one more at each switch of the flags */
static size_t gate_bound;     /* set at open: AGENTICA_ML_XLA_COMPILES, else half the CPUs, at least 1 */
static size_t gate_peak;      /* the most compiles inside at once, for a test (`xla_compile_peak`) */
static int64_t compile_delay_ms; /* set at open: AGENTICA_ML_XLA_COMPILE_DELAY_MS, a slow compile for a test */

struct buffer {
  int refs; /* atomic */
  PJRT_Buffer *b;
  int64_t device;
  int64_t bytes; /* -1 when not known */
};

/* A compiled program. The cache holds one count while it lists it, and each `Program` and `Call` one more. */
struct program {
  int refs; /* atomic */
  PJRT_LoadedExecutable *exe;
  size_t outputs;
  int64_t device;
  int64_t *parts; /* the devices of a program split over several (SPMD), `nparts` of them; NULL for one */
  size_t nparts;
  int64_t *out_bytes; /* the bytes of each of the `outputs * max(nparts, 1)` outputs of a run, NULL until one ran; atomic */
  int out_unknown; /* atomic: 1 once a run could not get every size from the plugin, so that no later run asks again */
  char *text; /* the key with `flags`, `len` bytes */
  size_t len;
  char *flags; /* the flags of Neuron's compiler it was compiled with, `flags_len` bytes */
  size_t flags_len;
  int64_t *donated; /* the inputs the program updates in place, `ndonated` of them */
  size_t ndonated;
  struct program *next; /* the cache's list, most recently used first, under `cache_lock` */
};

/* The programs compiled lately, by their text: a trace compiled again (`Trace.eval` per step, a `Trace.compile` after
   `Trace.close`) finds its program here. At most CACHE_SIZE; the least recently used one that only the cache holds
   goes first. */
#define CACHE_SIZE 32
CC_LOCK_LEVEL(2) CC_NO_SYSCALL_UNDER() static pthread_mutex_t cache_lock = PTHREAD_MUTEX_INITIALIZER;
static struct program *cache_head;
static int cache_count;
static int64_t compiled_count; /* atomic: for a test (`xla_compiles`) */

struct xla_Buffer_state {
  struct buffer *buffer;
};

struct xla_Program_state {
  struct program *program;
  int64_t device; /* where it runs: `program->device`, or any when that is ANY_DEVICE */
};

struct xla_Call_state {
  bool ran;
  struct program *program;
  int64_t device;
  struct buffer **args;
  size_t count, cap;
  PJRT_Event **done; /* the completion events of a run started and not waited for (`xla_execute_start`) */
  size_t ndone;
};

/* A readback started and not waited for (`xla_read_start`): the host bytes the plugin writes, until its event fires. */
struct xla_Read_state {
  void *bytes;
  int64_t count;
  int dtype;
  PJRT_Event *event;
  struct buffer *source; /* held until the copy is done */
};

static const PJRT_Api *loaded(void) { return __atomic_load_n(&api, __ATOMIC_ACQUIRE); }

/* Copies the message of `err` into `out` and destroys it. */
static void message_of(const PJRT_Api *a, PJRT_Error *err, char *out, size_t size) {
  PJRT_Error_Message_Args m = {.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = err};
  PJRT_Error_Destroy_Args d = {.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE, .error = err};

  a->PJRT_Error_Message(&m);
  snprintf(out, size, "%.*s", (int)(m.message_size < 1000 ? m.message_size : 1000), m.message);
  a->PJRT_Error_Destroy(&d);
}

static an_term failed(an_env *env, const char *message) { return an_error(env, message, strlen(message)); }

/* Whether the plugin is loaded and `d` indexes one of its devices; else false, with the error term in `failure`. */
static bool device_ok(an_env *env, int64_t d, an_term *failure) {
  char text[96];

  if (loaded() == NULL) return *failure = failed(env, "the XLA plugin is not loaded"), false;
  if (d >= 0 && (uint64_t)d < ndevices) return true;
  snprintf(text, sizeof text, "no XLA device %lld: the plugin serves %zu", (long long)d, ndevices);
  *failure = failed(env, text);
  return false;
}

/* The error of a PJRT call, `what: message`. */
static an_term pjrt_failed(an_env *env, PJRT_Error *err, const char *what) {
  char text[1024], line[1200];

  message_of(loaded(), err, text, sizeof text);
  snprintf(line, sizeof line, "%s: %s", what, text);
  return failed(env, line);
}

/* Waits for `ev` and destroys it; the error of the event, or NULL. */
static PJRT_Error *await_event(PJRT_Event *ev) {
  const PJRT_Api *a = loaded();
  PJRT_Error *err;

  if (ev == NULL) return NULL;
  PJRT_Event_Await_Args w = {.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE, .event = ev};
  err = a->PJRT_Event_Await(&w);
  PJRT_Event_Destroy_Args d = {.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = ev};
  a->PJRT_Event_Destroy(&d);
  return err;
}

/* Destroys the PJRT buffer `pb`; a failure has nothing left to tell. */
static void buffer_drop(const PJRT_Api *a, PJRT_Buffer *pb) {
  PJRT_Buffer_Destroy_Args d = {.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE, .buffer = pb};
  PJRT_Error *err = a->PJRT_Buffer_Destroy(&d);

  if (err != NULL) {
    char ignored[8];
    message_of(a, err, ignored, sizeof ignored);
  }
}

static void buffer_release(struct buffer *b) {
  if (b == NULL || __atomic_sub_fetch(&b->refs, 1, __ATOMIC_ACQ_REL) > 0) return;
  buffer_drop(loaded(), b->b);
  if (b->bytes < 0) {
    __atomic_sub_fetch(&unknown_buffers, 1, __ATOMIC_RELAXED);
  } else {
    __atomic_sub_fetch(&live_bytes, b->bytes, __ATOMIC_RELAXED);
  }
  free(b);
  __atomic_sub_fetch(&live_buffers, 1, __ATOMIC_RELAXED);
}

/* The bytes `pb` holds on its device, or -1 when the plugin does not tell. It waits for the buffer to be ready first
   (a run's output is read this way only on the first run of a program, see `out_bytes`). */
static int64_t buffer_size(PJRT_Buffer *pb) {
  const PJRT_Api *a = loaded();
  PJRT_Buffer_OnDeviceSizeInBytes_Args size = {.struct_size = PJRT_Buffer_OnDeviceSizeInBytes_Args_STRUCT_SIZE,
                                               .buffer = pb};
  PJRT_Error *err;

  if (a->struct_size < offsetof(PJRT_Api, PJRT_Buffer_OnDeviceSizeInBytes) + sizeof a->PJRT_Buffer_OnDeviceSizeInBytes ||
      a->PJRT_Buffer_OnDeviceSizeInBytes == NULL)
    return -1;
  if (a->PJRT_Buffer_ReadyEvent != NULL) {
    PJRT_Buffer_ReadyEvent_Args re = {.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE, .buffer = pb};

    err = a->PJRT_Buffer_ReadyEvent(&re);
    if (err == NULL) err = await_event(re.event);
    if (err != NULL) {
      char ignored[8];
      message_of(a, err, ignored, sizeof ignored);
      return -1;
    }
  }
  err = a->PJRT_Buffer_OnDeviceSizeInBytes(&size);
  if (err != NULL) {
    char ignored[8];
    message_of(a, err, ignored, sizeof ignored);
    return -1;
  }
  return size.on_device_size_in_bytes > INT64_MAX ? -1 : (int64_t)size.on_device_size_in_bytes;
}

/* `buffer_new` asks the plugin for the size of a buffer, or takes it as not known without asking. */
#define BYTES_ASK (-1)
#define BYTES_UNKNOWN (-2)

/* A new buffer of one count over `pb`, on the device of index `device`, or NULL. `bytes` is its size when the caller
   knows it (an upload: its dtype and dims; a copy: the source's), else BYTES_ASK (the plugin is asked) or
   BYTES_UNKNOWN (it is not). */
static struct buffer *buffer_new(PJRT_Buffer *pb, int64_t device, int64_t bytes) {
  struct buffer *b = (struct buffer *)malloc(sizeof *b);
  int64_t live, peak;

  if (b == NULL) return NULL;
  b->refs = 1;
  b->b = pb;
  b->device = device;
  b->bytes = bytes >= 0 ? bytes : bytes == BYTES_ASK ? buffer_size(pb) : -1;
  if (b->bytes < 0) {
    __atomic_add_fetch(&unknown_buffers, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&unknown_seen, 1, __ATOMIC_RELAXED);
  } else {
    live = __atomic_add_fetch(&live_bytes, b->bytes, __ATOMIC_RELAXED);
    peak = __atomic_load_n(&peak_bytes, __ATOMIC_RELAXED);
    while (live > peak && !__atomic_compare_exchange_n(&peak_bytes, &peak, live, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
  }
  __atomic_add_fetch(&live_buffers, 1, __ATOMIC_RELAXED);
  stat_add(ST_BUFFERS, 1);
  return b;
}

static void program_release(struct program *p) {
  if (p == NULL || __atomic_sub_fetch(&p->refs, 1, __ATOMIC_ACQ_REL) > 0) return;
  PJRT_LoadedExecutable_Destroy_Args d = {.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE,
                                          .executable = p->exe};
  PJRT_Error *err = loaded()->PJRT_LoadedExecutable_Destroy(&d);
  if (err != NULL) {
    char ignored[8];
    message_of(loaded(), err, ignored, sizeof ignored);
  }
  free(p->out_bytes);
  free(p->text);
  free(p->flags);
  free(p->donated);
  free(p->parts);
  free(p);
}

/* What a program is in the cache: its text and flags, its outputs and its device, or its devices (`parts`). */
struct key {
  ng_str text;
  ng_str flags;
  size_t outputs;
  int64_t device;
  const int64_t *parts;
  size_t nparts;
};

static bool same_key(const struct program *p, const struct key *k) {
  return p->len == k->text.len && p->flags_len == k->flags.len && p->outputs == k->outputs && p->device == k->device &&
         p->nparts == k->nparts && (k->nparts == 0 || memcmp(p->parts, k->parts, k->nparts * sizeof *k->parts) == 0) &&
         memcmp(p->text, k->text.data, k->text.len) == 0 && memcmp(p->flags, k->flags.data, k->flags.len) == 0;
}

/* The listed program of `k` under `cache_lock`, moved to the front, or NULL. */
static struct program *cache_lookup(const struct key *k) {
  struct program **at, *p;

  for (at = &cache_head; (p = *at) != NULL; at = &p->next) {
    if (same_key(p, k)) {
      *at = p->next;
      p->next = cache_head;
      cache_head = p;
      return p;
    }
  }
  return NULL;
}

/* The cached program of `k` with one more count, or NULL. */
static struct program *cache_find(const struct key *k) {
  struct program *p;

  pthread_mutex_lock(&cache_lock);
  p = cache_lookup(k);
  if (p != NULL) __atomic_add_fetch(&p->refs, 1, __ATOMIC_RELAXED);
  pthread_mutex_unlock(&cache_lock);
  return p;
}

/* Lists `p` (which has its caller's count) in the cache, which takes one more count, and returns it; when another
   task listed the same key first, `p` goes and the listed one comes back with one more count. While the cache is
   over CACHE_SIZE, the least recently used programs that only the cache holds leave it; their counts go after the
   lock. */
static struct program *cache_add(struct program *p) {
  struct program **at, **oldest, *listed, *gone = NULL;
  struct key k = {.text = {.data = p->text, .len = p->len},
                  .flags = {.data = p->flags, .len = p->flags_len},
                  .outputs = p->outputs,
                  .device = p->device,
                  .parts = p->parts,
                  .nparts = p->nparts};

  pthread_mutex_lock(&cache_lock);
  listed = cache_lookup(&k);
  if (listed != NULL) {
    __atomic_add_fetch(&listed->refs, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&cache_lock);
    program_release(p);
    return listed;
  }
  __atomic_add_fetch(&p->refs, 1, __ATOMIC_RELAXED);
  p->next = cache_head;
  cache_head = p;
  cache_count++;
  while (cache_count > CACHE_SIZE) {
    oldest = NULL;
    for (at = &p->next; (listed = *at) != NULL; at = &listed->next) {
      if (__atomic_load_n(&listed->refs, __ATOMIC_ACQUIRE) == 1) oldest = at;
    }
    if (oldest == NULL) break;
    listed = *oldest;
    *oldest = listed->next;
    listed->next = gone;
    gone = listed;
    cache_count--;
  }
  pthread_mutex_unlock(&cache_lock);
  while (gone != NULL) {
    listed = gone;
    gone = gone->next;
    program_release(listed);
  }
  return p;
}

CC_SHORT static void xla_Buffer_free(void *state) {
  struct xla_Buffer_state *self = (struct xla_Buffer_state *)state;

  buffer_release(self->buffer);
  self->buffer = NULL;
}

CC_SHORT static void xla_Program_free(void *state) {
  struct xla_Program_state *self = (struct xla_Program_state *)state;

  program_release(self->program);
  self->program = NULL;
}

/* Lets go of what `c` holds: a call runs once, and the outputs of its run keep it as their origin, so it must hold
   nothing after the run. */
static void call_clear(struct xla_Call_state *c) {
  size_t i;
  const PJRT_Api *a = loaded();

  for (i = 0; i < c->ndone; i++) {
    if (c->done[i] == NULL) continue;
    PJRT_Event_Destroy_Args d = {.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = c->done[i]};
    a->PJRT_Event_Destroy(&d);
  }
  free(c->done);
  for (i = 0; i < c->count; i++) buffer_release(c->args[i]);
  free(c->args);
  program_release(c->program);
  memset(c, 0, sizeof *c);
}

CC_SHORT static void xla_Call_free(void *state) { call_clear((struct xla_Call_state *)state); }

/* What an orphaned readback keeps until the plugin has written its bytes. Two parties reach it, the callback of its
   event and the code that registered the callback, and the last of them frees it: a plugin may call back inline for an
   event that is ready, inside the registration, and the event must not be destroyed while the plugin is still in it. */
struct orphan {
  void *bytes;
  struct buffer *source;
  PJRT_Event *event;
  int arrived;
};

static void event_drop(PJRT_Event *event) {
  PJRT_Event_Destroy_Args d = {.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = event};
  loaded()->PJRT_Event_Destroy(&d);
}

static void orphan_arrive(struct orphan *o) {
  if (__atomic_add_fetch(&o->arrived, 1, __ATOMIC_ACQ_REL) != 2) return;
  event_drop(o->event);
  free(o->bytes);
  buffer_release(o->source);
  free(o);
}

static void orphan_done(PJRT_Error *err, void *arg) {
  if (err != NULL) {
    char ignored[8];
    message_of(loaded(), err, ignored, sizeof ignored);
  }
  orphan_arrive((struct orphan *)arg);
}

/* A readback freed before its wait: the plugin may still be writing `bytes`, so they go when the event fires, never
   under a wait (a free hook does not block). */
CC_SHORT static void xla_Read_free(void *state) {
  struct xla_Read_state *r = (struct xla_Read_state *)state;
  struct orphan *o;

  if (r->event != NULL) {
    o = (struct orphan *)malloc(sizeof *o);
    if (o != NULL) {
      o->bytes = r->bytes;
      o->source = r->source;
      o->event = r->event;
      o->arrived = 0;
      PJRT_Event_OnReady_Args on = {.struct_size = PJRT_Event_OnReady_Args_STRUCT_SIZE,
                                    .event = r->event,
                                    .callback = orphan_done,
                                    .user_arg = o};
      PJRT_Error *err = loaded()->PJRT_Event_OnReady(&on);
      if (err == NULL) {
        memset(r, 0, sizeof *r);
        orphan_arrive(o);
        return;
      }
      char ignored[8];
      message_of(loaded(), err, ignored, sizeof ignored);
      free(o);
    }
    /* no callback to be had: the bytes stay, a leak the size of one id, and not a write into freed memory; the event
       and the hold on the buffer go */
    event_drop(r->event);
    buffer_release(r->source);
    memset(r, 0, sizeof *r);
    return;
  }
  free(r->bytes);
  buffer_release(r->source);
  memset(r, 0, sizeof *r);
}
#define XLA_Read_FREE xla_Read_free
#define XLA_Buffer_FREE xla_Buffer_free
#define XLA_Program_FREE xla_Program_free
#define XLA_Call_FREE xla_Call_free

an_term xla_arch(an_env *env) {
#if defined(__x86_64__)
  return an_string(env, "x86_64", 6);
#elif defined(__aarch64__)
  return an_string(env, "aarch64", 7);
#else
  return an_string(env, "other", 5);
#endif
}

/* Destroys `c`, a client that did not come to serve. */
static void client_drop(const PJRT_Api *a, PJRT_Client *c) {
  PJRT_Client_Destroy_Args cd = {.struct_size = PJRT_Client_Destroy_Args_STRUCT_SIZE, .client = c};
  PJRT_Error *dropped = a->PJRT_Client_Destroy(&cd);

  if (dropped != NULL) {
    char ignored[8];
    message_of(a, dropped, ignored, sizeof ignored);
  }
}

/* The addressable devices of `c` and their global ids, copied into `devices` and `device_ids`: NULL, or the error of
   the plugin. `problem` says why there are none when the plugin did not fail. */
static PJRT_Error *list_devices(const PJRT_Api *a, PJRT_Client *c, const char **problem) {
  PJRT_Error *err;
  size_t i, n;

  PJRT_Client_AddressableDevices_Args ad = {.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE,
                                            .client = c};
  err = a->PJRT_Client_AddressableDevices(&ad);
  if (err != NULL) return err;
  n = ad.num_addressable_devices;
  if (n == 0) return *problem = "has no device", NULL;
  devices = (PJRT_Device **)malloc(n * sizeof *devices);
  device_ids = (int64_t *)malloc(n * sizeof *device_ids);
  if (devices == NULL || device_ids == NULL) {
    free(devices);
    free(device_ids);
    devices = NULL;
    device_ids = NULL;
    return *problem = "did not start: out of memory", NULL;
  }
  for (i = 0; i < n && err == NULL; i++) {
    devices[i] = ad.addressable_devices[i];
    PJRT_Device_GetDescription_Args gd = {.struct_size = PJRT_Device_GetDescription_Args_STRUCT_SIZE,
                                          .device = devices[i]};
    err = a->PJRT_Device_GetDescription(&gd);
    if (err == NULL) {
      PJRT_DeviceDescription_Id_Args id = {.struct_size = PJRT_DeviceDescription_Id_Args_STRUCT_SIZE,
                                           .device_description = gd.device_description};
      err = a->PJRT_DeviceDescription_Id(&id);
      device_ids[i] = id.id;
    }
  }
  if (err != NULL) {
    free(devices);
    free(device_ids);
    devices = NULL;
    device_ids = NULL;
    return err;
  }
  ndevices = n;
  return NULL;
}

/* Loads the plugin and makes the client, with `cpu_devices` host devices when above 0; a message in `why` on failure,
   which leaves nothing loaded. */
static bool load_plugin(const char *path, int64_t cpu_devices, char *why, size_t size) {
  void *lib;
  const PJRT_Api *(*get_api)(void);
  const PJRT_Api *a;
  PJRT_Error *err = NULL;
  const char *problem = NULL;

#if defined(__x86_64__)
  /* The plugin is built for AVX: loading it on a CPU without would end the process (SIGILL). */
  if (!__builtin_cpu_supports("avx")) {
    snprintf(why, size, "the XLA plugin needs a CPU with AVX");
    return false;
  }
#endif
  lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (lib == NULL) {
    snprintf(why, size, "cannot load the XLA plugin %s: %s", path, dlerror());
    return false;
  }
  *(void **)(&get_api) = dlsym(lib, "GetPjrtApi");
  if (get_api == NULL || (a = get_api()) == NULL) {
    snprintf(why, size, "%s has no GetPjrtApi: it is not a PJRT plugin", path);
    dlclose(lib);
    return false;
  }
  if (a->pjrt_api_version.major_version != PJRT_API_MAJOR || a->pjrt_api_version.minor_version < PJRT_API_MINOR) {
    snprintf(why, size, "the XLA plugin %s speaks PJRT %d.%d, this module needs %d.%d or a later minor", path,
             a->pjrt_api_version.major_version, a->pjrt_api_version.minor_version, PJRT_API_MAJOR, PJRT_API_MINOR);
    dlclose(lib);
    return false;
  }
  /* A failure after this keeps the library open (dlopen counts it), so a later try finds it initialized. */
  if (initialized != a) {
    PJRT_Plugin_Initialize_Args init = {.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
    err = a->PJRT_Plugin_Initialize(&init);
    if (err == NULL) initialized = a;
  }
  if (err == NULL) {
    /* The plugin's default options, but for `cpu_device_count` when asked: only a CPU plugin knows it. */
    PJRT_NamedValue count = {.struct_size = PJRT_NamedValue_STRUCT_SIZE,
                             .name = "cpu_device_count",
                             .name_size = 16,
                             .type = PJRT_NamedValue_kInt64,
                             .int64_value = cpu_devices,
                             .value_size = 1};
    PJRT_Client_Create_Args cc = {.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE,
                                  .create_options = cpu_devices > 0 ? &count : NULL,
                                  .num_options = cpu_devices > 0 ? 1 : 0};
    err = a->PJRT_Client_Create(&cc);
    /* Retry once without options when the plugin `AGENTICA_ML_CUDA_PLUGIN` names fails to create its client
       (it refuses `cpu_device_count`): only for that plugin (a CPU plugin that fails here keeps its error
       rather than silently opening with the default device count) and only when host devices were asked for
       (`cpu_devices > 0`, the `AGENTICA_ML_XLA_CPU_DEVICES` test knob; the usual ask is 0, no options at all).
       The first error is discarded on purpose and, if the retry fails too, its error is the one reported below. */
    const char *cuda_plugin = getenv("AGENTICA_ML_CUDA_PLUGIN");
    if (err != NULL && cpu_devices > 0 && cuda_plugin != NULL && strcmp(cuda_plugin, path) == 0) {
      PJRT_Error_Destroy_Args d = {.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE, .error = err};
      a->PJRT_Error_Destroy(&d);
      cc.create_options = NULL;
      cc.num_options = 0;
      err = a->PJRT_Client_Create(&cc);
    }
    if (err == NULL) {
      err = list_devices(a, cc.client, &problem);
      if (err == NULL && problem == NULL) {
        PJRT_Client_PlatformName_Args pn = {.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE,
                                            .client = cc.client};
        PJRT_Error *unnamed = a->PJRT_Client_PlatformName(&pn);
        if (unnamed != NULL) {
          char ignored[1];
          message_of(a, unnamed, ignored, sizeof ignored);
          pn.platform_name = NULL;
        }
        /* An unnamed plugin is taken as Neuron's: a plugin that does not read the variable ignores it. */
        const char *forced = getenv("AGENTICA_ML_XLA_CC_FLAGS");
        sets_cc_flags = pn.platform_name == NULL ||
                        (pn.platform_name_size == 6 && memcmp(pn.platform_name, "neuron", 6) == 0) ||
                        (forced != NULL && strcmp(forced, "1") == 0);
        /* Neuron's plugin compiles a portable program but cannot run it on a core past the first ("cannot reserve
           thunk execution on a null device", inf2.xlarge, neuronx-cc 2.28, ml#508): each core compiles its own.
           AGENTICA_ML_XLA_PORTABLE=1 tries portable programs anyway. */
        const char *wanted = getenv("AGENTICA_ML_XLA_PORTABLE");
        if (pn.platform_name != NULL && pn.platform_name_size == 6 && memcmp(pn.platform_name, "neuron", 6) == 0 &&
            (wanted == NULL || strcmp(wanted, "1") != 0))
          __atomic_store_n(&portable, -1, __ATOMIC_RELAXED);
        client = cc.client;
        __atomic_store_n(&api, a, __ATOMIC_RELEASE);
        return true;
      }
      client_drop(a, cc.client);
      if (err == NULL) {
        snprintf(why, size, "the XLA plugin %s %s", path, problem);
        return false;
      }
    }
  }
  {
    char text[1024];

    message_of(a, err, text, sizeof text);
    snprintf(why, size, "the XLA plugin %s did not start: %s", path, text);
  }
  return false;
}

an_term xla_open(an_env *env, ng_str path, int64_t cpu_devices) {
  char why[1400], *copy, *flags = NULL;
  const char *given;
  bool ok;

  if (cpu_devices < 0) cpu_devices = 0;
  copy = (char *)malloc(path.len + 1);
  if (copy == NULL) return failed(env, "out of memory");
  memcpy(copy, path.data, path.len);
  copy[path.len] = '\0';
  pthread_mutex_lock(&open_lock);
  if (opened_path != NULL) {
    ok = strcmp(opened_path, copy) == 0 && opened_cpu_devices == cpu_devices;
    if (!ok) {
      snprintf(why, sizeof why, "the XLA plugin %s (%lld CPU devices asked) is loaded already, not %s (%lld)",
               opened_path, (long long)opened_cpu_devices, copy, (long long)cpu_devices);
    }
    free(copy);
  } else {
    /* No compile runs before a plugin opens, so the variable is the caller's own here. */
    given = getenv("NEURON_CC_FLAGS");
    flags = strdup(given != NULL ? given : "");
    if (flags == NULL) {
      pthread_mutex_unlock(&open_lock);
      free(copy);
      return failed(env, "out of memory");
    }
    free(opened_cc_flags);
    opened_cc_flags = flags;
    opened_cc_flags_set = given != NULL;
    opened_page_mb = page_mb();
    given = getenv("AGENTICA_ML_XLA_PORTABLE");
    if (given != NULL && strcmp(given, "0") == 0) __atomic_store_n(&portable, -1, __ATOMIC_RELAXED);
    gate_bound = (size_t)positive_env("AGENTICA_ML_XLA_COMPILES", cpus_half());
    compile_delay_ms = positive_env("AGENTICA_ML_XLA_COMPILE_DELAY_MS", 0);
    flags = NULL;
    ok = load_plugin(copy, cpu_devices, why, sizeof why);
    if (ok) {
      opened_path = copy;
      opened_cpu_devices = cpu_devices;
    } else {
      free(copy);
    }
  }
  pthread_mutex_unlock(&open_lock);
  free(flags);
  if (!ok) return failed(env, why);
  return xla_result_Void_ok(env, an_void(env));
}

/* The variable `name` when it is a positive number, else `otherwise`. */
static int64_t positive_env(const char *name, int64_t otherwise) {
  const char *given = getenv(name);
  char *end;
  long long v;

  if (given == NULL || *given == '\0') return otherwise;
  errno = 0;
  v = strtoll(given, &end, 10);
  if (errno != 0 || *end != '\0' || v <= 0) return otherwise;
  return (int64_t)v;
}

/* Half the CPUs online, at least 1: each of Neuron's compiles takes CPU and memory. */
static int64_t cpus_half(void) {
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n >= 2 ? (int64_t)(n / 2) : 1;
}

/* NEURON_SCRATCHPAD_PAGE_SIZE in MB, 0 when it is unset or empty, -1 when it is anything else but a positive number. */
static int64_t page_mb(void) {
  const char *given = getenv("NEURON_SCRATCHPAD_PAGE_SIZE");
  char *end;
  long long v;

  if (given == NULL || *given == '\0') return 0;
  errno = 0;
  v = strtoll(given, &end, 10);
  return *end == '\0' && errno == 0 && v > 0 ? (int64_t)v : -1;
}

an_term xla_scratchpad(an_env *env, int64_t mb) {
  int64_t now;
  char text[24];

  if (loaded() != NULL) return an_int(env, opened_page_mb);
  pthread_mutex_lock(&open_lock);
  if (opened_path != NULL) {
    now = opened_page_mb;
  } else {
    /* Before the plugin opens nothing reads the variable, and a value the caller set wins. */
    now = page_mb();
    if (now == 0 && getenv("NEURON_SCRATCHPAD_PAGE_SIZE") == NULL && mb > 0) {
      snprintf(text, sizeof text, "%lld", (long long)mb);
      if (setenv("NEURON_SCRATCHPAD_PAGE_SIZE", text, 1) == 0) now = mb;
    }
  }
  pthread_mutex_unlock(&open_lock);
  return an_int(env, now);
}

an_term xla_cc_flags(an_env *env) {
  const char *flags;

  if (loaded() != NULL) return an_string(env, opened_cc_flags, strlen(opened_cc_flags));
  flags = getenv("NEURON_CC_FLAGS");
  if (flags == NULL) flags = "";
  return an_string(env, flags, strlen(flags));
}

an_term xla_devices(an_env *env) { return an_int(env, loaded() != NULL ? (int64_t)ndevices : 0); }

/* The dimensions of `shape` into `dims`, their element count into `count`; an error term on failure. */
static bool dims_of(an_env *env, xla_list_Int *shape, int64_t *dims, size_t *rank, int64_t *count, an_term *failure) {
  int64_t dim;
  int code;

  *rank = 0;
  *count = 1;
  while ((code = xla_list_Int_next(env, shape, &dim)) == 1) {
    if (dim < 0) return *failure = failed(env, "a shape holds no negative dimension"), false;
    if (*rank == MAX_RANK) return *failure = failed(env, "the XLA backend holds tensors of rank 16 at most"), false;
    if (dim > 0 && *count > INT64_MAX / 8 / dim) return *failure = failed(env, "the tensor is too large"), false;
    *count *= dim;
    dims[(*rank)++] = dim;
  }
  if (code < 0) return *failure = an_void(env), false;
  return true;
}

/* The IEEE binary16 bits of `x`, rounded to nearest even straight from the double (one rounding); a value past 65504
   rounds to an infinity, and a NaN stays one. */
static uint16_t half_bits(double x) {
  uint64_t bits, m, half, rem, mid;
  uint32_t sign;
  int e, he, shift;

  memcpy(&bits, &x, sizeof bits);
  sign = (uint32_t)(bits >> 48) & 0x8000u;
  e = (int)((bits >> 52) & 0x7FFu);
  m = bits & 0xFFFFFFFFFFFFFull;
  if (e == 0x7FF) return (uint16_t)(sign | 0x7C00u | (m != 0 ? 0x200u : 0));
  he = e - 1008; /* the exponent biased for binary16: e - 1023 + 15 */
  if (he >= 31) return (uint16_t)(sign | 0x7C00u);
  if (he <= 0) {
    if (he < -10) return (uint16_t)sign;
    m |= 0x10000000000000ull;
    shift = 43 - he;
    half = m >> shift;
    rem = m & ((1ull << shift) - 1);
    mid = 1ull << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) half++;
    return (uint16_t)(sign | half);
  }
  half = ((uint64_t)he << 10) | (m >> 42);
  rem = m & 0x3FFFFFFFFFFull;
  mid = 0x20000000000ull;
  if (rem > mid || (rem == mid && (half & 1u))) half++;
  return (uint16_t)(sign | half);
}

static uint16_t bf16_bits(double x) {
  uint64_t bits, m, b, rem, mid;
  uint32_t sign;
  int e, be, shift;

  memcpy(&bits, &x, sizeof bits);
  sign = (uint32_t)(bits >> 48) & 0x8000u;
  e = (int)((bits >> 52) & 0x7FFu);
  m = bits & 0xFFFFFFFFFFFFFull;
  if (e == 0x7FF) {
    if (m == 0) return (uint16_t)(sign | 0x7F80u);
    b = m >> 45;
    return (uint16_t)(sign | 0x7F80u | (b != 0 ? b : 0x40u));
  }
  be = e - 896;
  if (be >= 255) return (uint16_t)(sign | 0x7F80u);
  if (be <= 0) {
    if (be < -7) return (uint16_t)sign;
    m |= 0x10000000000000ull;
    shift = 46 - be;
    b = m >> shift;
    rem = m & ((1ull << shift) - 1);
    mid = 1ull << (shift - 1);
    if (rem > mid || (rem == mid && (b & 1u))) b++;
    return (uint16_t)(sign | b);
  }
  b = ((uint64_t)be << 7) | (m >> 45);
  rem = m & 0x1FFFFFFFFFFFull;
  mid = 0x100000000000ull;
  if (rem > mid || (rem == mid && (b & 1u))) b++;
  return (uint16_t)(sign | b);
}

static uint8_t fp8_bits(double x) {
  uint64_t bits, magnitude, rounded, significand;
  unsigned exponent, shift;
  uint8_t sign;

  memcpy(&bits, &x, sizeof bits);
  magnitude = bits & UINT64_C(0x7fffffffffffffff);
  sign = (uint8_t)((bits >> 56) & 0x80);
  if (magnitude > UINT64_C(0x7ff0000000000000)) return sign | 0x7c;
  if (magnitude == UINT64_C(0x7ff0000000000000)) return sign | 0x78;
  if (x >= FP8_MAX || x <= -FP8_MAX) return sign | 0x77;
  exponent = (unsigned)(magnitude >> 52);
  if (exponent < 1013) return sign;
  if (exponent >= 1017) {
    rounded = ((magnitude + 0xffffffffffff + ((magnitude >> 49) & 1)) >> 49) - (1016 * 8);
  } else {
    shift = 1066 - exponent;
    significand = (magnitude & UINT64_C(0xfffffffffffff)) | UINT64_C(0x10000000000000);
    rounded = (significand + (UINT64_C(1) << (shift - 1)) - 1 + ((significand >> shift) & 1)) >> shift;
  }
  return sign | (uint8_t)rounded;
}

static float fp8_value(uint8_t bits) {
  uint16_t sign = (uint16_t)(bits & 0x80) << 8;
  uint8_t exponent = (bits >> 3) & 0xf;
  uint8_t mantissa = bits & 7;

  if (exponent == 0) return (sign ? -0x1p-9f : 0x1p-9f) * mantissa;
  if (exponent == 15) return ff_half(sign | 0x7c00 | ((uint16_t)mantissa << 7));
  return ff_half(sign | ((uint16_t)(exponent + 8) << 10) | ((uint16_t)mantissa << 7));
}

static void store(void *bytes, int dtype, int64_t i, double x) {
  switch (dtype) {
  case DT_F32: ((float *)bytes)[i] = (float)x; break;
  case DT_F64: ((double *)bytes)[i] = x; break;
  case DT_I32: ((int32_t *)bytes)[i] = (int32_t)x; break;
  case DT_I64: ((int64_t *)bytes)[i] = (int64_t)x; break;
  case DT_I16: ((int16_t *)bytes)[i] = (int16_t)x; break;
  case DT_I8: ((int8_t *)bytes)[i] = (int8_t)x; break;
  case DT_U8: ((uint8_t *)bytes)[i] = (uint8_t)x; break;
  case DT_F16: ((uint16_t *)bytes)[i] = half_bits(x); break;
  case DT_BF16: ((uint16_t *)bytes)[i] = bf16_bits(x); break;
  case DT_F8E4M3: ((uint8_t *)bytes)[i] = fp8_bits(x); break;
  default: ((uint8_t *)bytes)[i] = x != 0.0; break;
  }
}

static double load(const void *bytes, int dtype, int64_t i) {
  switch (dtype) {
  case DT_F32: return (double)((const float *)bytes)[i];
  case DT_F64: return ((const double *)bytes)[i];
  case DT_I32: return (double)((const int32_t *)bytes)[i];
  case DT_I64: return (double)((const int64_t *)bytes)[i];
  case DT_I16: return (double)((const int16_t *)bytes)[i];
  case DT_I8: return (double)((const int8_t *)bytes)[i];
  case DT_U8: return (double)((const uint8_t *)bytes)[i];
  case DT_F16: return (double)ff_half(((const uint16_t *)bytes)[i]);
  case DT_BF16: return (double)ff_bfloat(((const uint16_t *)bytes)[i]);
  case DT_F8E4M3: return (double)fp8_value(((const uint8_t *)bytes)[i]);
  default: return ((const uint8_t *)bytes)[i] ? 1.0 : 0.0;
  }
}

/* A new buffer on the device of index `device` from the host `bytes`. */
static bool upload_buffer(an_env *env, const void *bytes, int dtype, const int64_t *dims, size_t rank, int64_t device,
                          struct buffer **out, an_term *failure) {
  const PJRT_Api *a = loaded();
  struct buffer *b;
  PJRT_Error *err;
  int64_t logical = 1;
  size_t i;

  PJRT_Client_BufferFromHostBuffer_Args args = {
      .struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
      .client = client,
      .data = bytes,
      .type = TYPES[dtype],
      .dims = dims,
      .num_dims = rank,
      .host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall,
      .device = devices[device],
  };
  int64_t started = now_ns();
  err = a->PJRT_Client_BufferFromHostBuffer(&args);
  if (err == NULL) err = await_event(args.done_with_host_buffer);
  stat_add(ST_UPLOADS, 1);
  stat_add(ST_UPLOAD_NS, now_ns() - started);
  if (err != NULL) {
    if (args.buffer != NULL) {
      buffer_drop(a, args.buffer);
    }
    *failure = pjrt_failed(env, err, "the upload failed");
    return false;
  }
  for (i = 0; i < rank; i++) logical *= dims[i];
  b = buffer_new(args.buffer, device, logical * (int64_t)SIZES[dtype]);
  if (b == NULL) {
    buffer_drop(a, args.buffer);
    *failure = failed(env, "out of memory");
    return false;
  }
  *out = b;
  return true;
}

static an_term put(an_env *env, const void *bytes, int dtype, const int64_t *dims, size_t rank, int64_t device) {
  an_term term, failure;
  struct buffer *buffer;

  if (!upload_buffer(env, bytes, dtype, dims, rank, device, &buffer, &failure)) return failure;
  xla_Buffer_new(env, &term)->buffer = buffer;
  return xla_result_Buffer_ok(env, term);
}

/* Host memory for `count` elements of `dtype`, or NULL. */
static void *host(int64_t count, int dtype) { return malloc((size_t)(count > 0 ? count : 1) * SIZES[dtype]); }

an_term xla_upload(an_env *env, xla_list_Int shape, xla_list_Float data, int64_t dtype, int64_t device) {
  int64_t dims[MAX_RANK], count, i = 0;
  size_t rank;
  double x;
  int code;
  void *bytes;
  an_term failure, out;

  if (!device_ok(env, device, &failure)) return failure;
  if (dtype < 0 || dtype >= DT_COUNT) return failed(env, "an unknown dtype code");
  if (!dims_of(env, &shape, dims, &rank, &count, &failure)) return failure;
  if ((int64_t)data.len != count) return failed(env, "the values do not match the shape");
  bytes = host(count, (int)dtype);
  if (bytes == NULL) return failed(env, "out of memory");
  while ((code = xla_list_Float_next(env, &data, &x)) == 1) store(bytes, (int)dtype, i++, x);
  if (code < 0) {
    free(bytes);
    return an_void(env);
  }
  out = put(env, bytes, (int)dtype, dims, rank, device);
  free(bytes);
  return out;
}

/* Whether the `need` bytes at `offset` of the file `path` are inside it: a cheap check before the host buffer is
   allocated; `ff_read` still opens and checks the file itself. */
static bool range_in_file(const char *path, size_t path_len, int64_t offset, int64_t need) {
  char name[FF_PATH_MAX];
  struct stat st;

  if (path_len >= sizeof name) return false;
  memcpy(name, path, path_len);
  name[path_len] = 0;
  if (stat(name, &st) != 0 || offset < 0) return false;
  return offset <= (int64_t)st.st_size && need <= (int64_t)st.st_size - offset;
}

/* An F32 buffer of `shape` from the range at `offset` of the file `path`, or from `data` (`path` NULL), which `format`
   holds (a float format or the blocks of a quantized one): widened straight into the host buffer, with no list in
   between. The file is checked against the range and `data` against the length of the shape before a value is read. */
static an_term loaded_floats(an_env *env, xla_list_Int *shape, const char *path, size_t path_len, int64_t offset,
                             const uint8_t *data, size_t len, int64_t format, int64_t dtype, int64_t device) {
  int64_t dims[MAX_RANK], count, i;
  size_t rank;
  char why[FF_PATH_MAX + 160];
  an_term failure, out;
  float *values;
  int64_t need;
  bool read;

  if (!device_ok(env, device, &failure)) return failure;
  if (dtype != DT_F32 && dtype != DT_F16 && dtype != DT_BF16) return failed(env, "a file is read as F32, F16 or BF16");
  if (!dims_of(env, shape, dims, &rank, &count, &failure)) return failure;
  if (dtype == DT_BF16) {
    uint16_t *words = (uint16_t *)host(count, DT_BF16);
    if (words == NULL) return failed(env, "out of memory");
    read = path != NULL ? ff_read_bf16(path, path_len, offset, count, format, words, 1, why, sizeof why)
                        : ff_bf16_from_bytes(data, len, count, format, words, why, sizeof why);
    out = read ? put(env, words, DT_BF16, dims, rank, device) : failed(env, why);
    free(words);
    return out;
  }
  need = ff_bytes(format, count);
  if (need >= 0 && path == NULL && (size_t)need != len) return failed(env, "the bytes are not the length of the shape");
  if (need >= 0 && path != NULL && !range_in_file(path, path_len, offset, need)) {
    return failed(env, "the range reaches past the end of the file");
  }
  values = (float *)host(count, DT_F32);
  if (values == NULL) return failed(env, "out of memory");
  read = path != NULL ? ff_read(path, path_len, offset, count, format, values, why, sizeof why)
                      : ff_from_bytes(data, len, count, format, values, why, sizeof why);
  if (!read) {
    free(values);
    return failed(env, why);
  }
  if (dtype == DT_F16) {
    uint16_t *halves = (uint16_t *)host(count, DT_F16);

    if (halves == NULL) {
      free(values);
      return failed(env, "out of memory");
    }
    for (i = 0; i < count; i++) {
      if (values[i] > 65504.0f || values[i] < -65504.0f) {
        snprintf(why, sizeof why, "the value %g at element %lld is outside what F16 holds (up to 65504)",
                 (double)values[i], (long long)i);
        free(values);
        free(halves);
        return failed(env, why);
      }
      halves[i] = half_bits(values[i]);
    }
    free(values);
    out = put(env, halves, DT_F16, dims, rank, device);
    free(halves);
    return out;
  }
  out = put(env, values, DT_F32, dims, rank, device);
  free(values);
  return out;
}

an_term xla_load(an_env *env, ng_str path, int64_t offset, xla_list_Int shape, int64_t format, int64_t dtype,
                 int64_t device) {
  return loaded_floats(env, &shape, path.data, path.len, offset, NULL, 0, format, dtype, device);
}

an_term xla_load_fp8(an_env *env, ng_str path, int64_t offset, xla_list_Int shape, int64_t format,
                    xla_list_Int part_shape, xla_list_Int start, int64_t device) {
  int64_t dims[MAX_RANK], part[MAX_RANK], first[MAX_RANK], count, elements, unused, bytes, rows, width, row, col;
  size_t rank;
  uint8_t *packed;
  float *values, *scales;
  struct buffer *weight_buf, *scale_buf;
  char why[FF_PATH_MAX + 160];
  an_term failure, weight, scale;
  xla_list_Buffer_builder out;
  bool uploaded = false;

  if (!device_ok(env, device, &failure)) return failure;
  if (!dims_of(env, &shape, dims, &rank, &count, &failure)) return failure;
  if (rank != 2 || count == 0) return failed(env, "FP8 weights need a nonempty matrix");
  if (!dims_of(env, &part_shape, part, &rank, &elements, &failure)) return failure;
  if (rank != 2 || elements == 0) return failed(env, "an FP8 shard needs a nonempty matrix");
  if (!dims_of(env, &start, first, &rank, &unused, &failure)) return failure;
  if (rank != 2 || first[0] > dims[0] - part[0] || first[1] > dims[1] - part[1])
    return failed(env, "the FP8 shard is outside the matrix");
  if (format != FF_F32 && format != FF_BF16 && format != FF_F16)
    return failed(env, "FP8 weights need an F32, BF16 or F16 source");
  bytes = ff_bytes(format, count);
  if (!range_in_file(path.data, path.len, offset, bytes)) return failed(env, "the range reaches past the end of the file");

  rows = part[0];
  width = dims[1];
  values = calloc((size_t)(rows * width), sizeof *values);
  packed = host(elements, DT_F8E4M3);
  scales = host(rows, DT_F32);
  if (values == NULL || packed == NULL || scales == NULL) {
    failure = failed(env, "out of memory");
    goto done;
  }
  offset += first[0] * width * (int64_t)ff_width(format);
  if (!ff_read(path.data, path.len, offset, rows * width, format, values, why, sizeof why)) {
    failure = failed(env, why);
    goto done;
  }
  for (row = 0; row < rows; row++) {
    const float *source = values + row * width;
    float max = 0.0f;
    for (col = 0; col < width; col++) {
      float x = source[col];
      if (!isfinite(x)) {
        failure = failed(env, "FP8 weights need finite values");
        goto done;
      }
      if (x < 0.0f) x = -x;
      if (x > max) max = x;
    }
    scales[row] = max / FP8_MAX;
    if (scales[row] < 0x1p-126f) scales[row] = 0x1p-126f;
    for (col = 0; col < part[1]; col++)
      packed[col * rows + row] = fp8_bits((double)source[first[1] + col] / scales[row]);
  }
  dims[0] = part[1];
  dims[1] = rows;
  if (!upload_buffer(env, packed, DT_F8E4M3, dims, 2, device, &weight_buf, &failure)) goto done;
  if (!upload_buffer(env, scales, DT_F32, &rows, 1, device, &scale_buf, &failure)) {
    buffer_release(weight_buf);
    goto done;
  }
  uploaded = true;

done:
  free(scales);
  free(packed);
  free(values);
  if (!uploaded) return failure;
  xla_Buffer_new(env, &weight)->buffer = weight_buf;
  xla_Buffer_new(env, &scale)->buffer = scale_buf;
  xla_list_Buffer_begin(env, &out, 2);
  xla_list_Buffer_push(env, &out, weight);
  xla_list_Buffer_push(env, &out, scale);
  return xla_result_list_Buffer_ok(env, xla_list_Buffer_end(env, &out));
}

an_term xla_from_bytes(an_env *env, ng_buf data, xla_list_Int shape, int64_t format, int64_t dtype, int64_t device) {
  return loaded_floats(env, &shape, NULL, 0, 0, data.data, data.len, format, dtype, device);
}

an_term xla_load_rows(an_env *env, ng_str path, int64_t offset, int64_t row_bytes, int64_t format, xla_list_Int ids,
                      bool has_rows, int64_t rows, int64_t device) {
  int64_t dims[2], width, dim, i = 0;
  size_t count = ids.len;
  char why[FF_PATH_MAX + 160];
  int64_t *row_ids;
  float *values;
  an_term failure, out;
  bool read;
  int code;

  if (!device_ok(env, device, &failure)) return failure;
  if (!ff_row_width(format, row_bytes, &width, why, sizeof why)) return failed(env, why);
  if (count > 0 && width > INT64_MAX / 4 / (int64_t)count) return failed(env, "the tensor is too large");
  row_ids = (int64_t *)malloc((count > 0 ? count : 1) * sizeof(int64_t));
  if (row_ids == NULL) return failed(env, "out of memory");
  while ((code = xla_list_Int_next(env, &ids, &dim)) == 1 && i < (int64_t)count) row_ids[i++] = dim;
  if (code < 0) {
    free(row_ids);
    return an_void(env);
  }
  if (i != (int64_t)count || code == 1) {
    free(row_ids);
    return failed(env, "invalid row id list");
  }
  values = (float *)host((int64_t)count * width, DT_F32);
  if (values == NULL) {
    free(row_ids);
    return failed(env, "out of memory");
  }
  read = ff_read_rows(path.data, path.len, offset, row_bytes, format, row_ids, (int64_t)count, has_rows, rows, values,
                      why, sizeof why);
  free(row_ids);
  if (!read) {
    free(values);
    return failed(env, why);
  }
  dims[0] = (int64_t)count;
  dims[1] = width;
  out = put(env, values, DT_F32, dims, 2, device);
  free(values);
  return out;
}

an_term xla_filled(an_env *env, xla_list_Int shape, double value, int64_t dtype, int64_t device) {
  int64_t dims[MAX_RANK], count, i;
  size_t rank;
  void *bytes;
  an_term failure, out;

  if (!device_ok(env, device, &failure)) return failure;
  if (dtype < 0 || dtype >= DT_COUNT) return failed(env, "an unknown dtype code");
  if (!dims_of(env, &shape, dims, &rank, &count, &failure)) return failure;
  bytes = host(count, (int)dtype);
  if (bytes == NULL) return failed(env, "out of memory");
  for (i = 0; i < count; i++) store(bytes, (int)dtype, i, value);
  out = put(env, bytes, (int)dtype, dims, rank, device);
  free(bytes);
  return out;
}

an_term xla_copy(an_env *env, struct xla_Buffer_state *b, int64_t device) {
  const PJRT_Api *a = loaded();
  struct buffer *moved;
  an_term failure, term;
  PJRT_Error *err;

  if (!device_ok(env, device, &failure)) return failure;
  if (b->buffer == NULL) return failed(env, "a copy of a closed buffer");
  if (b->buffer->device == device) return failed(env, "a copy onto the device the buffer is on");
  PJRT_Buffer_CopyToDevice_Args cp = {.struct_size = PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE,
                                      .buffer = b->buffer->b,
                                      .dst_device = devices[device]};
  err = a->PJRT_Buffer_CopyToDevice(&cp);
  if (err != NULL) return pjrt_failed(env, err, "the copy failed");
  /* Waited for, as an upload is: the source may be closed as soon as this returns. */
  PJRT_Buffer_ReadyEvent_Args re = {.struct_size = PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE, .buffer = cp.dst_buffer};
  err = a->PJRT_Buffer_ReadyEvent(&re);
  if (err == NULL) err = await_event(re.event);
  moved = err == NULL ? buffer_new(cp.dst_buffer, device, b->buffer->bytes) : NULL;
  if (moved == NULL) {
    buffer_drop(a, cp.dst_buffer);
    if (err != NULL) return pjrt_failed(env, err, "the copy failed");
    return failed(env, "out of memory");
  }
  xla_Buffer_new(env, &term)->buffer = moved;
  return xla_result_Buffer_ok(env, term);
}

an_term xla_readback(an_env *env, struct xla_Buffer_state *b) {
  const PJRT_Api *a = loaded();
  int64_t count = 1, i;
  size_t k;
  int dtype;
  void *bytes;
  PJRT_Error *err;
  xla_list_Float_builder out;

  if (b->buffer == NULL) return failed(env, "readback of a closed buffer");
  PJRT_Buffer_ElementType_Args et = {.struct_size = PJRT_Buffer_ElementType_Args_STRUCT_SIZE, .buffer = b->buffer->b};
  err = a->PJRT_Buffer_ElementType(&et);
  if (err != NULL) return pjrt_failed(env, err, "readback");
  for (dtype = 0; dtype < DT_COUNT && TYPES[dtype] != et.type; dtype++) {
  }
  if (dtype == DT_COUNT) return failed(env, "readback of a buffer of an element type the backend does not hold");
  PJRT_Buffer_Dimensions_Args dm = {.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE, .buffer = b->buffer->b};
  err = a->PJRT_Buffer_Dimensions(&dm);
  if (err != NULL) return pjrt_failed(env, err, "readback");
  for (k = 0; k < dm.num_dims; k++) count *= dm.dims[k];
  bytes = host(count, dtype);
  if (bytes == NULL) return failed(env, "out of memory");
  PJRT_Buffer_ToHostBuffer_Args th = {.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE,
                                      .src = b->buffer->b,
                                      .dst = bytes,
                                      .dst_size = (size_t)count * SIZES[dtype]};
  int64_t started = now_ns();
  err = a->PJRT_Buffer_ToHostBuffer(&th);
  if (err == NULL) err = await_event(th.event);
  stat_add(ST_READBACKS, 1);
  stat_add(ST_READBACK_NS, now_ns() - started);
  if (err != NULL) {
    free(bytes);
    return pjrt_failed(env, err, "readback");
  }
  xla_list_Float_begin(env, &out, (size_t)count);
  for (i = 0; i < count; i++) xla_list_Float_push(env, &out, load(bytes, dtype, i));
  free(bytes);
  return xla_result_list_Float_ok(env, xla_list_Float_end(env, &out));
}

/* The element type and the number of elements of `b`; false with the error term in `failure`. */
static bool buffer_shape(an_env *env, const struct buffer *b, int *dtype, int64_t *count, an_term *failure) {
  const PJRT_Api *a = loaded();
  PJRT_Error *err;
  size_t k;

  *count = 1;
  PJRT_Buffer_ElementType_Args et = {.struct_size = PJRT_Buffer_ElementType_Args_STRUCT_SIZE, .buffer = b->b};
  err = a->PJRT_Buffer_ElementType(&et);
  if (err != NULL) return *failure = pjrt_failed(env, err, "readback"), false;
  for (*dtype = 0; *dtype < DT_COUNT && TYPES[*dtype] != et.type; (*dtype)++) {
  }
  if (*dtype == DT_COUNT) {
    return *failure = failed(env, "readback of a buffer of an element type the backend does not hold"), false;
  }
  PJRT_Buffer_Dimensions_Args dm = {.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE, .buffer = b->b};
  err = a->PJRT_Buffer_Dimensions(&dm);
  if (err != NULL) return *failure = pjrt_failed(env, err, "readback"), false;
  for (k = 0; k < dm.num_dims; k++) *count *= dm.dims[k];
  return true;
}

an_term xla_read_start(an_env *env, struct xla_Buffer_state *b) {
  const PJRT_Api *a = loaded();
  struct xla_Read_state *r;
  an_term term, failure;
  PJRT_Error *err;
  int dtype;
  int64_t count;
  void *bytes;

  if (b->buffer == NULL) return failed(env, "readback of a closed buffer");
  if (!buffer_shape(env, b->buffer, &dtype, &count, &failure)) return failure;
  bytes = host(count, dtype);
  if (bytes == NULL) return failed(env, "out of memory");
  PJRT_Buffer_ToHostBuffer_Args th = {.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE,
                                      .src = b->buffer->b,
                                      .dst = bytes,
                                      .dst_size = (size_t)count * SIZES[dtype]};
  int64_t started = now_ns();
  err = a->PJRT_Buffer_ToHostBuffer(&th);
  stat_add(ST_READBACKS, 1);
  stat_add(ST_READBACK_NS, now_ns() - started);
  if (err != NULL) {
    free(bytes);
    return pjrt_failed(env, err, "readback");
  }
  r = xla_Read_new(env, &term);
  r->bytes = bytes;
  r->count = count;
  r->dtype = dtype;
  r->event = th.event;
  __atomic_add_fetch(&b->buffer->refs, 1, __ATOMIC_RELAXED);
  r->source = b->buffer;
  return xla_result_Read_ok(env, term);
}

an_term xla_read_wait(an_env *env, struct xla_Read_state *r) {
  xla_list_Float_builder out;
  PJRT_Error *err;
  int64_t i, started = now_ns();

  if (r->bytes == NULL) return failed(env, "a readback that was waited for already");
  err = await_event(r->event);
  r->event = NULL;
  stat_add(ST_READBACK_NS, now_ns() - started);
  if (err != NULL) {
    free(r->bytes);
    buffer_release(r->source);
    memset(r, 0, sizeof *r);
    return pjrt_failed(env, err, "readback");
  }
  xla_list_Float_begin(env, &out, (size_t)r->count);
  for (i = 0; i < r->count; i++) xla_list_Float_push(env, &out, load(r->bytes, r->dtype, i));
  free(r->bytes);
  buffer_release(r->source);
  memset(r, 0, sizeof *r);
  return xla_result_list_Float_ok(env, xla_list_Float_end(env, &out));
}

/* The device of a program compiled for no device in particular (`struct key`, `struct program`). */
#define ANY_DEVICE (-1)

/* The serialized xla.CompileOptionsProto of a program on the device of global id `id`, into `out` (32 bytes are
   enough); its length. The plugin aborts on an empty one:
   executable_build_options (3) { num_replicas (4): 1, num_partitions (5): 1,
     device_assignment (9) { replica_count (1): 1, computation_count (2): 1,
       computation_devices (3) { replica_device_ids (1): [id] } } }
   With `id` ANY_DEVICE, a portable program, which runs on the device that `execute_device` names:
   executable_build_options (3) { num_replicas (4): 1, num_partitions (5): 1 }, compile_portable_executable (4): true */
static size_t compile_options(int64_t id, uint8_t *out) {
  uint8_t varint[10];
  size_t n = 0, k = 0, i;
  uint64_t v = (uint64_t)id;

  if (id == ANY_DEVICE) {
    static const uint8_t any[] = {0x1a, 0x04, 0x20, 0x01, 0x28, 0x01, 0x20, 0x01};
    memcpy(out, any, sizeof any);
    return sizeof any;
  }
  do {
    varint[n++] = (uint8_t)((v & 0x7F) | (v > 0x7F ? 0x80 : 0));
    v >>= 7;
  } while (v != 0);
  out[k++] = 0x1a;
  out[k++] = (uint8_t)(14 + n); /* executable_build_options */
  out[k++] = 0x20;
  out[k++] = 0x01;
  out[k++] = 0x28;
  out[k++] = 0x01;
  out[k++] = 0x4a;
  out[k++] = (uint8_t)(8 + n); /* device_assignment */
  out[k++] = 0x08;
  out[k++] = 0x01;
  out[k++] = 0x10;
  out[k++] = 0x01;
  out[k++] = 0x1a;
  out[k++] = (uint8_t)(2 + n); /* computation_devices */
  out[k++] = 0x0a;
  out[k++] = (uint8_t)n; /* replica_device_ids, packed */
  for (i = 0; i < n; i++) out[k++] = varint[i];
  return k;
}

/* `v` as a protobuf varint into `out`; its length (at most 10). */
static size_t varint(uint64_t v, uint8_t *out) {
  size_t n = 0;

  do {
    out[n++] = (uint8_t)((v & 0x7F) | (v > 0x7F ? 0x80 : 0));
    v >>= 7;
  } while (v != 0);
  return n;
}

/* The serialized xla.CompileOptionsProto of a program split over the `n` devices of indices `parts`, into `out`
   (16 * n + 80 bytes are enough); its length:
   executable_build_options (3) { num_replicas (4): 1, num_partitions (5): n, use_spmd_partitioning (6): true,
     device_assignment (9) { replica_count (1): 1, computation_count (2): n,
       computation_devices (3) { replica_device_ids (1): [ids[i]] } for each i } }
   and use_shardy_partitioner (19): true, since the annotations are Shardy's (`sdy.sharding`). Without the device
   assignment the compile fails (`PartitionId`, the Neuron spike of ml#80). */
static size_t spmd_options(const int64_t *parts, size_t n, uint8_t *out) {
  uint8_t *assign = out + 48, id[10], *build;
  size_t a = 0, b = 0, k = 0, i, m;

  assign[a++] = 0x08;
  assign[a++] = 0x01;
  assign[a++] = 0x10;
  a += varint(n, assign + a);
  for (i = 0; i < n; i++) {
    m = varint((uint64_t)device_ids[parts[i]], id);
    assign[a++] = 0x1a;
    assign[a++] = (uint8_t)(2 + m);
    assign[a++] = 0x0a;
    assign[a++] = (uint8_t)m;
    memcpy(assign + a, id, m);
    a += m;
  }
  /* the header of the build options goes in the 48 bytes before `assign`, then both move to the start */
  uint8_t head[32];
  head[b++] = 0x20;
  head[b++] = 0x01;
  head[b++] = 0x28;
  b += varint(n, head + b);
  head[b++] = 0x30;
  head[b++] = 0x01;
  head[b++] = 0x4a;
  b += varint(a, head + b);
  /* use_shardy_partitioner (19), after the device assignment */
  assign[a++] = 0x98;
  assign[a++] = 0x01;
  assign[a++] = 0x01;
  build = out;
  build[k++] = 0x1a;
  k += varint(b + a, build + k);
  memmove(build + k + b, assign, a);
  memcpy(build + k, head, b);
  return k + b + a;
}

/* Sets NEURON_CC_FLAGS to `flags`, or to what it was at open when they are the opened ones. */
static bool set_cc_flags(const char *flags) {
  if (strcmp(flags, opened_cc_flags) != 0) return setenv("NEURON_CC_FLAGS", flags, 1) == 0;
  if (opened_cc_flags_set) return setenv("NEURON_CC_FLAGS", opened_cc_flags, 1) == 0;
  return unsetenv("NEURON_CC_FLAGS") == 0;
}

/* Waits to compile with `flags`, which the gate then owns, and enters the gate: false when the variable cannot be
   set, and the compile does not run. */
static bool gate_enter(char *flags) {
  uint64_t came;
  bool counted = false;
  bool ok = true;

  pthread_mutex_lock(&gate_lock);
  came = gate_era;
  for (;;) {
    bool same = gate_flags != NULL && strcmp(gate_flags, flags) == 0;
    if (gate_inside == 0 && (counted || gate_switchers == 0)) break;
    if (gate_inside > 0 && same && gate_inside < gate_bound && (gate_switchers == 0 || came < gate_era)) break;
    if (!same && !counted) gate_switchers++;
    if (same && counted) gate_switchers--;
    counted = !same;
    pthread_cond_wait(&gate_changed, &gate_lock);
  }
  if (counted) gate_switchers--;
  if (gate_inside == 0) {
    ok = set_cc_flags(flags);
    if (ok && (gate_flags == NULL || strcmp(gate_flags, flags) != 0)) {
      free(gate_flags);
      gate_flags = flags;
      flags = NULL;
      gate_era++;
    }
  }
  if (ok) {
    gate_inside++;
    if (gate_inside > gate_peak) gate_peak = gate_inside;
  } else {
    (void)set_cc_flags(opened_cc_flags);
  }
  pthread_cond_broadcast(&gate_changed);
  pthread_mutex_unlock(&gate_lock);
  free(flags);
  return ok;
}

/* Leaves the gate; the last compile out puts the opened flags back. */
static void gate_leave(void) {
  pthread_mutex_lock(&gate_lock);
  if (--gate_inside == 0) (void)set_cc_flags(opened_cc_flags);
  pthread_cond_broadcast(&gate_changed);
  pthread_mutex_unlock(&gate_lock);
}

/* A new program of `k` compiled by the plugin, or NULL with the error term in `failure`. */
static struct program *compile_text(an_env *env, const struct key *k, an_term *failure) {
  uint8_t one[32], *options = one;
  ng_str text = k->text;
  size_t outputs = k->outputs, options_size;
  int64_t device = k->device;
  const PJRT_Api *a = loaded();
  struct program *p;
  size_t got;
  PJRT_Error *err;

  if (k->nparts > 0) {
    options = (uint8_t *)malloc(16 * k->nparts + 80);
    if (options == NULL) return *failure = failed(env, "out of memory"), NULL;
    options_size = spmd_options(k->parts, k->nparts, options);
  } else {
    options_size = compile_options(device == ANY_DEVICE ? ANY_DEVICE : device_ids[device], options);
  }

  PJRT_Program program = {.struct_size = PJRT_Program_STRUCT_SIZE,
                          .code = (char *)text.data,
                          .code_size = text.len,
                          .format = "mlir",
                          .format_size = 4};
  PJRT_Client_Compile_Args cc = {.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
                                 .client = client,
                                 .program = &program,
                                 .compile_options = (const char *)options,
                                 .compile_options_size = options_size};
  if (sets_cc_flags) {
    char *flags = (char *)malloc(k->flags.len + 1);
    const char *problem = NULL;

    if (flags == NULL) {
      problem = "out of memory";
    } else {
      memcpy(flags, k->flags.data, k->flags.len);
      flags[k->flags.len] = '\0';
      if (!gate_enter(flags)) problem = "cannot set NEURON_CC_FLAGS for the compile";
    }
    if (problem != NULL) {
      if (options != one) free(options);
      return *failure = failed(env, problem), NULL;
    }
    if (compile_delay_ms > 0) {
      struct timespec d = {.tv_sec = compile_delay_ms / 1000, .tv_nsec = (compile_delay_ms % 1000) * 1000000};
      (void)nanosleep(&d, NULL);
    }
    err = a->PJRT_Client_Compile(&cc);
    gate_leave();
  } else {
    err = a->PJRT_Client_Compile(&cc);
  }
  if (options != one) free(options);
  if (err != NULL) return *failure = pjrt_failed(env, err, "XLA did not compile the program"), NULL;
  p = (struct program *)calloc(1, sizeof *p);
  if (p != NULL) {
    p->text = (char *)malloc(text.len ? text.len : 1);
    p->flags = (char *)malloc(k->flags.len ? k->flags.len : 1);
  }
  if (p == NULL || p->text == NULL || p->flags == NULL) {
    if (p != NULL) {
      free(p->text);
      free(p->flags);
    }
    free(p);
    PJRT_LoadedExecutable_Destroy_Args d = {.struct_size = PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE,
                                            .executable = cc.executable};
    err = a->PJRT_LoadedExecutable_Destroy(&d);
    if (err != NULL) {
      char ignored[8];
      message_of(a, err, ignored, sizeof ignored);
    }
    return *failure = failed(env, "out of memory"), NULL;
  }
  p->refs = 1;
  p->exe = cc.executable;
  p->outputs = outputs;
  p->device = device;
  if (k->nparts > 0) {
    p->parts = (int64_t *)malloc(k->nparts * sizeof *p->parts);
    if (p->parts == NULL) {
      program_release(p);
      return *failure = failed(env, "out of memory"), NULL;
    }
    memcpy(p->parts, k->parts, k->nparts * sizeof *p->parts);
    p->nparts = k->nparts;
  }
  memcpy(p->text, text.data, text.len);
  p->len = text.len;
  memcpy(p->flags, k->flags.data, k->flags.len);
  p->flags_len = k->flags.len;
  __atomic_add_fetch(&compiled_count, 1, __ATOMIC_RELAXED);
  PJRT_LoadedExecutable_GetExecutable_Args ge = {.struct_size = PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE,
                                                 .loaded_executable = cc.executable};
  err = a->PJRT_LoadedExecutable_GetExecutable(&ge);
  if (err == NULL) {
    PJRT_Executable_NumOutputs_Args no = {.struct_size = PJRT_Executable_NumOutputs_Args_STRUCT_SIZE,
                                          .executable = ge.executable};
    err = a->PJRT_Executable_NumOutputs(&no);
    got = no.num_outputs;
    PJRT_Executable_Destroy_Args ed = {.struct_size = PJRT_Executable_Destroy_Args_STRUCT_SIZE,
                                       .executable = ge.executable};
    PJRT_Error *dropped = a->PJRT_Executable_Destroy(&ed);
    if (dropped != NULL) {
      char ignored[8];
      message_of(a, dropped, ignored, sizeof ignored);
    }
  }
  if (err != NULL) {
    program_release(p);
    return *failure = pjrt_failed(env, err, "XLA compiled a program it cannot describe"), NULL;
  }
  if (got != outputs) {
    program_release(p);
    return *failure = failed(env, "XLA compiled a program with another number of outputs"), NULL;
  }
  return p;
}

an_term xla_compile(an_env *env, ng_str text, int64_t outputs, xla_list_Int donated, xla_list_Int devices,
                    ng_str flags) {
  struct program *p;
  struct xla_Program_state *state;
  struct key k;
  int64_t *inputs, *parts, x, device = 0;
  size_t n = 0, nparts = 0, i;
  int code;
  an_term term, failure;

  if (loaded() == NULL) return failed(env, "the XLA plugin is not loaded");
  if (devices.len == 0) return failed(env, "a program runs on one device or more");
  if (flags.len > 0 && memchr(flags.data, '\0', flags.len) != NULL) return failed(env, "the compiler flags hold a NUL");
  parts = (int64_t *)malloc(devices.len * sizeof *parts);
  if (parts == NULL) return failed(env, "out of memory");
  while ((code = xla_list_Int_next(env, &devices, &x)) == 1) {
    if (!device_ok(env, x, &failure)) {
      free(parts);
      return failure;
    }
    for (i = 0; i < nparts; i++) {
      if (parts[i] == x) {
        free(parts);
        return failed(env, "a device is twice in the devices of a program");
      }
    }
    parts[nparts++] = x;
  }
  if (code < 0 || nparts == 0) {
    free(parts);
    return code < 0 ? an_void(env) : failed(env, "a program runs on one device or more");
  }
  device = parts[0];
  inputs = (int64_t *)malloc((donated.len ? donated.len : 1) * sizeof *inputs);
  if (inputs == NULL) {
    free(parts);
    return failed(env, "out of memory");
  }
  while ((code = xla_list_Int_next(env, &donated, &x)) == 1) inputs[n++] = x;
  if (code < 0) {
    free(inputs);
    free(parts);
    return an_void(env);
  }
  /* A CPU plugin compiles the same program whatever the flags: they are not part of its key. */
  if (!sets_cc_flags) flags = (ng_str){.data = "", .len = 0};
  k = (struct key){.text = text,
                   .flags = flags,
                   .outputs = (size_t)outputs,
                   .device = nparts > 1 || __atomic_load_n(&portable, __ATOMIC_RELAXED) < 0 ? device : ANY_DEVICE,
                   .parts = nparts > 1 ? parts : NULL,
                   .nparts = nparts > 1 ? nparts : 0};
  p = cache_find(&k);
  if (p == NULL) {
    p = compile_text(env, &k, &failure);
    /* A plugin that refuses a portable program compiles one per device from then on, if that compiles. When both
       fail, the error is the per-device one: the program's own where the plugin refuses portable programs, and the
       same as the portable one where it does not. */
    if (p == NULL && k.device == ANY_DEVICE && __atomic_load_n(&portable, __ATOMIC_RELAXED) == 0) {
      k.device = device;
      p = compile_text(env, &k, &failure);
      if (p != NULL) __atomic_store_n(&portable, -1, __ATOMIC_RELAXED);
    } else if (p != NULL && k.device == ANY_DEVICE) {
      __atomic_store_n(&portable, 1, __ATOMIC_RELAXED);
    }
    if (p == NULL) {
      free(inputs);
      free(parts);
      return failure;
    }
    p->donated = inputs;
    p->ndonated = n;
    inputs = NULL;
    p = cache_add(p);
  }
  free(inputs);
  free(parts);
  state = xla_Program_new(env, &term);
  state->program = p;
  state->device = device;
  return xla_result_Program_ok(env, term);
}

an_term xla_compiles(an_env *env) { return an_int(env, __atomic_load_n(&compiled_count, __ATOMIC_RELAXED)); }

an_term xla_call(an_env *env, struct xla_Program_state *p) {
  struct xla_Call_state *state;
  an_term term;

  state = xla_Call_new(env, &term);
  if (p->program != NULL) {
    __atomic_add_fetch(&p->program->refs, 1, __ATOMIC_RELAXED);
    state->program = p->program;
    state->device = p->device;
  }
  return term;
}

an_term xla_arg(an_env *env, struct xla_Call_state *c, struct xla_Buffer_state *b) {
  struct buffer **grown;
  size_t cap;

  if (b->buffer == NULL) return failed(env, "an argument of a run is a closed buffer");
  if (c->ran) return failed(env, "an argument of a call that ran already");
  if (c->count == c->cap) {
    cap = c->cap ? c->cap * 2 : 8;
    grown = (struct buffer **)realloc(c->args, cap * sizeof *grown);
    if (grown == NULL) return failed(env, "out of memory");
    c->args = grown;
    c->cap = cap;
  }
  __atomic_add_fetch(&b->buffer->refs, 1, __ATOMIC_RELAXED);
  c->args[c->count++] = b->buffer;
  return xla_result_Void_ok(env, an_void(env));
}

/* The run of `c`. With `wait` it ends when the program has: `xla_execute`. Without, it ends when the plugin has taken
   it: the outputs are there, as buffers that become ready, and `c` keeps its arguments, its program and the completion
   events until `xla_execute_wait`. A later run may take those outputs as arguments (the plugin orders them), and a
   program that donates an input has consumed it from here on. */
static an_term execute_call(an_env *env, struct xla_Call_state *c, bool wait) {
  const PJRT_Api *a = loaded();
  PJRT_Buffer **args, **outs, *const **arg_lists;
  PJRT_Buffer ***out_lists;
  PJRT_Event **done;
  PJRT_Error *err, *waited;
  xla_list_Buffer_builder list;
  int64_t *kept, *on;
  size_t i, j, d, n, per, parts, nkept = 0;
  bool short_of_memory = false, donated, c_portable, keeping;
  int64_t one, *sizes, *measured = NULL;
  bool asking;
  an_term term;

  if (c->ran) return failed(env, "a call runs once");
  if (c->program == NULL) return failed(env, "the program of the call is closed");
  /* a program split over several devices takes the arguments of each in turn, device-major, and answers so */
  parts = c->program->nparts > 0 ? c->program->nparts : 1;
  one = c->device;
  on = c->program->nparts > 0 ? c->program->parts : &one;
  if (c->count % parts != 0) return failed(env, "a split run takes the same number of arguments on each device");
  per = c->count / parts;
  for (i = 0; i < c->count; i++) {
    if (c->args[i]->device != on[i / (per ? per : 1)]) {
      return failed(env, "an argument of the run is on another device than its program");
    }
  }
  n = c->program->outputs;
  args = (PJRT_Buffer **)malloc((c->count ? c->count : 1) * sizeof *args);
  outs = (PJRT_Buffer **)calloc(n * parts ? n * parts : 1, sizeof *outs);
  kept = (int64_t *)malloc((per ? per : 1) * sizeof *kept);
  arg_lists = (PJRT_Buffer *const **)malloc(parts * sizeof *arg_lists);
  out_lists = (PJRT_Buffer ***)malloc(parts * sizeof *out_lists);
  done = (PJRT_Event **)calloc(parts, sizeof *done);
  if (args == NULL || outs == NULL || kept == NULL || arg_lists == NULL || out_lists == NULL || done == NULL) {
    free(args);
    free(outs);
    free(kept);
    free(arg_lists);
    free(out_lists);
    free(done);
    return failed(env, "out of memory");
  }
  /* PJRT gives up only the inputs aliased to an output (`tf.aliasing_output`); every other input is listed as kept,
     and so is an aliased one whose buffer is also passed at another position, which PJRT then copies. The list
     holds for every device, so a position is kept when it is on any of them. */
  for (i = 0; i < c->count; i++) args[i] = c->args[i]->b;
  for (i = 0; i < per; i++) {
    donated = false;
    for (j = 0; j < c->program->ndonated; j++) donated = donated || c->program->donated[j] == (int64_t)i;
    for (d = 0; donated && d < parts; d++) {
      /* count is parts * per, checked above; the bound is spelled out for clang's analyzer */
      for (j = 0; donated && j < per && d * per + per <= c->count; j++) {
        donated = j == i || args[d * per + j] != args[d * per + i];
      }
    }
    if (!donated) kept[nkept++] = (int64_t)i;
  }
  for (d = 0; d < parts; d++) {
    arg_lists[d] = args + d * per;
    out_lists[d] = outs + d * n;
  }
  PJRT_ExecuteOptions options = {.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE,
                                 .non_donatable_input_indices = kept,
                                 .num_non_donatable_input_indices = nkept};
  PJRT_LoadedExecutable_Execute_Args ex = {.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
                                           .executable = c->program->exe,
                                           .options = &options,
                                           .argument_lists = arg_lists,
                                           .num_devices = parts,
                                           .num_args = per,
                                           .output_lists = out_lists,
                                           .device_complete_events = done,
                                           .execute_device =
                                               c->program->device == ANY_DEVICE ? devices[c->device] : NULL};
  int64_t started = now_ns();
  err = a->PJRT_LoadedExecutable_Execute(&ex);
  /* a run that failed to start has no events to keep, and one that was not asked to wait keeps them for the wait */
  keeping = !wait && err == NULL;
  for (d = 0; d < parts && !keeping; d++) {
    waited = await_event(done[d]);
    if (waited != NULL && err == NULL) {
      err = waited;
    } else if (waited != NULL) {
      char ignored[8];
      message_of(a, waited, ignored, sizeof ignored);
    }
  }
  stat_add(ST_EXECUTES, 1);
  stat_add(ST_EXECUTE_NS, now_ns() - started);
  free(args);
  free(kept);
  free(arg_lists);
  free(out_lists);
  if (!keeping) free(done);
  c_portable = c->program->device == ANY_DEVICE;
  xla_list_Buffer_begin(env, &list, n * parts);
  sizes = __atomic_load_n(&c->program->out_bytes, __ATOMIC_ACQUIRE);
  asking = sizes == NULL && !__atomic_load_n(&c->program->out_unknown, __ATOMIC_RELAXED);
  if (asking) measured = (int64_t *)malloc((n * parts ? n * parts : 1) * sizeof *measured);
  for (i = 0; measured != NULL && i < n * parts; i++) measured[i] = -1;
  for (i = 0; i < n * parts; i++) {
    struct buffer *b;

    if (outs[i] == NULL) continue;
    b = buffer_new(outs[i], on[i / (n ? n : 1)], sizes != NULL ? sizes[i] : asking ? BYTES_ASK : BYTES_UNKNOWN);
    if (b == NULL) {
      buffer_drop(a, outs[i]);
      short_of_memory = true;
      continue;
    }
    if (measured != NULL) measured[i] = b->bytes;
    xla_Buffer_new(env, &term)->buffer = b;
    xla_list_Buffer_push(env, &list, term);
  }
  /* The first run that tells every size keeps them with its program, and one that cannot marks the program: the next
     runs ask the plugin nothing either way (a failed run says nothing of the plugin). */
  for (i = 0; measured != NULL && i < n * parts; i++) {
    if (outs[i] == NULL || measured[i] < 0) {
      free(measured);
      measured = NULL;
    }
  }
  if (asking && measured == NULL && err == NULL) __atomic_store_n(&c->program->out_unknown, 1, __ATOMIC_RELAXED);
  if (measured != NULL) {
    int64_t *none = NULL;

    if (!__atomic_compare_exchange_n(&c->program->out_bytes, &none, measured, false, __ATOMIC_RELEASE,
                                     __ATOMIC_RELAXED)) {
      free(measured);
    }
  }
  free(outs);
  if (keeping) {
    c->done = done;
    c->ndone = parts;
  } else {
    call_clear(c);
  }
  c->ran = true;
  if (err != NULL) {
    /* A plugin that compiles a portable program but cannot run it where `execute_device` says: later compiles are
       per device (programs held already stay portable; AGENTICA_ML_XLA_PORTABLE=0, or Neuron's plugin, sets it from the
       start). */
    if (c_portable) {
      __atomic_store_n(&portable, -1, __ATOMIC_RELAXED);
      return pjrt_failed(env, err,
                         "the run of a portable program failed (set AGENTICA_ML_XLA_PORTABLE=0, or unset =1)");
    }
    return pjrt_failed(env, err, "the run failed");
  }
  if (short_of_memory) return failed(env, "out of memory");
  return xla_result_list_Buffer_ok(env, xla_list_Buffer_end(env, &list));
}

an_term xla_execute(an_env *env, struct xla_Call_state *c) { return execute_call(env, c, true); }

an_term xla_execute_start(an_env *env, struct xla_Call_state *c) { return execute_call(env, c, false); }

an_term xla_execute_wait(an_env *env, struct xla_Call_state *c) {
  PJRT_Error *err = NULL, *waited;
  size_t i;
  int64_t started = now_ns();

  if (!c->ran) return failed(env, "the run of a call that did not start");
  for (i = 0; i < c->ndone; i++) {
    waited = await_event(c->done[i]);
    c->done[i] = NULL;
    if (waited != NULL && err == NULL) {
      err = waited;
    } else if (waited != NULL) {
      char ignored[8];
      message_of(loaded(), waited, ignored, sizeof ignored);
    }
  }
  stat_add(ST_EXECUTE_NS, now_ns() - started);
  call_clear(c);
  c->ran = true;
  if (err != NULL) return pjrt_failed(env, err, "the run failed");
  return xla_result_Void_ok(env, an_void(env));
}

/* The free bytes of `device` (its limit less what is in use, `PJRT_Device_MemoryStats`), -1 when the plugin does not
   tell its limit (the CPU plugin, or `UNIMPLEMENTED`) or the device is not there; another failure is an error. */
an_term xla_free_bytes(an_env *env, int64_t device) {
  const PJRT_Api *a = loaded();
  PJRT_Error *err;

  if (a == NULL || device < 0 || (uint64_t)device >= ndevices) return xla_result_Int_ok(env, -1);
  if (a->struct_size < offsetof(PJRT_Api, PJRT_Device_MemoryStats) + sizeof a->PJRT_Device_MemoryStats ||
      a->PJRT_Device_MemoryStats == NULL)
    return xla_result_Int_ok(env, -1);
  PJRT_Device_MemoryStats_Args m = {.struct_size = PJRT_Device_MemoryStats_Args_STRUCT_SIZE, .device = devices[device]};
  err = a->PJRT_Device_MemoryStats(&m);
  if (err != NULL) {
    PJRT_Error_GetCode_Args c = {.struct_size = PJRT_Error_GetCode_Args_STRUCT_SIZE, .error = err};
    PJRT_Error *coded = a->PJRT_Error_GetCode(&c);
    char ignored[8];
    if (coded != NULL) {
      message_of(a, coded, ignored, sizeof ignored);
    } else if (c.code == PJRT_Error_Code_UNIMPLEMENTED) {
      message_of(a, err, ignored, sizeof ignored);
      return xla_result_Int_ok(env, -1);
    }
    return pjrt_failed(env, err, "the memory of the device");
  }
  if (!m.bytes_limit_is_set || m.bytes_limit <= 0) return xla_result_Int_ok(env, -1);
  return xla_result_Int_ok(env, m.bytes_limit > m.bytes_in_use ? m.bytes_limit - m.bytes_in_use : 0);
}

an_term xla_stats(an_env *env) {
  xla_list_Int_builder out;
  int i;

  xla_list_Int_begin(env, &out, ST_COUNT);
  for (i = 0; i < ST_COUNT; i++) xla_list_Int_push(env, &out, __atomic_load_n(&stats[i], __ATOMIC_RELAXED));
  return xla_list_Int_end(env, &out);
}

an_term xla_buffers(an_env *env) { return an_int(env, __atomic_load_n(&live_buffers, __ATOMIC_RELAXED)); }

/* [live, peak, unknown]: the bytes of the buffers alive; the most they were since the last read (which sets the peak to
   the live bytes); 1 when a buffer of a size the plugin did not tell lived since then, which no figure counts. */
an_term xla_buffer_bytes(an_env *env) {
  xla_list_Int_builder out;
  int64_t live, peak, unknown;

  live = __atomic_load_n(&live_bytes, __ATOMIC_RELAXED);
  peak = __atomic_exchange_n(&peak_bytes, live, __ATOMIC_RELAXED);
  if (peak < live) peak = live;
  unknown = __atomic_exchange_n(&unknown_seen, __atomic_load_n(&unknown_buffers, __ATOMIC_RELAXED) > 0, __ATOMIC_RELAXED);

  xla_list_Int_begin(env, &out, 3);
  xla_list_Int_push(env, &out, live);
  xla_list_Int_push(env, &out, peak);
  xla_list_Int_push(env, &out, unknown);
  return xla_list_Int_end(env, &out);
}

an_term xla_compile_peak(an_env *env) {
  size_t peak;

  pthread_mutex_lock(&gate_lock);
  peak = gate_peak;
  gate_peak = gate_inside;
  pthread_mutex_unlock(&gate_lock);
  return an_int(env, (int64_t)peak);
}

XLA_NATIVE_MODULE(NULL)
