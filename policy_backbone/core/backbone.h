#ifndef POLICY_BACKBONE_H
#define POLICY_BACKBONE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define PB_ABI_VERSION 1u
typedef struct pb_plan pb_plan;
typedef int (*pb_enqueue_fn)(void *user, void *cuda_stream);
enum pb_status { PB_OK=0, PB_INVALID=1, PB_BUSY=2, PB_STALE=3,
                 PB_STATE=4, PB_CUDA=5, PB_CALLBACK_ERROR=6, PB_INTERNAL=7 };
enum pb_step_kind { PB_COPY=1, PB_GRAPH=2, PB_CALLBACK=3, PB_WAIT_EVENT=4 };
enum pb_copy_kind { PB_HOST_TO_DEVICE=1, PB_DEVICE_TO_HOST=2, PB_DEVICE_TO_DEVICE=3 };
enum pb_step_flags { PB_WAIT_AFTER=1u };
enum pb_state { PB_IDLE=0, PB_ACQUIRED=1, PB_INFLIGHT=2, PB_READY=3, PB_FAILED=4 };

/* All resource handles and pointed-to memory are BORROWED until pb_destroy.
 * Descriptors themselves are copied at creation. No GPU graph cloning occurs.
 * Enqueue callbacks must not block/synchronize and must join auxiliary streams
 * onto the supplied stream before returning. They must not throw exceptions.
 * A callback returns zero on success. PB_WAIT_AFTER exists for matched ablations.
 */
typedef struct pb_step {
    uint32_t kind;
    uint32_t flags;
    void *dst;
    const void *src;
    size_t bytes;
    uint32_t copy_kind;
    uint32_t reserved;
    void *handle;
    pb_enqueue_fn callback;
    void *user;
} pb_step;

typedef struct pb_plan_desc {
    uint32_t abi_version;
    uint32_t step_count;
    const pb_step *steps;
    void *stream; /* Explicit non-default stream, owned by the engine adapter. */
    uint32_t flags; /* Must be zero. */
    uint32_t reserved;
} pb_plan_desc;

typedef struct pb_stats {
    uint64_t acquired;
    uint64_t submitted;
    uint64_t completed;
    uint64_t failed;
    uint64_t graph_launches;
    uint64_t callback_launches;
    uint64_t memcpy_calls;
    uint64_t memcpy_bytes;
    uint64_t stage_waits;
    uint64_t completion_waits;
    uint64_t recovery_drains;
    uint64_t generation;
    uint32_t state;
    uint32_t reserved;
} pb_stats;

typedef struct pb_timing {
    uint64_t acquire_ns;
    uint64_t submit_ns;
    uint64_t wait_ns;
    uint64_t release_ns;
} pb_timing;

/* Validation does not initialize CUDA and is suitable for adapter preflight. */
int pb_validate(const pb_plan_desc *desc);
int pb_create(const pb_plan_desc *desc, pb_plan **out);
/* Acquire before writing inputs. A generation is valid until release/cancel. */
int pb_acquire(pb_plan *plan, uint64_t *generation);
int pb_cancel(pb_plan *plan, uint64_t generation); /* Acquired, not submitted. */
int pb_submit(pb_plan *plan, uint64_t generation);
int pb_query(pb_plan *plan, uint64_t generation, int *ready);
int pb_wait(pb_plan *plan, uint64_t generation);
/* Release only after completion AND after the consumer is done with outputs. */
int pb_release(pb_plan *plan, uint64_t generation);
/* Single-entry synchronous convenience; caller serializes input/output access. */
int pb_run(pb_plan *plan);
int pb_get_timing(pb_plan *plan, pb_timing *timing);
int pb_get_stats(pb_plan *plan, pb_stats *stats);
/* Drains owned stream before deleting resources. Failure retains the plan. */
int pb_destroy(pb_plan *plan);
/* Last error is thread-local. Copy it before another API call on this thread. */
const char *pb_last_error(void);
uint32_t pb_abi_version(void);
#ifdef __cplusplus
}
#endif
#endif
