#include "backbone.h"
#ifdef PB_FAKE_CUDA
#include "tests/fake_cuda.h"
#else
#include <cuda.h>
#include <cuda_runtime_api.h>
#endif
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <vector>

static thread_local char error_text[768] = {};
static int error(int code, const char *format, ...) {
    va_list ap; va_start(ap, format);
    std::vsnprintf(error_text, sizeof(error_text), format, ap); va_end(ap);
    return code;
}
static int cuda_error(cudaError_t e, const char *operation) {
    return error(PB_CUDA, "%s: %s (%d)", operation, cudaGetErrorString(e), int(e));
}
static uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct pb_plan {
    std::vector<pb_step> steps;
    cudaStream_t stream = nullptr;
    cudaEvent_t done = nullptr;
    CUcontext context = nullptr;
    int device = -1;
    pb_stats stats = {};
    pb_timing timing = {};
    std::mutex mutex;
};
static int context_matches(pb_plan *p) {
    CUcontext current = nullptr;
    CUresult r = cuCtxGetCurrent(&current);
    if (r != CUDA_SUCCESS || current != p->context)
        return error(PB_STATE, "plan must run in its owning CUDA context (cuCtxGetCurrent=%d)", int(r));
    return PB_OK;
}
static int pointer_kind(const void *ptr, bool host, int device) {
    cudaPointerAttributes a = {};
    cudaError_t r = cudaPointerGetAttributes(&a, ptr);
    if (r != cudaSuccess) return cuda_error(r, "cudaPointerGetAttributes");
    if (host && a.type != cudaMemoryTypeHost)
        return error(PB_INVALID, "explicit host transfers require CUDA-pinned host memory");
    if (!host && a.type != cudaMemoryTypeDevice && a.type != cudaMemoryTypeManaged)
        return error(PB_INVALID, "device transfer endpoint must be device or managed memory");
    if (!host && a.type == cudaMemoryTypeDevice && a.device != device)
        return error(PB_INVALID, "device buffer belongs to another CUDA device");
    return PB_OK;
}
static int check_ticket(pb_plan *p, uint64_t generation) {
    if (!generation || generation != p->stats.generation)
        return error(PB_STALE, "completion ticket belongs to an obsolete generation");
    return PB_OK;
}
static void completed(pb_plan *p) {
    p->stats.state = PB_READY;
    ++p->stats.completed;
}
static int failed_submit(pb_plan *p, int original) {
    char original_text[sizeof(error_text)];
    std::memcpy(original_text, error_text, sizeof(error_text));
    ++p->stats.failed; ++p->stats.recovery_drains;
    p->stats.state = PB_FAILED;
    cudaError_t drain = cudaStreamSynchronize(p->stream);
    if (drain != cudaSuccess)
        return error(original, "%s; recovery drain: %s", original_text, cudaGetErrorString(drain));
    std::memcpy(error_text, original_text, sizeof(error_text));
    return original;
}
static int submit_locked(pb_plan *p) {
    if (p->stats.state != PB_ACQUIRED)
        return error(PB_STATE, "submit requires an acquired input lease");
    int check = context_matches(p); if (check) return check;
    p->stats.state = PB_INFLIGHT;
    ++p->stats.submitted;
    for (const auto &s : p->steps) {
        cudaError_t r = cudaSuccess;
        switch (s.kind) {
        case PB_COPY:
            r = cudaMemcpyAsync(s.dst, s.src, s.bytes, cudaMemcpyKind(s.copy_kind), p->stream);
            ++p->stats.memcpy_calls; p->stats.memcpy_bytes += s.bytes;
            break;
        case PB_GRAPH:
            r = cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(s.handle), p->stream);
            ++p->stats.graph_launches;
            break;
        case PB_CALLBACK: {
            ++p->stats.callback_launches;
            int c = 0;
            try { c = s.callback(s.user, reinterpret_cast<void*>(p->stream)); }
            catch (...) { return failed_submit(p, error(PB_CALLBACK_ERROR, "native enqueue callback threw an exception")); }
            if (c) return failed_submit(p, error(PB_CALLBACK_ERROR, "native enqueue callback failed (%d)", c));
            break;
        }
        case PB_WAIT_EVENT:
            r = cudaStreamWaitEvent(p->stream, reinterpret_cast<cudaEvent_t>(s.handle), 0);
            break;
        }
        if (r != cudaSuccess) return failed_submit(p, cuda_error(r, "enqueue step"));
        if (s.flags & PB_WAIT_AFTER) {
            ++p->stats.stage_waits;
            r = cudaStreamSynchronize(p->stream);
            if (r != cudaSuccess) return failed_submit(p, cuda_error(r, "ablation stage wait"));
        }
    }
    cudaError_t r = cudaEventRecord(p->done, p->stream);
    if (r != cudaSuccess) return failed_submit(p, cuda_error(r, "record completion"));
    return PB_OK;
}
static int wait_locked(pb_plan *p) {
    if (p->stats.state == PB_READY) return PB_OK;
    if (p->stats.state != PB_INFLIGHT) return error(PB_STATE, "wait requires a submitted ticket");
    int check = context_matches(p); if (check) return check;
    ++p->stats.completion_waits;
    cudaError_t r = cudaEventSynchronize(p->done);
    if (r != cudaSuccess) {
        p->stats.state = PB_FAILED; ++p->stats.failed;
        return cuda_error(r, "wait completion");
    }
    completed(p); return PB_OK;
}

extern "C" {
const char *pb_last_error(void) { return error_text; }
uint32_t pb_abi_version(void) { return PB_ABI_VERSION; }
int pb_validate(const pb_plan_desc *d) {
    error_text[0] = 0;
    if (!d || d->abi_version != PB_ABI_VERSION || d->flags || d->reserved)
        return error(PB_INVALID, "invalid descriptor or ABI version");
    if (reinterpret_cast<uintptr_t>(d->stream) <= 2)
        return error(PB_INVALID, "an explicit non-default CUDA stream is required");
    if (!d->steps || !d->step_count || d->step_count > 4096)
        return error(PB_INVALID, "plan needs between 1 and 4096 steps");
    for (uint32_t i=0; i<d->step_count; ++i) {
        const auto &s = d->steps[i];
        if (s.reserved || (s.flags & ~PB_WAIT_AFTER))
            return error(PB_INVALID, "step %u has unsupported flags", i);
        switch (s.kind) {
        case PB_COPY:
            if (!s.dst || !s.src || !s.bytes || s.copy_kind < 1 || s.copy_kind > 3)
                return error(PB_INVALID, "step %u has invalid copy endpoints/size/direction", i);
            if (s.bytes > std::numeric_limits<uintptr_t>::max()-reinterpret_cast<uintptr_t>(s.dst) ||
                s.bytes > std::numeric_limits<uintptr_t>::max()-reinterpret_cast<uintptr_t>(s.src))
                return error(PB_INVALID, "step %u address range overflows", i);
            break;
        case PB_GRAPH: case PB_WAIT_EVENT:
            if (!s.handle) return error(PB_INVALID, "step %u needs a resource handle", i);
            break;
        case PB_CALLBACK:
            if (!s.callback) return error(PB_INVALID, "step %u needs a native callback", i);
            break;
        default: return error(PB_INVALID, "step %u has unknown kind", i);
        }
    }
    return PB_OK;
}
int pb_create(const pb_plan_desc *d, pb_plan **out) {
    if (!out) return error(PB_INVALID, "null output handle");
    *out=nullptr;
    int check=pb_validate(d); if (check) return check;
    pb_plan *p=nullptr;
    try {
        p=new pb_plan;
        p->steps.assign(d->steps,d->steps+d->step_count);
    } catch (...) { delete p; return error(PB_INTERNAL, "plan allocation failed"); }
    p->stream=reinterpret_cast<cudaStream_t>(d->stream);
    unsigned flags=0;
    cudaError_t r=cudaStreamGetFlags(p->stream,&flags);
    if (r != cudaSuccess) { delete p; return cuda_error(r,"validate stream"); }
    if (!(flags & cudaStreamNonBlocking)) { delete p; return error(PB_INVALID,"stream must use cudaStreamNonBlocking"); }
    r=cudaGetDevice(&p->device);
    if (r != cudaSuccess) { delete p; return cuda_error(r,"get device"); }
    CUresult cr=cuCtxGetCurrent(&p->context);
    if (cr != CUDA_SUCCESS || !p->context) { delete p; return error(PB_CUDA,"owning CUDA context unavailable (%d)",int(cr)); }
    for (const auto &s:p->steps) if (s.kind==PB_COPY) {
        check=pointer_kind(s.src,s.copy_kind==PB_HOST_TO_DEVICE,p->device);
        if (!check) check=pointer_kind(s.dst,s.copy_kind==PB_DEVICE_TO_HOST,p->device);
        if (check) { delete p; return check; }
    }
    r=cudaEventCreateWithFlags(&p->done,cudaEventDisableTiming);
    if (r != cudaSuccess) { delete p; return cuda_error(r,"create completion event"); }
    *out=p; return PB_OK;
}
int pb_acquire(pb_plan *p,uint64_t *generation) {
    if (!p || !generation) return error(PB_INVALID,"null plan or generation");
    uint64_t t=now_ns();
    std::lock_guard<std::mutex> lock(p->mutex);
    if (p->stats.state!=PB_IDLE) return error(PB_BUSY,"buffers still leased or inference incomplete");
    if (p->stats.generation==UINT64_MAX) return error(PB_STATE,"generation exhausted");
    p->stats.state=PB_ACQUIRED; ++p->stats.acquired;
    *generation=++p->stats.generation;p->timing={};p->timing.acquire_ns=now_ns()-t;return PB_OK;
}
int pb_cancel(pb_plan *p,uint64_t g) {
    if (!p) return error(PB_INVALID,"null plan");
    std::lock_guard<std::mutex> lock(p->mutex);
    int check=check_ticket(p,g);if(check)return check;
    if(p->stats.state!=PB_ACQUIRED)return error(PB_STATE,"only an unsubmitted lease can be cancelled");
    p->stats.state=PB_IDLE;return PB_OK;
}
int pb_submit(pb_plan *p,uint64_t g) {
    if(!p)return error(PB_INVALID,"null plan");
    std::lock_guard<std::mutex> lock(p->mutex);
    int check=check_ticket(p,g);if(check)return check;
    uint64_t t=now_ns();check=submit_locked(p);p->timing.submit_ns=now_ns()-t;return check;
}
int pb_query(pb_plan *p,uint64_t g,int *ready) {
    if(!p || !ready)return error(PB_INVALID,"null plan or readiness output");
    *ready=0;std::lock_guard<std::mutex> lock(p->mutex);
    int check=check_ticket(p,g);if(check)return check;
    if(p->stats.state==PB_READY){*ready=1;return PB_OK;}
    if(p->stats.state!=PB_INFLIGHT)return error(PB_STATE,"query requires submitted ticket");
    check=context_matches(p);if(check)return check;
    cudaError_t r=cudaEventQuery(p->done);
    if(r==cudaErrorNotReady)return PB_OK;
    if(r!=cudaSuccess){p->stats.state=PB_FAILED;++p->stats.failed;return cuda_error(r,"query completion");}
    completed(p);*ready=1;return PB_OK;
}
int pb_wait(pb_plan *p,uint64_t g) {
    if(!p)return error(PB_INVALID,"null plan");
    std::lock_guard<std::mutex> lock(p->mutex);
    int check=check_ticket(p,g);if(check)return check;
    uint64_t t=now_ns();check=wait_locked(p);p->timing.wait_ns=now_ns()-t;return check;
}
int pb_release(pb_plan *p,uint64_t g) {
    if(!p)return error(PB_INVALID,"null plan");
    uint64_t t=now_ns();
    std::lock_guard<std::mutex> lock(p->mutex);
    int check=check_ticket(p,g);if(check)return check;
    if(p->stats.state!=PB_READY)return error(PB_STATE,"release requires completed output");
    p->stats.state=PB_IDLE;p->timing.release_ns=now_ns()-t;return PB_OK;
}
int pb_run(pb_plan *p) {
    if(!p)return error(PB_INVALID,"null plan");
    uint64_t t=now_ns();std::lock_guard<std::mutex> lock(p->mutex);
    if(p->stats.state!=PB_IDLE)return error(PB_BUSY,"buffers still leased or inference incomplete");
    if(p->stats.generation==UINT64_MAX)return error(PB_STATE,"generation exhausted");
    int context_check=context_matches(p);if(context_check)return context_check;
    p->stats.state=PB_ACQUIRED;++p->stats.acquired;++p->stats.generation;
    p->timing={};p->timing.acquire_ns=now_ns()-t;
    t=now_ns();int check=submit_locked(p);p->timing.submit_ns=now_ns()-t;
    if(check)return check;
    t=now_ns();check=wait_locked(p);p->timing.wait_ns=now_ns()-t;
    if(check)return check;
    t=now_ns();p->stats.state=PB_IDLE;p->timing.release_ns=now_ns()-t;return PB_OK;
}
int pb_get_stats(pb_plan *p,pb_stats *stats) {
    if(!p || !stats)return error(PB_INVALID,"null plan or stats");
    std::lock_guard<std::mutex> lock(p->mutex);*stats=p->stats;return PB_OK;
}
int pb_get_timing(pb_plan *p,pb_timing *timing) {
    if(!p || !timing)return error(PB_INVALID,"null plan or timing");
    std::lock_guard<std::mutex> lock(p->mutex);*timing=p->timing;return PB_OK;
}
int pb_destroy(pb_plan *p) {
    if(!p)return PB_OK;
    {std::lock_guard<std::mutex> lock(p->mutex);
     int check=context_matches(p);if(check)return check;
     cudaError_t r=cudaStreamSynchronize(p->stream);
     if(r!=cudaSuccess)return cuda_error(r,"drain before destroy");
     r=cudaEventDestroy(p->done);
     if(r!=cudaSuccess)return cuda_error(r,"destroy completion event");}
    delete p;return PB_OK;
}
}
