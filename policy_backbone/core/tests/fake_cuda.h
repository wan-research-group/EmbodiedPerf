#pragma once
// Deterministic CPU-only CUDA substitute for testing ownership and failure paths.
#include <algorithm>
#include <cstdint>
#include <vector>
using cudaStream_t=void*;
using cudaGraphExec_t=void*;
struct FakeEvent {bool ready=false;};
using cudaEvent_t=FakeEvent*;
using CUcontext=void*;
using CUresult=int;
constexpr int CUDA_SUCCESS=0;
enum cudaError_t {cudaSuccess=0,cudaErrorNotReady=34,cudaErrorUnknown=999};
enum cudaMemcpyKind {cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2,cudaMemcpyDeviceToDevice=3};
enum cudaMemoryType {cudaMemoryTypeUnregistered=0,cudaMemoryTypeHost=1,cudaMemoryTypeDevice=2,cudaMemoryTypeManaged=3};
struct cudaPointerAttributes {cudaMemoryType type;int device;};
constexpr unsigned cudaStreamNonBlocking=1,cudaEventDisableTiming=2;
inline void* fake_context=reinterpret_cast<void*>(0x50000);
inline std::vector<int> fake_trace;
inline std::vector<FakeEvent*> fake_events;
inline bool fake_destroy_fails=false;
inline bool fake_wait_fails=false;
inline const char* cudaGetErrorString(cudaError_t e){return e==cudaSuccess?"success":"injected CUDA error";}
inline CUresult cuCtxGetCurrent(CUcontext* p){*p=fake_context;return CUDA_SUCCESS;}
inline cudaError_t cudaStreamGetFlags(cudaStream_t,unsigned* p){*p=cudaStreamNonBlocking;return cudaSuccess;}
inline cudaError_t cudaGetDevice(int* p){*p=0;return cudaSuccess;}
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* a,const void* ptr){
    auto v=reinterpret_cast<uintptr_t>(ptr);a->device=0;
    a->type=(v>=0x10000&&v<0x20000)?cudaMemoryTypeHost:
            (v>=0x20000&&v<0x30000)?cudaMemoryTypeDevice:cudaMemoryTypeUnregistered;
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* p,unsigned){*p=new FakeEvent;fake_events.push_back(*p);fake_trace.push_back(10);return cudaSuccess;}
inline cudaError_t cudaEventDestroy(cudaEvent_t p){
    if(fake_destroy_fails)return cudaErrorUnknown;
    fake_events.erase(std::remove(fake_events.begin(),fake_events.end(),p),fake_events.end());
    delete p;fake_trace.push_back(11);return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t){fake_trace.push_back(1);return cudaSuccess;}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t graph,cudaStream_t){fake_trace.push_back(2);return graph==reinterpret_cast<void*>(0xbad)?cudaErrorUnknown:cudaSuccess;}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t,cudaEvent_t,unsigned){fake_trace.push_back(3);return cudaSuccess;}
inline cudaError_t cudaEventRecord(cudaEvent_t p,cudaStream_t){p->ready=false;fake_trace.push_back(4);return cudaSuccess;}
inline cudaError_t cudaEventQuery(cudaEvent_t p){return p->ready?cudaSuccess:cudaErrorNotReady;}
inline cudaError_t cudaEventSynchronize(cudaEvent_t p){if(fake_wait_fails)return cudaErrorUnknown;p->ready=true;fake_trace.push_back(5);return cudaSuccess;}
inline cudaError_t cudaStreamSynchronize(cudaStream_t){for(auto p:fake_events)p->ready=true;fake_trace.push_back(6);return cudaSuccess;}
