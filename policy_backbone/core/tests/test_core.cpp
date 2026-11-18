#include "../backbone.h"
#include "fake_cuda.h"
#include <cassert>
#include <cstdio>
#include <stdexcept>

static int reject(void*,void*){return 42;}
static int throwing(void*,void*){throw std::runtime_error("injected");}
static pb_stats stats(pb_plan* p){pb_stats s={};assert(pb_get_stats(p,&s)==PB_OK);return s;}
int main(){
    pb_step steps[4]={};
    steps[0].kind=PB_COPY;steps[0].src=(void*)0x10010;steps[0].dst=(void*)0x20010;steps[0].bytes=16;steps[0].copy_kind=PB_HOST_TO_DEVICE;
    steps[1].kind=PB_GRAPH;steps[1].handle=(void*)0x30010;
    steps[2].kind=PB_GRAPH;steps[2].handle=(void*)0x30020;
    steps[3].kind=PB_COPY;steps[3].src=(void*)0x20030;steps[3].dst=(void*)0x10030;steps[3].bytes=16;steps[3].copy_kind=PB_DEVICE_TO_HOST;
    pb_plan_desc d={1,4,steps,(void*)0x40000,0,0};
    assert(pb_validate(&d)==PB_OK);assert(fake_trace.empty());
    d.abi_version=0;assert(pb_validate(&d)==PB_INVALID);d.abi_version=1;
    d.stream=(void*)1;assert(pb_validate(&d)==PB_INVALID);d.stream=(void*)0x40000;
    steps[0].flags=2;assert(pb_validate(&d)==PB_INVALID);steps[0].flags=0;
    steps[0].bytes=SIZE_MAX;assert(pb_validate(&d)==PB_INVALID);steps[0].bytes=16;
    pb_plan* p=nullptr;assert(pb_create(&d,&p)==PB_OK);
    steps[1].handle=(void*)0xbad; // Verify descriptors were copied.
    uint64_t ticket=0,other=0;assert(pb_acquire(p,&ticket)==PB_OK);
    assert(pb_acquire(p,&other)==PB_BUSY);assert(pb_run(p)==PB_BUSY);
    assert(pb_submit(p,ticket)==PB_OK);assert(pb_submit(p,ticket)==PB_STATE);
    int ready=1;assert(pb_query(p,ticket,&ready)==PB_OK&&!ready);
    assert(pb_release(p,ticket)==PB_STATE);
    assert(pb_wait(p,ticket)==PB_OK);assert(pb_wait(p,ticket)==PB_OK);
    assert(pb_query(p,ticket,&ready)==PB_OK&&ready);
    assert(pb_acquire(p,&other)==PB_BUSY); // Completed outputs still leased.
    assert(stats(p).completed==1&&stats(p).completion_waits==1);
    assert(pb_release(p,ticket)==PB_OK);assert(pb_release(p,ticket)==PB_STATE);
    assert(pb_acquire(p,&other)==PB_OK&&other!=ticket);
    assert(pb_submit(p,ticket)==PB_STALE);assert(pb_cancel(p,other)==PB_OK);
    assert(pb_run(p)==PB_OK);
    auto s=stats(p);assert(s.submitted==2&&s.completed==2&&s.memcpy_calls==4&&s.graph_launches==4&&s.memcpy_bytes==64&&s.stage_waits==0);
    pb_timing tm={};assert(pb_get_timing(p,&tm)==PB_OK&&tm.submit_ns&&tm.wait_ns);
    fake_context=(void*)0x60000;assert(pb_run(p)==PB_STATE);assert(stats(p).state==PB_IDLE);
    assert(pb_destroy(p)==PB_STATE);fake_context=(void*)0x50000;
    fake_destroy_fails=true;assert(pb_destroy(p)==PB_CUDA);fake_destroy_fails=false;
    assert(pb_destroy(p)==PB_OK);assert(fake_events.empty());
    steps[1].handle=(void*)0x30010;steps[1].flags=steps[2].flags=PB_WAIT_AFTER;
    assert(pb_create(&d,&p)==PB_OK);assert(pb_run(p)==PB_OK);assert(stats(p).stage_waits==2);assert(pb_destroy(p)==PB_OK);
    steps[1].flags=steps[2].flags=0;
    steps[0].src=(void*)0x30000;assert(pb_create(&d,&p)==PB_INVALID&&p==nullptr);steps[0].src=(void*)0x10010;
    steps[1].kind=PB_CALLBACK;steps[1].callback=reject;
    assert(pb_create(&d,&p)==PB_OK);assert(pb_run(p)==PB_CALLBACK_ERROR);
    s=stats(p);assert(s.failed==1&&s.recovery_drains==1&&s.state==PB_FAILED&&s.graph_launches==0);
    assert(pb_acquire(p,&ticket)==PB_BUSY);assert(pb_destroy(p)==PB_OK);
    steps[1].callback=throwing;assert(pb_create(&d,&p)==PB_OK);assert(pb_run(p)==PB_CALLBACK_ERROR);assert(pb_destroy(p)==PB_OK);
    steps[1].kind=PB_GRAPH;steps[1].handle=(void*)0xbad;
    assert(pb_create(&d,&p)==PB_OK);assert(pb_run(p)==PB_CUDA);assert(stats(p).recovery_drains==1);assert(pb_destroy(p)==PB_OK);
    steps[1].handle=(void*)0x30010;
    assert(pb_create(&d,&p)==PB_OK);assert(pb_acquire(p,&ticket)==PB_OK);assert(pb_submit(p,ticket)==PB_OK);
    fake_wait_fails=true;assert(pb_wait(p,ticket)==PB_CUDA);fake_wait_fails=false;
    assert(stats(p).state==PB_FAILED);assert(pb_destroy(p)==PB_OK);
    assert(fake_events.empty());
    std::puts("PASS: descriptor validation, fixed-address leases, generations, completion, ordering, attribution counters, context checks, partial enqueue recovery, callback exceptions, and drain-before-destroy");
}
