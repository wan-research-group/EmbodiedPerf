"""Model-independent CUDA execution plans with borrowed-resource ownership.

Inputs must be prepared only while their lease is held. Outputs remain valid
until that lease is released. One Plan represents one fixed-address buffer slot;
additional in-flight slots require separate plans and backend execution contexts.
"""
from __future__ import annotations
import ctypes as C
from pathlib import Path
import threading
import weakref

HERE = Path(__file__).resolve().parent
_FAILED_CLOSE_KEEPALIVE = []

class BackboneError(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)

class Step(C.Structure):
    _fields_ = [('kind',C.c_uint32),('flags',C.c_uint32),('dst',C.c_void_p),
                ('src',C.c_void_p),('bytes',C.c_size_t),('copy_kind',C.c_uint32),
                ('reserved',C.c_uint32),('handle',C.c_void_p),
                ('callback',C.c_void_p),('user',C.c_void_p)]

    @classmethod
    def copy(cls, dst, src, nbytes, direction):
        return cls(kind=1,dst=int(dst),src=int(src),bytes=int(nbytes),copy_kind=int(direction))

    @classmethod
    def graph(cls, handle, wait_after=False):
        return cls(kind=2,handle=int(handle),flags=int(wait_after))

    @classmethod
    def native(cls, callback_address, user=0, wait_after=False):
        """Native C function: int enqueue(void *user, void *cuda_stream).

        This must enqueue asynchronously and join all auxiliary streams. Keep
        the native library, callback context, and backend alive via owners.
        """
        return cls(kind=3,callback=int(callback_address),user=int(user),flags=int(wait_after))

    @classmethod
    def wait_event(cls, event):
        return cls(kind=4,handle=int(event))

class _Desc(C.Structure):
    _fields_=[('abi_version',C.c_uint32),('step_count',C.c_uint32),
              ('steps',C.POINTER(Step)),('stream',C.c_void_p),
              ('flags',C.c_uint32),('reserved',C.c_uint32)]

class _Stats(C.Structure):
    _fields_=[(k,C.c_uint64) for k in ('acquired','submitted','completed','failed',
        'graph_launches','callback_launches','memcpy_calls','memcpy_bytes',
        'stage_waits','completion_waits','recovery_drains','generation')]+[
        ('state',C.c_uint32),('reserved',C.c_uint32)]

class _Timing(C.Structure):
    _fields_=[(k,C.c_uint64) for k in ('acquire_ns','submit_ns','wait_ns','release_ns')]

def _load(path):
    lib=C.CDLL(str(path))
    lib.pb_abi_version.argtypes=[];lib.pb_abi_version.restype=C.c_uint32
    lib.pb_last_error.argtypes=[];lib.pb_last_error.restype=C.c_char_p
    definitions={
        'validate':[C.POINTER(_Desc)], 'create':[C.POINTER(_Desc),C.POINTER(C.c_void_p)],
        'acquire':[C.c_void_p,C.POINTER(C.c_uint64)],
        'cancel':[C.c_void_p,C.c_uint64], 'submit':[C.c_void_p,C.c_uint64],
        'query':[C.c_void_p,C.c_uint64,C.POINTER(C.c_int)],
        'wait':[C.c_void_p,C.c_uint64], 'release':[C.c_void_p,C.c_uint64],
        'run':[C.c_void_p], 'get_stats':[C.c_void_p,C.POINTER(_Stats)],
        'get_timing':[C.c_void_p,C.POINTER(_Timing)], 'destroy':[C.c_void_p],
    }
    for name,args in definitions.items():
        fn=getattr(lib,'pb_'+name);fn.argtypes=args;fn.restype=C.c_int
    if lib.pb_abi_version()!=1:raise RuntimeError('Unsupported policy backbone ABI')
    return lib

def _finalize(lib, handle, owners):
    # If GC runs without the owning CUDA context, retain resources instead of
    # freeing borrowed buffers while device work may still access them.
    if lib.pb_destroy(handle):
        _FAILED_CLOSE_KEEPALIVE.append((lib,handle,owners))

class Plan:
    def __init__(self, *, stream, input_copies=(), graphs=(), output_copies=(),
                 owners=(), stage_waits=False, steps=None, library=None):
        self._lock=threading.RLock()
        self.stream=int(stream)
        self._owners=tuple(owners)
        self._lib=_load(library or HERE/'libpolicy_backbone.so')
        if steps is not None:
            if input_copies or graphs or output_copies or stage_waits:
                raise ValueError('Use either explicit steps or copy/graph convenience descriptors')
            sequence=list(steps)
        else:
            sequence=[Step.copy(*c,1) for c in input_copies]
            sequence += [Step.graph(g,stage_waits) for g in graphs]
            sequence += [Step.copy(*c,2) for c in output_copies]
        if not all(isinstance(s,Step) for s in sequence):raise TypeError('steps must contain Step instances')
        array=(Step*len(sequence))(*sequence)
        desc=_Desc(1,len(sequence),array,self.stream,0,0)
        self._handle=C.c_void_p()
        self._check(self._lib.pb_create(C.byref(desc),C.byref(self._handle)))
        self._finalizer=weakref.finalize(self,_finalize,self._lib,self._handle,self._owners)
        self.metadata={'abi_version':1,'step_count':len(sequence),
            'kinds':[int(s.kind) for s in sequence],'stage_waits':sum(bool(s.flags&1) for s in sequence),
            'resource_ownership':'borrowed; Python owners retained until close',
            'in_flight_capacity':1,'completion':'CUDA event after complete submission chain',
            'host_allocations_in_native_submit':0,'nn_operations':'provided by engine adapter'}

    def _check(self, status):
        if status:
            message=self._lib.pb_last_error()
            raise BackboneError(status,message.decode() if message else f'Backbone error {status}')

    def _open(self):
        if not self._handle.value:raise RuntimeError('Plan is closed')

    def acquire(self):
        with self._lock:
            self._open();generation=C.c_uint64()
            self._check(self._lib.pb_acquire(self._handle,C.byref(generation)))
            return Lease(self,generation.value)

    def run(self):
        """One C entry: submit, await completion, return the buffer slot to idle.

        For adapters with one serial caller. Caller must prepare input and copy
        or consume output before another caller reuses these same buffers.
        Use acquire() for asynchronous execution or explicit ownership.
        """
        with self._lock:
            self._open();self._check(self._lib.pb_run(self._handle))

    @property
    def stats(self):
        with self._lock:
            self._open();result=_Stats()
            self._check(self._lib.pb_get_stats(self._handle,C.byref(result)))
            return {name:int(getattr(result,name)) for name,_ in result._fields_ if name!='reserved'}

    @property
    def last_timing_ns(self):
        with self._lock:
            self._open();result=_Timing()
            self._check(self._lib.pb_get_timing(self._handle,C.byref(result)))
            return {name:int(getattr(result,name)) for name,_ in result._fields_}

    def close(self):
        with self._lock:
            if not self._handle.value:return
            self._check(self._lib.pb_destroy(self._handle))
            self._finalizer.detach();self._handle=C.c_void_p();self._owners=()

    def __enter__(self):self._open();return self
    def __exit__(self,*args):self.close()

class Lease:
    def __init__(self, plan, generation):
        self.plan=plan;self.generation=generation;self.submitted=False;self.released=False

    def _call(self, name, *args):
        if self.released:raise RuntimeError('Lease is released')
        p=self.plan
        with p._lock:
            p._open();p._check(getattr(p._lib,'pb_'+name)(p._handle,self.generation,*args))

    def submit(self):
        self._call('submit');self.submitted=True;return self

    def query(self):
        ready=C.c_int();self._call('query',C.byref(ready));return bool(ready.value)

    def wait(self):self._call('wait');return self

    def release(self):
        self._call('release' if self.submitted else 'cancel');self.released=True

    def __enter__(self):return self
    def __exit__(self, exc_type, exc, tb):
        if self.released:return
        try:
            if self.submitted:self.wait()
            self.release()
        except Exception:
            if exc_type is None:raise

Ticket = Lease
