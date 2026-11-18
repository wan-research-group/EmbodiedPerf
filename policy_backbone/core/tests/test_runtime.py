"""Python ownership tests using the CPU CUDA substitute, never the GPU."""
import ctypes as C
import gc
from pathlib import Path
import sys
import weakref
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from core.runtime import Plan, Step, BackboneError

LIB=Path(__file__).with_name('libpolicy_backbone_fake.so')
class Owner:pass
owner=Owner();ref=weakref.ref(owner)
p=Plan(stream=0x40000,input_copies=[(0x20010,0x10010,16)],graphs=[0x30010],
       output_copies=[(0x10030,0x20030,16)],owners=[owner],library=LIB)
del owner;gc.collect();assert ref() is not None
lease=p.acquire()
try:p.acquire();raise AssertionError('concurrent reuse allowed')
except BackboneError as e:assert e.code==2
lease.submit();assert not lease.query()
try:lease.release();raise AssertionError('premature release allowed')
except BackboneError as e:assert e.code==4
lease.wait();assert lease.query();lease.release()
try:lease.wait();raise AssertionError('released lease usable')
except RuntimeError:pass
with p.acquire() as lease:pass # Unsubmitted cancellation.
with p.acquire() as lease:lease.submit().wait()
assert p.stats['completed']==2
p.run();assert p.stats['completed']==3
assert p.last_timing_ns['submit_ns']>0
p.close();p.close();gc.collect();assert ref() is None
for operation in [p.run,p.acquire,lambda:p.stats,lambda:p.last_timing_ns]:
    try:operation();raise AssertionError('closed plan usable')
    except RuntimeError:pass
with Plan(stream=0x40000,graphs=[0x30010],stage_waits=True,library=LIB) as q:
    q.run();assert q.stats['stage_waits']==1
with Plan(stream=0x40000,steps=[Step.graph(0x30010)],library=LIB) as q:
    ticket=q.acquire().submit()
    q.close() # Must drain in-flight work before destroying the event.
    try:ticket.wait();raise AssertionError('ticket survives close')
    except RuntimeError:pass
print('PASS: Python owners retained, completed output leases, context-manager cancellation, attribution, explicit steps, after-close errors, pending-close drain')
