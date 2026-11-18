# Native execution core

`backbone.cpp` executes an engine-provided plan. It contains no model names,
network layers, shape constants, neural network kernels, or model-specific
scheduling branches. Inputs, graph executables, streams and native enqueue
callbacks come from adapters.

The normal path queues copies and compute stages consecutively, then records a
completion event. It contains no intermediate host synchronization. The
`PB_WAIT_AFTER` descriptor flag deliberately inserts a stage wait for matched
mechanism experiments. Auxiliary-stream dependencies remain the engine adapter's
responsibility: all output-producing work must be joined onto the supplied
stream before an enqueue callback returns.

## Build and CPU verification

```bash
bash core/build.sh
bash core/tests/run_cpu_tests.sh
```

The CPU test suite compiles the exact core implementation against a deterministic
CUDA substitute. It tests pending completion, buffer reuse, generation checks,
CUDA-context mismatch, partial submissions, callbacks, failure recovery and
destruction. It does not measure or validate CUDA kernel execution. GPU output
correctness and performance are validated by the real policy adapters and
benchmark harness.

## Adapter interface

```python
from core import Plan

plan = Plan(
    stream=stream.cuda_stream,
    input_copies=[(device_input.data_ptr(), pinned_input.data_ptr(), input_bytes)],
    graphs=[graph_exec_pointer],
    output_copies=[(pinned_output.data_ptr(), device_output.data_ptr(), output_bytes)],
    owners=[backend, stream, pinned_input, device_input, pinned_output, device_output],
)

with plan.acquire() as ticket:
    # Fill this slot's input while its lease is held.
    ticket.submit()
    # Independent CPU work may proceed here.
    ticket.wait()
    # Consume or copy this slot's output before leaving the lease.

plan.close()
# Close backend sessions/contexts only after closing the plan.
```

`Plan.run()` combines acquire, submission, completion wait, and release in one
native call. It is intended for a single serial adapter caller that prepares
inputs and consumes outputs before the next call. For concurrent clients use
explicit leases, including input preparation and output consumption.

Advanced adapters use `steps=[Step.copy(...), Step.graph(...),
Step.native(native_function_address, user_pointer), Step.wait_event(...)]`.
Native callbacks have the C ABI `int enqueue(void *user, void *cuda_stream)` and
return zero on successful asynchronous submission. A Python callback is not a
native hot-path implementation. If a callback performs internal blocking, the
core cannot erase it; the adapter must expose and validate appropriate stages.

## Resource and failure semantics

- Each plan represents one fixed-address buffer slot and allows one outstanding
  generation. A completed output remains leased until explicitly released.
  Additional concurrent slots need separate bound buffers and appropriate
  backend execution contexts/graph instances; arbitrary address swapping is not
  sufficient for captured graphs.
- Descriptors are copied at creation. Graphs, buffers, callbacks, streams and
  events used as dependencies are borrowed. Python `owners` retain their objects
  strongly, but cannot prevent a caller from explicitly closing a backend early.
  Adapters must enforce `plan.close()` before closing those backend resources.
- An explicit non-default, nonblocking stream is required. Explicit host copy
  endpoints must be CUDA-pinned; device endpoints must be local-device or managed
  memory. The caller supplies correct allocation sizes and tensor layouts.
- Calls that execute CUDA work must use the owning CUDA context. Moving calls
  between threads requires making that context current first.
- No memory allocation occurs in native submission. Descriptor vectors, mutex
  and completion event are created during initialization.
- Partial enqueue failures drain the owned stream and place the plan into a
  failed state. Failed plans cannot silently reuse possibly invalid results.
- Destruction drains the borrowed stream before deleting the completion event.
  If draining/destruction fails, the native plan is retained for explicit
  recovery. A Python finalizer that cannot safely close also retains its owners
  instead of freeing buffers that may still be in use. Explicit close is the
  normal lifecycle, in the owning context.
- Native handle destruction must not race with another native API call. Python
  operations serialize lifecycle changes with a lock. No concurrent input/output
  access outside the lease is protected by that lock.

`Plan.stats` exposes submitted/completed/failed requests, copy bytes, graph and
callback launches, stage waits and recovery drains. `Plan.last_timing_ns` exposes
host acquire, submit, completion wait and release intervals. These intervals
describe host operations, not separate GPU kernel execution time. The benchmark
must retain release-to-CPU-action latency and missed releases as its primary
measurement.

The core owns no daemon, changes no power/clock setting, and does not intercept
CUDA calls. Graph extraction, when required for an existing backend, is an
initialization responsibility of the engine adapter.
