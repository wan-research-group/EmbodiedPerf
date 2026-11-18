# Policy Backbone

Policy Backbone runs one periodic control update as a compiled plan on a shared GPU. This directory holds the backend-independent part of the runtime.

| Part | Files | Role |
| --- | --- | --- |
| Plan compiler | `optimizer/plan.py` | Validates the declared buffer bindings, orders stages by their data dependencies, and places host transfers only at external inputs and CPU-visible outputs. |
| Native executor | `core/backbone.cpp`, `core/runtime.py` | One native call enqueues the input copies, the stage graphs and the output copies consecutively on one stream, then waits on a final completion event. |

A backend adapter loads the original model, allocates fixed device and pinned-host buffers, and exports each stage as a CUDA graph (`cudaGraphExec_t`) bound to those buffers. It then describes the update to the compiler. Adapters for specific policies are not part of this directory.

```python
from optimizer.plan import Buffer, Stage, Region, compile_region

region = Region(
    buffers=[
        Buffer("observation", device_input, input_bytes, host=pinned_input, input=True),
        Buffer("latent", device_latent, latent_bytes),
        Buffer("action", device_output, output_bytes, host=pinned_output, output=True),
    ],
    stages=[
        Stage("encoder", encoder_graph, ("observation",), ("latent",)),
        Stage("decoder", decoder_graph, ("latent",), ("action",)),
    ],
    stream=stream_pointer,
    owners=[backend],
)
plan, description = compile_region(region)

# One control update: fill the pinned input, submit once, read the pinned output.
write_input(observation)
plan.run()
action = read_output()
```

Buffer addresses, graph handles and the stream are integers supplied by the adapter. The intermediate `latent` stays on the GPU, so the decoder is queued without a host round trip. `compile_region(region, stage_waits=True)` reinserts a stream wait after each stage for matched comparisons.

**Control priority.** The plan runs on the stream the adapter passes. To serve control first, create that stream with a higher priority (`cudaStreamCreateWithPriority`, or `torch.cuda.Stream(priority=-1)`) and run the control and high-level policy processes under one MPS daemon. The high-level policy keeps its own default-priority stream.

## Build and test

```sh
cd policy_backbone
bash core/build.sh                       # CUDA toolkit; POLICY_BACKBONE_CUDA_ROOT overrides /usr/local/cuda
bash core/tests/run_cpu_tests.sh         # executor against a CUDA substitute, no GPU needed
python3 -m unittest optimizer.test_plan  # compiler contracts
```

Run the commands from this directory so that `core` and `optimizer` are importable. The code needs Python 3.9 or newer and a C++17 compiler. The lease API, callback stages, and resource and failure semantics are documented in [core/README.md](core/README.md).
