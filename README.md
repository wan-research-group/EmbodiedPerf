# EmbodiedPerf

EmbodiedPerf instruments an existing evaluator and its deployed policies. Install this directory in the evaluator's Python environment with `python -m pip install .`. The package includes source for the native Linux sampler. It builds on first use with a C compiler.

| Component | Entry point |
| --- | --- |
| High-level profiling | `Profiler`, `ProfilerConfig`, `episode.stage()`, `episode.finish()` |
| Paced observation replay | `embodiedperf.replay.ReplayStep`, `replay_episode()` |
| Periodic whole-body control | `embodiedperf.hf.profile_control()`, `run_periodic()`, `TickMarks` |
| Co-execution | `run_periodic()` in each policy process, `embodiedperf.hf.record_workers()` in the launcher |
| Hardware selection | `embodiedperf.hardware.hardware_options()` |
| Policy and benchmark adapters | `embodiedperf.integrations` and [evaluator patches](integrations/README.md) |
| Policy Backbone runtime | [`policy_backbone/`](policy_backbone/README.md): plan compiler and native executor, built separately from the Python package |

### High-level policies

```python
from embodiedperf import Profiler, ProfilerConfig
from embodiedperf.hardware import hardware_options

config = ProfilerConfig(output_dir="run", benchmark="LIBERO-Spatial", model="pi0.5",
                        cold_start_episodes=0, **hardware_options("thor"))
with Profiler(config) as profiler:
    obs = reset_and_warm_up()
    with profiler.episode("trial-0") as episode:
        while True:
            with episode.stage("policy", kind="policy_inference"):
                actions = policy.infer(obs)["actions"]  # CPU-visible output
            with episode.stage("step", kind="environment_step"):
                obs, terminal, success = execute_actions(actions)
            if terminal:
                episode.finish(success=bool(success))
                break
```

The evaluator owns reset, warmup, termination and the success criterion. Mark only actual inference calls. For an asynchronous backend, consume the ready action or wait on its completion event inside the request stage. For RPC, time the request at the client and collect energy on the host that owns the policy device. Task costs cover the active episode including actions and waits. The JSON summary reports successful-task means, success over measured attempts, and P50/P99 over completed requests. Raw samples and timestamps are in `traces.jsonl`.

`replay_episode` runs the real policy on preloaded successful trajectories. Each recorded action has a physical duration and a dispatch flag. The first dispatch starts the task and the last action ends it. Supply `source_successes` and `source_attempts` in the profiler's run metadata to report the original simulation success rate.

### Whole-body control

```python
from embodiedperf.hf import profile_control
from embodiedperf.integrations.wbc import full_sonic

def update(slot):
    observation, decoder_tail = inputs[slot % len(inputs)]
    return full_sonic(encoder_session, decoder_session, observation, decoder_tail)

summary = profile_control("control-run", update, model="SONIC", releases=500, hz=50,
                          hardware="thor")
```

Load and warm the policy before entering the window. Each slot has an absolute release time. One update executes at a time. A slot more than one period late is skipped. `requests.csv` preserves every slot, and the summary reports service from dispatch and response from release through CPU-visible output. An asynchronous update can supply `wait_for_output(result)`. A separate native process samples scheduler counters at 1 kHz and records device telemetry on a slower lane. The energy window spans the first release through the full final period or the last completed update, whichever is later.

### Co-execution

Co-execution uses the same request timing as a standalone run. Start the high-level policy and the controller as separate processes, warm both, and give them one start time on the monotonic clock. Each process times its own requests with `run_periodic`. The launcher holds `record_workers` around the window, so one native sampler follows both processes.

```python
# Launcher, once both processes are loaded and warm
from embodiedperf.hf import record_workers

with record_workers("run/telemetry", [control.pid, high_level.pid]):
    start_ns = time.perf_counter_ns() + 1_000_000_000
    send_start(start_ns)
    control.wait()
    high_level.wait()

# Each policy process, with its own update, rate and output file
from embodiedperf.hf import run_periodic

time.sleep(max(0, start_ns - time.perf_counter_ns()) / 1e9)
trace = run_periodic(update, releases=releases, hz=hz)
trace.write("run/control.csv")
```

`record_workers` creates the telemetry directory, which must not exist yet. `trace.summary()` gives the scheduled, completed and skipped counts and the response-time quantiles of each process. Run the controller alone with the same inputs and settings for the matched standalone baseline.

### Adapters

| Scope | Implementations |
| --- | --- |
| LIBERO-Spatial, RoboTwin | π₀.₅, DM0.5, Fast-WAM and TurboVLA. Evaluator patches cover all eight policy–benchmark combinations. The functions in `integrations/manipulation.py` call loaded policies or the DM0.5 HTTP endpoint. Preserve the upstream reset and observation-history updates when using a stateful policy. |
| RoboCasa, SimplerEnv | Evaluator hooks for RoboCasa π₀ and GR00T N1.5, and SimplerEnv RT-1-X. |
| WBC | HOMIE balance/walk, SONIC decoder or encoder plus decoder, and Metatron. `integrations/wbc.py` accepts ONNX Runtime sessions or the loaded native Metatron PyTorch prior. |
| H100 | NVML counter differences on the selected physical policy GPU. `gpu_ids` selects the device independently of the simulator. |
| Jetson Thor, Jetson Orin | Thor uses the VIN board input. Orin sums VDD_GPU_SOC, VDD_CPU_CV and VIN_SYS_5V0 for module energy. `hardware_options("auto")` reads the Jetson board model. |

The evaluator supplies its existing model dependencies, sessions, observations and checkpoints.
