<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="EmbodiedPerf: benchmarking and optimizing embodied AI, from inference latency to task-level efficiency" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#what-it-measures"><b>What it measures</b></a> ·
  <a href="#how-it-attaches"><b>How it attaches</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#coverage"><b>Coverage</b></a> ·
  <a href="#policy-backbone"><b>Policy Backbone</b></a>
</p>

<p align="center">
  <img alt="Python 3.8+" src="https://img.shields.io/badge/python-3.8%2B-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/os-Linux-4b535d?style=flat-square&logo=linux&logoColor=white">
  <img alt="Platforms: H100, Jetson Thor, Jetson Orin" src="https://img.shields.io/badge/platforms-H100%20%C2%B7%20Jetson%20Thor%20%C2%B7%20Jetson%20Orin-76b900?style=flat-square&logo=nvidia&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f6fd6?style=flat-square"></a>
</p>

EmbodiedPerf is a benchmark suite and measurement SDK for the efficiency of embodied AI policies. It instruments an existing evaluator and its deployed policies, and reports request latency, task latency and task energy together with the task outcome. One contract covers manipulation policies, whole-body controllers, and both running together on one GPU.

- **Comparable.** One contract fixes what a request, a task and an energy window are, on H100, Jetson Thor and Jetson Orin.
- **Interference-aware.** Periodic control is timed from each scheduled release, alone or next to a high-level policy.
- **Task-grounded.** Latency and energy cover the whole task, including actions and waits, and come with the success rate.

This repository holds the profiling SDK, the evaluator hooks, and the core of the Policy Backbone runtime.

## What it measures

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/contract-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/contract-light.svg">
    <img alt="Measurement contract. For a low-rate policy, task latency and energy span every call and action of an episode, and request latency spans one call. For high-rate control, response time runs from a scheduled release to the output and request latency from dispatch to the output. A release more than one period late is skipped." src="assets/contract-light.svg" width="100%">
  </picture>
</p>

| Metric | Covers | Reported as |
| --- | --- | --- |
| Request latency | One policy call, from dispatch to CPU-visible output | P50 and P99 over completed requests |
| Response time | One periodic control update, from its scheduled release to CPU-visible output, including any wait before dispatch | P50 and P99, with scheduled, completed and skipped counts |
| Task latency | The active episode, including actions and waits | Mean over successful episodes |
| Task energy | The same episode, in the energy scope of the platform | Mean over successful episodes |
| Success rate | The evaluator's own success criterion | Successes over measured attempts |

The energy scope depends on the platform.

| Platform | Energy scope |
| --- | --- |
| H100 | NVML counter differences on the selected physical policy GPU. `gpu_ids` selects the device independently of the simulator. |
| Jetson Thor | The VIN board input. |
| Jetson Orin | Module energy, the sum of VDD_GPU_SOC, VDD_CPU_CV and VIN_SYS_5V0. |

`hardware_options("auto")` reads the Jetson board model.

## How it attaches

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/integration-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/integration-light.svg">
    <img alt="Episode hooks attach to the evaluator loop, call hooks to the policy inference call, and collectors to the hardware. All three feed the EmbodiedPerf profiler, which writes summary.json, traces.jsonl and requests.csv." src="assets/integration-light.svg" width="100%">
  </picture>
</p>

| Component | Entry point |
| --- | --- |
| High-level profiling | `Profiler`, `ProfilerConfig`, `episode.stage()`, `episode.finish()` |
| Paced observation replay | `embodiedperf.replay.ReplayStep`, `replay_episode()` |
| Periodic whole-body control | `embodiedperf.hf.profile_control()`, `run_periodic()`, `TickMarks` |
| Co-execution | `run_periodic()` in each policy process, `embodiedperf.hf.record_workers()` in the launcher |
| Hardware selection | `embodiedperf.hardware.hardware_options()` |
| Policy and benchmark adapters | `embodiedperf.integrations` and [evaluator patches](integrations/README.md) |
| Policy Backbone runtime | [`policy_backbone/`](policy_backbone/README.md): plan compiler and native executor, built separately from the Python package |

## Quick start

Install this directory in the evaluator's Python environment.

```sh
python -m pip install .
```

The package includes source for the native Linux sampler. It builds on first use with a C compiler.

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

## Coverage

| Policy | LIBERO-Spatial | RoboTwin | RoboCasa | SimplerEnv | Standalone control replay |
| --- | :---: | :---: | :---: | :---: | :---: |
| π₀.₅ | ✓ | ✓ | | | |
| DM0.5 | ✓ | ✓ | | | |
| Fast-WAM | ✓ | ✓ | | | |
| TurboVLA | ✓ | ✓ | | | |
| π₀ | | | ✓ | | |
| GR00T N1.5 | | | ✓ | | |
| RT-1-X | | | | ✓ | |
| HOMIE | | | | | ✓ |
| SONIC | | | | | ✓ |
| Metatron | | | | | ✓ |

Each mark is an evaluator patch against a pinned upstream revision. [integrations/README.md](integrations/README.md) lists the revisions and the commands.

- **Manipulation.** The functions in `integrations/manipulation.py` call loaded policies or the DM0.5 HTTP endpoint. Preserve the upstream reset and observation-history updates when using a stateful policy.
- **Whole-body control.** HOMIE balance/walk, SONIC decoder or encoder plus decoder, and Metatron. `integrations/wbc.py` accepts ONNX Runtime sessions or the loaded native Metatron PyTorch prior.

The evaluator supplies its existing model dependencies, sessions, observations and checkpoints.

## Policy Backbone

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/backbone-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/backbone-light.svg">
    <img alt="Before: a control update waits for a time slice, runs its encoder, returns to the host, waits again and runs its decoder. After, with Policy Backbone: the update waits only for the running kernel, then runs encoder and decoder back to back." src="assets/backbone-light.svg" width="100%">
  </picture>
</p>

Policy Backbone runs one periodic control update as a compiled plan on a shared GPU. Control priority in one execution domain removes the time-slice wait, and a single submission removes the host round trip between encoder and decoder. The timelines above are schematic.

[`policy_backbone/`](policy_backbone/README.md) holds the backend-independent part of the runtime, the plan compiler and the native executor. It is built separately from the Python package. Adapters for specific policies are not part of this repository.

## License

[MIT](LICENSE)
