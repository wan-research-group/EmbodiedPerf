<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="EmbodiedPerf: benchmarking and optimizing embodied AI, from inference latency to task-level efficiency" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://yichongzhang1116.github.io/EmbodiedPerf/"><b>Project page</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#repository-layout"><b>Layout</b></a> ·
  <a href="#add-your-own-policy-or-benchmark"><b>Add a workload</b></a> ·
  <a href="#usage"><b>Usage</b></a> ·
  <a href="#policy-backbone"><b>Policy Backbone</b></a> ·
  <a href="#paper"><b>Paper</b></a>
</p>

<!-- PAPER-LINK 1 of 2. When the paper is public, replace the first badge below with:
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b?style=flat-square&logo=arxiv&logoColor=white"></a>
-->
<p align="center">
  <a href="https://yichongzhang1116.github.io/EmbodiedPerf/"><img alt="Project page" src="https://img.shields.io/badge/project-page-2a78d6?style=flat-square"></a>
  <a href="#paper"><img alt="Paper: coming soon" src="https://img.shields.io/badge/paper-coming%20soon-8b949e?style=flat-square"></a>
  <img alt="Python 3.8+" src="https://img.shields.io/badge/python-3.8%2B-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/os-Linux-4b535d?style=flat-square&logo=linux&logoColor=white">
  <img alt="Platforms: H100, Jetson Thor, Jetson Orin" src="https://img.shields.io/badge/platforms-H100%20%C2%B7%20Jetson%20Thor%20%C2%B7%20Jetson%20Orin-76b900?style=flat-square&logo=nvidia&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f6fd6?style=flat-square"></a>
</p>

**EmbodiedPerf** is a benchmark suite and methodology for **measuring, understanding, and optimizing the execution efficiency of embodied AI systems**. This repository holds its code: the profiling SDK, the evaluator integrations, runnable examples, and the core of the Policy Backbone runtime.

The motivation, the findings and the results are on the [project page](https://yichongzhang1116.github.io/EmbodiedPerf/) and in the [paper](#paper).

## Quick start

Install this directory in the evaluator's Python environment.

```sh
python -m pip install .
```

The package includes source for the native Linux sampler. It builds on first use with a C compiler.

Two examples run end to end with a stand-in policy, so they need no simulator, checkpoint or GPU.

```sh
python examples/minimal_policy.py --output run/minimal
python examples/minimal_control.py --output run/minimal-control
```

The first runs episodes of policy calls and actions with a task outcome. The second runs periodic control at 50 Hz with two overrunning updates. Each prints its summary and writes it next to the raw traces. Add `--hardware auto` to record energy on a supported platform. To measure a real workload, replace the stand-in policy and keep the profiler calls.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/embodiedperf/`](src/embodiedperf) | The profiling SDK. `Profiler`, `ProfilerConfig` and `Episode` are the public API. `hardware.py` selects the energy scope of a platform, and `replay.py` runs sim-for-real replay. |
| [`src/embodiedperf/hf/`](src/embodiedperf/hf) | Periodic control timing (`profile_control`, `run_periodic`), the native 1 kHz sampler, and `record_workers` for co-execution. |
| [`src/embodiedperf/integrations/`](src/embodiedperf/integrations) | Helpers that the evaluator patches call: one profiler factory per benchmark, and policy-call adapters for manipulation and whole-body control. |
| [`integrations/`](integrations/README.md) | Evaluator patches against pinned upstream revisions, with the commands to apply and run them. |
| [`examples/`](examples) | Two self-contained runs with a stand-in policy. |
| [`policy_backbone/`](policy_backbone/README.md) | The backend-independent core of the Policy Backbone runtime. |
| [`tests/`](tests) | Tests of the measurement boundaries. |
| [`docs/`](docs) | Source of the project page. |

## Add your own policy or benchmark

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/integration-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/integration-light.svg">
    <img alt="Three hooks attach EmbodiedPerf to an existing evaluation stack. Episode hooks attach to the evaluator loop, call hooks to the policy inference call, and collectors to the hardware. All three feed the EmbodiedPerf profiler, which writes summary.json, traces.jsonl and requests.csv." src="assets/integration-light.svg" width="100%">
  </picture>
</p>

**Three hooks attach EmbodiedPerf to an evaluation stack that already exists.** They are context managers placed around the evaluator's rollout loop and the policy's inference call, so the policy implementation, the task definition and the success criterion do not change.

```python
config = ProfilerConfig(output_dir="run", benchmark="MyBenchmark", model="my-policy",
                        **hardware_options("auto"))                  # 3. collectors
with Profiler(config) as profiler:
    for trial in trials:
        with profiler.episode(trial.name) as episode:                # 1. episode hook
            ...                                                      #    your rollout loop
            with episode.stage("policy", kind="policy_inference"):   # 2. call hook
                actions = policy.infer(observation)
            ...
            episode.finish(success=success)                          # 1. evaluator's outcome
```

That is the whole integration. [integrations/README.md](integrations/README.md#adding-a-policy-or-a-benchmark) shows the same change for a policy on a benchmark that is already hooked and for a new evaluator.

## Usage

The same hooks measure a workload in simulation, in sim-for-real replay, and inside a real robot's feedback loop.

### High-level policies

The snippet above is the pattern: an episode wraps one rollout, and a stage wraps each policy call. [`examples/minimal_policy.py`](examples/minimal_policy.py) is a complete loop, with a second stage of kind `environment_step` around action execution.

- **Setup.** The evaluator keeps its own reset, warm-up, termination and success criterion. Reset and warm-up stay outside the episode.
- **Timing.** Mark only actual inference calls. With an asynchronous backend, consume the ready action or wait on its completion event inside the stage. With RPC, time the request at the client and collect energy on the host that owns the policy device.
- **Output.** `report/summary.json` and `traces.jsonl`, described under [Measurements and outputs](#measurements-and-outputs).

### Whole-body control

`profile_control` releases one `update(slot)` function at a fixed rate and times every release. [`examples/minimal_control.py`](examples/minimal_control.py) is a complete run.

```python
from embodiedperf.hf import profile_control
from embodiedperf.integrations.wbc import full_sonic

def update(slot):
    observation, decoder_tail = inputs[slot % len(inputs)]
    return full_sonic(encoder_session, decoder_session, observation, decoder_tail)

summary = profile_control("control-run", update, model="SONIC", releases=500, hz=50,
                          hardware="thor")
```

- **Setup.** Load and warm the policy before the call. Each slot has an absolute release time, and one update executes at a time. A slot more than one period late is skipped.
- **Timing.** Service time runs from dispatch and response time from the scheduled release, both through CPU-visible output. An asynchronous update can supply `wait_for_output(result)`.
- **Sampling.** A separate native process samples scheduler counters at 1 kHz and records device telemetry on a slower lane. The energy window spans the first release through the full final period or the last completed update, whichever is later.
- **Output.** `summary.json` reports both times with the scheduled, completed and skipped counts, and `requests.csv` preserves every slot.

### Co-execution

The high-level policy and the controller run as separate processes, and each is timed as in a standalone run.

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

- **Setup.** Start both processes, warm both, and give them one start time on the monotonic clock.
- **Timing.** Each process times its own requests with `run_periodic`. The launcher holds `record_workers` around the window, so one native sampler follows both processes. `record_workers` creates the telemetry directory, which must not exist yet.
- **Output.** `trace.summary()` gives the scheduled, completed and skipped counts and the response-time quantiles of each process.
- **Baseline.** Run the controller alone with the same inputs and settings for the matched standalone baseline.

### Sim-for-real replay

Simulator wall clock counts simulation and rendering instead of the physical time that actions take. `replay_episode` runs the real policy on preloaded successful trajectories on the target hardware, paced by the physical action durations, and needs no robot. Each recorded action has a physical duration and a dispatch flag. The first dispatch starts the task and the last action ends it. The success rate is reported from the simulation run.

```python
from embodiedperf import Profiler, ProfilerConfig
from embodiedperf.hardware import hardware_options
from embodiedperf.replay import ReplayStep, replay_episode

# One step per recorded action: the observation before it, its physical
# duration, and whether a policy call was dispatched before it.
steps = [ReplayStep(observation=obs, action_duration_s=duration, dispatch=dispatched)
         for obs, duration, dispatched in recorded_episode]

config = ProfilerConfig(output_dir="replay", benchmark="RoboTwin", model="pi0.5",
                        cold_start_episodes=0,
                        metadata={"source_successes": successes, "source_attempts": attempts},
                        **hardware_options("thor"))
with Profiler(config) as profiler:
    replay_episode(profiler, "trial-0", steps, lambda obs: policy.infer(obs)["actions"])
```

## Measurements and outputs

Every run reports the same metrics with the same boundaries.

| Metric | Covers | Reported as |
| --- | --- | --- |
| Request latency | One policy call, from dispatch to CPU-visible output | P50 and P99 over completed requests |
| Response time | One periodic control update, from its scheduled release to CPU-visible output, including any wait before dispatch | P50 and P99, with scheduled, completed and skipped counts |
| Task latency | The active episode, including actions and waits | Mean over successful episodes |
| Task energy | The same episode, in the energy scope of the platform | Mean over successful episodes |
| Success rate | The evaluator's own success criterion | Successes over measured attempts |

| Run | Files in the output directory |
| --- | --- |
| `Profiler`, for episodes and policy calls | `report/summary.json` with the metrics above, and `traces.jsonl` with the raw samples and timestamps |
| `profile_control`, for periodic control | `summary.json`, `requests.csv` with one row per release, and `telemetry/` with the native sampler's trace |

## Supported workloads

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

- **Manipulation.** The functions in `embodiedperf.integrations.manipulation` call loaded policies or the DM0.5 HTTP endpoint. Preserve the upstream reset and observation-history updates when using a stateful policy.
- **Whole-body control.** HOMIE balance/walk, SONIC decoder or encoder plus decoder, and Metatron. `embodiedperf.integrations.wbc` accepts ONNX Runtime sessions or the loaded native Metatron PyTorch prior.

The evaluator supplies its existing model dependencies, sessions, observations and checkpoints.

## Policy Backbone

Policy Backbone is a runtime that coordinates a high-level policy and a low-level controller on a shared GPU. It runs one periodic control update as a compiled plan: control priority in one execution domain removes the time-slice wait, and a single submission removes the host round trip between stages.

[`policy_backbone/`](policy_backbone/README.md) holds the backend-independent part of the runtime, the plan compiler and the native executor, with its own build and test commands. Adapters for specific policies are not included.

## Tests

```sh
python -m pip install pytest
python -m pytest tests
```

The tests cover the measurement boundaries and need no simulator or checkpoint. The Policy Backbone core has its own tests, listed in [its README](policy_backbone/README.md#build-and-test).

## Paper

<!-- PAPER-LINK 2 of 2. When the paper is public, replace the sentence below with the link and a BibTeX entry. -->
The paper that describes EmbodiedPerf and Policy Backbone is coming soon. This section will link to it and give a citation entry.

## License

[MIT](LICENSE)
