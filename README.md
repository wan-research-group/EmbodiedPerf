<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="EmbodiedPerf: benchmarking and optimizing embodied AI, from inference latency to task-level efficiency" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#why-embodiedperf"><b>Why</b></a> ·
  <a href="#policy-backbone"><b>Policy Backbone</b></a> ·
  <a href="#measurement-contract"><b>Contract</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#add-your-own-policy-or-benchmark"><b>Add a workload</b></a> ·
  <a href="#paper"><b>Paper</b></a>
</p>

<!-- PAPER-LINK 1 of 2. When the paper is public, replace the first badge below with:
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b?style=flat-square&logo=arxiv&logoColor=white"></a>
-->
<p align="center">
  <a href="#paper"><img alt="Paper: coming soon" src="https://img.shields.io/badge/paper-coming%20soon-8b949e?style=flat-square"></a>
  <img alt="Python 3.8+" src="https://img.shields.io/badge/python-3.8%2B-3776ab?style=flat-square&logo=python&logoColor=white">
  <img alt="Linux" src="https://img.shields.io/badge/os-Linux-4b535d?style=flat-square&logo=linux&logoColor=white">
  <img alt="Platforms: H100, Jetson Thor, Jetson Orin" src="https://img.shields.io/badge/platforms-H100%20%C2%B7%20Jetson%20Thor%20%C2%B7%20Jetson%20Orin-76b900?style=flat-square&logo=nvidia&logoColor=white">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2f6fd6?style=flat-square"></a>
</p>

**EmbodiedPerf** is a benchmark suite and methodology for **measuring, understanding, and optimizing the execution efficiency of embodied AI systems**. Its **unified measurement contract** makes results comparable across tasks, policies, runtimes, and hardware, reporting inference latency, control response time, and task-level latency and energy alongside task outcomes. The benchmark covers manipulation, whole-body control, and their co-execution on server and onboard platforms.

Systematic characterization across this benchmark space reveals how action execution, computational bottlenecks, power management, and GPU interference shape task efficiency and control responsiveness. These findings guide two applications: an **analytical performance model** that connects operator- and inference-level costs to task latency and energy, and **Policy Backbone**, a runtime that coordinates high-level policies and low-level controllers on a shared GPU. Relative to uncoordinated co-execution on the same backends, Policy Backbone reduces control P99 response time by up to **5.8× on Jetson Thor**.

This repository provides the profiling SDK, evaluator integrations, examples, and the core Policy Backbone runtime.

## Why EmbodiedPerf

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/why-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/why-light.svg">
    <img alt="Four results. One contract: the same π₀.₅ runs on RoboTwin give 5.57 kJ per task as a mean over successful episodes and 27.94 kJ when all attempts are divided by successes. Sim-for-real replay: TurboVLA takes 4.59× as long as Fast-WAM by simulator wall clock and about 6% less by replay. Low overhead: the sampler changes the median control response time by 1.6% and uses 4.0–4.9% of one CPU core. Interference-aware: SONIC next to a high-level policy on Jetson Thor has a 21.9 ms P99 control response time when uncoordinated and 4.4 ms with Policy Backbone." src="assets/why-light.svg" width="100%">
  </picture>
</p>

- **Comparable measurements.** A unified measurement contract standardizes timing and energy boundaries, execution conditions, and aggregation rules, enabling meaningful efficiency comparisons across policies, runtimes, and hardware platforms. [Measurement contract](#measurement-contract)

- **Standardized tasks, realistic execution costs.** EmbodiedPerf leverages established simulation benchmarks for standardized task evaluation, while sim-for-real replay measures policy execution on target hardware with timing that accounts for the physical duration of robot actions. [Sim-for-real replay](#sim-for-real-replay)

- **Interference-aware profiling.** EmbodiedPerf measures high-level policies and periodic controllers both in isolation and during shared-GPU co-execution. It captures scheduling delays, tail response times, and missed control deadlines that standalone inference benchmarks overlook.

- **Low-overhead measurement.** Lightweight request instrumentation and separate resource samplers minimize measurement interference. A native sampler supports 1 kHz control profiling, with only 1.6% median response-time perturbation in validation.

- **Easy integration and extensibility.** EmbodiedPerf integrates with existing policy and benchmark workflows through lightweight profiling hooks, without modifying policy implementations or task definitions. New policies, benchmarks, and hardware platforms can be added with minimal integration effort. [Add a workload](#add-your-own-policy-or-benchmark)

## Policy Backbone

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/backbone-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/backbone-light.svg">
    <img alt="Before: a control update waits for a time slice, runs its encoder, returns to the host, waits again and runs its decoder. After, with Policy Backbone: the update waits only for the running kernel, then runs encoder and decoder back to back." src="assets/backbone-light.svg" width="100%">
  </picture>
</p>

Policy Backbone runs one periodic control update as a compiled plan on a shared GPU. Control priority in one execution domain removes the time-slice wait, and a single submission removes the host round trip between encoder and decoder.

With Policy Backbone, a controller that shares the GPU with a high-level policy responds faster at the tail on every tested policy pair.

| Platform | Control P99 response time |
| --- | --- |
| Jetson Thor | 5.0× to 5.8× lower |
| H100 | 1.4× to 3.0× lower |
| Jetson Orin | 1.5× to 2.8× lower |

[`policy_backbone/`](policy_backbone/README.md) holds the backend-independent part of the runtime, the plan compiler and the native executor.

## Measurement contract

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

## Sim-for-real replay

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/simreal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/simreal-light.svg">
    <img alt="Top: a simulation run, where policy calls alternate with simulator steps and the evaluator decides success. Three things carry over: the observations are replayed into the same policy, the executed actions set the wait after each call, and the success rate is reported from the simulation run. Bottom: the replay on the target hardware, where each call is followed by a wait that lasts the physical duration of the executed actions. Task latency and task energy span the calls and the waits." src="assets/simreal-light.svg" width="100%">
  </picture>
</p>

The same hooks measure a workload in three execution modes.

| Mode | What runs | Why it matters |
| --- | --- | --- |
| Simulation | The policy and the simulator loop, on the wall clock | Established benchmarks define their tasks and success criteria in simulation, so task outcomes are standardized and repeatable. It also measures the cost of simulated evaluation and reinforcement-learning rollouts. |
| Sim-for-real replay | Recorded observations through the policy on the target hardware, paced by physical action durations and the control period | Simulator wall clock counts simulation and rendering instead of the physical time that actions take. Replay gives task latency and energy on the target hardware with physical action timing, and needs no robot. |
| [Real robot](#real-robot-evaluation) | The policy inside the robot's own feedback loop | On a robot, a delay changes the observations that follow, which recorded observations cannot show. This mode measures task latency, energy and success in the closed loop. |

`replay_episode` runs the real policy on preloaded successful trajectories. Each recorded action has a physical duration and a dispatch flag. The first dispatch starts the task and the last action ends it.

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

## Real-robot evaluation

<p align="center">
  <img alt="A Franka arm grips a green cube resting on the table, before lifting." src="assets/real-robot-start.jpg" width="49%">
  <img alt="The same arm holds the green cube above the table, after lifting." src="assets/real-robot-end.jpg" width="49%">
</p>
<p align="center"><sub>π₀.₅ drives a Franka arm through "pick up the green cube": before lifting (left) and after lifting (right).</sub></p>

The same hooks measure a policy inside a physical robot's feedback loop. In this run π₀.₅ executes on an RTX 5090 host and drives a Franka arm through the task "pick up the green cube".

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

That is the whole integration, and the existing ones show how little there is to write.

| To add | You write | Existing example |
| --- | --- | --- |
| A policy, on a benchmark that is already hooked | Hook 2 only: one `episode.stage(..., kind="policy_inference")` around the inference call | TurboVLA on RoboTwin, **17 added lines** |
| A benchmark or an evaluator | Hooks 1 and 2: a profiler for the run, `profiler.episode()` around each rollout, and `episode.finish(success=...)` at the evaluator's outcome | The four benchmark helpers, **13 or 14 lines each**. The other manipulation patches add 45 to 211 lines |
| A periodic controller | One `update(slot)` function for `profile_control()` | HOMIE and SONIC, **one new file of 79 lines**. Metatron, one of 90 lines |
| A platform | Hook 3: its NVML device ids, or the labels of its power rails on a Jetson board, in `ProfilerConfig` | H100, Jetson Thor and Jetson Orin are built in through `hardware_options()` |

The fastest start is to copy a complete example that runs as it is, [`examples/minimal_policy.py`](examples/minimal_policy.py) for a policy or a benchmark and [`examples/minimal_control.py`](examples/minimal_control.py) for a controller, and replace the stand-in with your own code. [integrations/README.md](integrations/README.md#adding-a-policy-or-a-benchmark) walks through each case, and the [contract](#measurement-contract) defines what each metric covers.

## Usage

### High-level policies

An episode wraps one rollout, and a stage wraps each policy call.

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

- **Setup.** The evaluator keeps its own reset, warm-up, termination and success criterion. Reset and warm-up stay outside the episode.
- **Timing.** Mark only actual inference calls. With an asynchronous backend, consume the ready action or wait on its completion event inside the stage. With RPC, time the request at the client and collect energy on the host that owns the policy device.
- **Output.** `summary.json` reports task latency and energy as means over successful episodes, the success rate over measured attempts, and P50 and P99 over completed requests. Task costs cover the active episode, including actions and waits. `traces.jsonl` holds the raw samples and timestamps.

### Whole-body control

`profile_control` releases one `update(slot)` function at a fixed rate and times every release.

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
- **Output.** The summary reports both times with the scheduled, completed and skipped counts, and `requests.csv` preserves every slot.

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

## Paper

<!-- PAPER-LINK 2 of 2. When the paper is public, replace the sentence below with the link and a BibTeX entry. -->
The paper that describes EmbodiedPerf and Policy Backbone is coming soon. This section will link to it and give a citation entry.

## License

[MIT](LICENSE)
