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

The efficiency of an embodied AI policy is usually reported as the latency of one inference call. A robot task costs more than that call. The robot also spends time executing actions, simulator wall clock is not robot time, and a controller that shares its GPU with a larger policy waits in ways that no standalone test shows.

**EmbodiedPerf** is a benchmark suite for the efficiency of embodied AI policies. One measurement contract reports request latency, task latency and task energy together with the task outcome. It covers manipulation policies, whole-body controllers, and both running together on one GPU, on H100, Jetson Thor and Jetson Orin. **Policy Backbone** is a runtime built on what the benchmark shows. It coordinates a high-level policy and a controller on a shared GPU, and lowers the controller's P99 response time by up to 5.8×.

This repository holds the profiling SDK, the evaluator hooks, runnable examples, and the core of the Policy Backbone runtime.

## Why EmbodiedPerf

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/why-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/why-light.svg">
    <img alt="Four results. One contract: the same π₀.₅ runs on RoboTwin give 5.57 kJ per task as a mean over successful episodes and 27.94 kJ when all attempts are divided by successes. Sim-for-real replay: TurboVLA takes 4.59× as long as Fast-WAM by simulator wall clock and about 6% less by replay. Low overhead: the sampler changes the median control response time by 1.6% and uses 4.0–4.9% of one CPU core. Interference-aware: SONIC next to a high-level policy on Jetson Thor has a 2.79 ms median and a 21.9 ms P99 control response time." src="assets/why-light.svg" width="100%">
  </picture>
</p>

- **One measurement contract.** It fixes what a request, a task and an energy window are, how results are aggregated, and what a run may change. Results from different policies, runtimes and platforms can then be compared. [The contract](#measurement-contract)
- **Sim-for-real replay.** Observations recorded in simulation are replayed through the policy on the target hardware, and each call is followed by a wait that lasts the physical duration of the executed actions. Task latency and energy then count inference and action time, and leave out simulation and rendering. [How it maps](#sim-for-real-replay)
- **Low overhead.** Request timing is a pair of timestamps taken in the evaluator process. Resource sampling runs in a separate process, and a native sampler covers control workloads at 1 kHz.
- **Interference-aware.** Periodic control is timed from each scheduled release, alone or next to a high-level policy, so the time a controller waits for a shared GPU is counted. Late and skipped releases are reported.
- **Built to extend.** A policy on a benchmark that is already hooked needs one wrapped inference call, and a new benchmark needs three hooks around its rollout loop. [Add a workload](#add-your-own-policy-or-benchmark)

## Policy Backbone

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/backbone-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/backbone-light.svg">
    <img alt="Before: a control update waits for a time slice, runs its encoder, returns to the host, waits again and runs its decoder. After, with Policy Backbone: the update waits only for the running kernel, then runs encoder and decoder back to back." src="assets/backbone-light.svg" width="100%">
  </picture>
</p>

Policy Backbone runs one periodic control update as a compiled plan on a shared GPU. Control priority in one execution domain removes the time-slice wait, and a single submission removes the host round trip between encoder and decoder. The timelines above are schematic.

With Policy Backbone, a controller that shares the GPU with a high-level policy responds faster at the tail on every tested policy pair.

| Platform | Control P99 response time |
| --- | --- |
| Jetson Thor | 5.0× to 5.8× lower |
| H100 | 1.4× to 3.0× lower |
| Jetson Orin | 1.5× to 2.8× lower |

The baseline is uncoordinated co-execution of the same policies on the same backends.

[`policy_backbone/`](policy_backbone/README.md) holds the backend-independent part of the runtime, the plan compiler and the native executor. It is built separately from the Python package. Adapters for specific policies are not part of this repository.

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

The contract also says what a result may change. A result keeps the first column fixed, declares its choices in the second, and does none of the third.

| Fixed | Free, and declared | Not allowed |
| --- | --- | --- |
| Tasks and episodes | Runtime and compilation mode | Changing a task, its success criterion or its action timing |
| Replayed observations | CPU or GPU placement | Dropping failed episodes from the success rate |
| Policy weights | Clock and power settings | Omitting skipped or late control requests |
| Action durations and control period | Co-execution scheduling | |

An optimization that changes a policy's inference configuration, such as its denoising steps or its executed horizon, is reported with its own success rate.

The energy scope depends on the platform.

| Platform | Energy scope |
| --- | --- |
| H100 | NVML counter differences on the selected physical policy GPU. `gpu_ids` selects the device independently of the simulator. |
| Jetson Thor | The VIN board input. |
| Jetson Orin | Module energy, the sum of VDD_GPU_SOC, VDD_CPU_CV and VIN_SYS_5V0. |

`hardware_options("auto")` reads the Jetson board model.

## Sim-for-real replay

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/simreal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/simreal-light.svg">
    <img alt="Top: a simulation run, where policy calls alternate with simulator steps and the evaluator decides success. Three things carry over: the observations are replayed into the same policy, the executed actions set the wait after each call, and the success rate is reported from the simulation run. Bottom: the replay on the target hardware, where each call is followed by a wait that lasts the physical duration of the executed actions. Task latency and task energy span the calls and the waits." src="assets/simreal-light.svg" width="100%">
  </picture>
</p>

The same hooks measure a workload in three execution modes.

| Mode | What runs | What it gives |
| --- | --- | --- |
| Simulation | The policy and the simulator loop, on the wall clock | Success rates, and the cost of simulated evaluation |
| Sim-for-real replay | Recorded observations through the policy on the target hardware, paced by physical action durations and the control period | Task latency and task energy on the robot's time base, without a robot |
| Real robot | The policy inside the robot's own feedback loop | Task latency, energy and success on the robot |

`replay_episode` runs the real policy on preloaded successful trajectories. Each recorded action has a physical duration and a dispatch flag. The first dispatch starts the task and the last action ends it. Supply `source_successes` and `source_attempts` in the profiler's run metadata to report the original simulation success rate.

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

A workload outside the coverage table needs the three hooks above. The policy and the evaluator keep their own code paths, and the existing integrations show how much there is to write.

| To add | Write | Existing example |
| --- | --- | --- |
| A policy, on a benchmark that is already hooked | One `episode.stage(..., kind="policy_inference")` around the inference call | TurboVLA on RoboTwin, a patch with 17 added lines |
| A benchmark or an evaluator | A profiler for the run, `profiler.episode()` around each rollout, and `episode.finish(success=...)` at the evaluator's outcome | The four benchmark helpers are 13 or 14 lines each, and the other manipulation patches add 45 to 211 lines |
| A periodic controller | One `update(slot)` function for `profile_control()` | The HOMIE and SONIC entry point is one new file of 79 lines, and the Metatron one is 90 lines |
| A platform | The labels of its power rails on a Jetson board, or its NVML device ids, in `ProfilerConfig` | H100, Jetson Thor and Jetson Orin through `hardware_options()` |

[`examples/minimal_policy.py`](examples/minimal_policy.py) and [`examples/minimal_control.py`](examples/minimal_control.py) are complete templates for the first three rows. [integrations/README.md](integrations/README.md#adding-a-policy-or-a-benchmark) walks through each case, and the [contract](#measurement-contract) lists what an integration has to keep fixed.

## Usage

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

### Entry points

| Component | Entry point |
| --- | --- |
| High-level profiling | `Profiler`, `ProfilerConfig`, `episode.stage()`, `episode.finish()` |
| Paced observation replay | `embodiedperf.replay.ReplayStep`, `replay_episode()` |
| Periodic whole-body control | `embodiedperf.hf.profile_control()`, `run_periodic()`, `TickMarks` |
| Co-execution | `run_periodic()` in each policy process, `embodiedperf.hf.record_workers()` in the launcher |
| Hardware selection | `embodiedperf.hardware.hardware_options()` |
| Policy and benchmark adapters | `embodiedperf.integrations` and [evaluator patches](integrations/README.md) |
| Policy Backbone runtime | [`policy_backbone/`](policy_backbone/README.md): plan compiler and native executor, built separately from the Python package |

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
