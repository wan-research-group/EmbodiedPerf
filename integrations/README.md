# Evaluator hooks

Install EmbodiedPerf in the evaluator's Python environment. Apply each patch from the root of its listed repository with `git apply /path/to/patch`. The revisions below identify the patch bases. Use a fresh output directory for each profiling run.

## Manipulation

| Evaluator | Policy | Upstream revision | Patch |
| --- | --- | --- | --- |
| LIBERO-Spatial | π₀.₅ | [openpi 215abfb](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) | [π₀.₅](libero/pi05.patch) |
| LIBERO-Spatial | DM0.5 | [dexbotic-benchmark a950786](https://github.com/dexmal/dexbotic-benchmark/tree/a95078624bd6d6ba5922071a5dd347d0d604ee8c) | [DM0.5](libero/dm05.patch) |
| LIBERO-Spatial | Fast-WAM | [FastWAM 45d8e14](https://github.com/yuantianyuan01/FastWAM/tree/45d8e1458921d83f8ad6cf9ce993d371208dabd0) | [Fast-WAM](libero/fastwam.patch) |
| LIBERO-Spatial | TurboVLA | [TurboVLA 650a288](https://github.com/H-EmbodVis/TurboVLA/tree/650a288f829f549bea18e2173d3f51e77d3fbb74) | [TurboVLA](libero/turbovla.patch) |
| RoboTwin | π₀.₅ | [RoboTwin 0aeea2d](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4) | [π₀.₅ and rollout loop](robotwin/pi05.patch) |
| RoboTwin | DM0.5 | [dexbotic-benchmark a950786](https://github.com/dexmal/dexbotic-benchmark/tree/a95078624bd6d6ba5922071a5dd347d0d604ee8c) | [DM0.5](robotwin/dm05.patch) |
| RoboTwin | Fast-WAM | [FastWAM 45d8e14](https://github.com/yuantianyuan01/FastWAM/tree/45d8e1458921d83f8ad6cf9ce993d371208dabd0) | [Fast-WAM vendored evaluator](robotwin/fastwam.patch) |
| RoboTwin | TurboVLA | [TurboVLA 650a288](https://github.com/H-EmbodVis/TurboVLA/tree/650a288f829f549bea18e2173d3f51e77d3fbb74) and [RoboTwin 0aeea2d](https://github.com/RoboTwin-Platform/RoboTwin/tree/0aeea2d669c0f8516f4d5785f0aa33ba812c14b4) | [TurboVLA client](robotwin/turbovla.patch) and [shared rollout loop](robotwin/pi05.patch) |
| RoboCasa | π₀ | [openpi 5a6beda](https://github.com/robocasa-benchmark/openpi/tree/5a6beda9ff99da30b4e1b59320f6a32971d7c397) | [π₀](robocasa/pi0.patch) |
| RoboCasa | GR00T N1.5 | [Isaac-GR00T 9d7d7a9](https://github.com/robocasa-benchmark/Isaac-GR00T/tree/9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10) | [GR00T N1.5](robocasa/groot-n15.patch) |
| SimplerEnv | RT-1-X | [SimplerEnv 8a2d286](https://github.com/squarefk/SimplerEnv/tree/8a2d286c926c1371927caa7651a412b4cc331756) | [RT-1-X](simplerenv/rt1x.patch) |

The hooks use each evaluator's task outcome and time requests at dispatch. In the paper, the simulator supplies success rates. The standalone manipulation latency and energy matrix uses paced replay of successful trajectories. Use `embodiedperf.replay.replay_episode` with those trajectories for that measurement.

- **LIBERO π₀.₅ and TurboVLA**. Add `--embodiedperf` to the upstream LIBERO command and select `libero_spatial`. For π₀.₅ start the normal openpi server and set `--embodiedperf-checkpoint` to its checkpoint. For TurboVLA use `experiments/libero/evaluate.py` and the released chunk settings.
- **DM0.5**. Run the matching OpenDM LIBERO or RoboTwin2 checkpoint and point the dexbotic evaluator's `base_url` at the service. Set `embodiedperf: true`, `api_style: v1` and `embodiedperf_checkpoint` in its YAML. The LIBERO configuration uses `replan_step: 10`. The RoboTwin configuration uses `action_horizon: 50`, `action_mode: absolute` and head, left, right camera order. Launch `evaluation/run_libero_evaluation.py` or `evaluation/run_robotwin2_evaluation.py` with `--config`. [OpenDM deployment](https://github.com/dexmal/opendm/tree/e41e501bb82e9c3cb8138c0fb4687faa5f98c690/docs/en)
- **RoboTwin TurboVLA**. Apply the client patch in TurboVLA. In the RoboTwin checkout used by `ROBOTWIN_PATH`, install the shared rollout hooks once. A checkout with the π₀.₅ patch already has both hooks. For a clean checkout use the command below. Then prefix the normal TurboVLA RoboTwin evaluation command with `EMBODIEDPERF=1`. The client times each fresh chunk through selection of the host action, including temporal ensembling.

```sh
git -C "$ROBOTWIN_PATH" apply /absolute/path/to/integrations/robotwin/pi05.patch
```

For a policy server on the evaluator host, select the physical policy GPU for energy accounting. The LIBERO π₀.₅ and TurboVLA hooks accept `--embodiedperf-gpu-id`, dexbotic accepts `embodiedperf_gpu_id` in its YAML, and the shared RoboTwin hook accepts the `embodiedperf_gpu_ids` list in its deployment YAML. For a server on another host, the client records round-trip latency and its local sampler measures the client host. Collect policy energy on the server.

## Standalone whole-body control

| Policy | Patch base | Replay entry point added by the patch |
| --- | --- | --- |
| HOMIE balance/walk, SONIC v1.1 encoder + decoder or decoder alone | [GR00T-WholeBodyControl 1e1ec4f](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda) | `gear_sonic_deploy/scripts/profile_wbc_replay.py` · [HOMIE and SONIC](wbc/homie-sonic.patch) |
| Metatron v1 prior | [ProtoMotions ebb656b](https://github.com/NVlabs/ProtoMotions/tree/ebb656bd773763103c4d951e395c2cc06da86198) | `python -m deployment.profile_metatron_replay` · [Metatron](wbc/metatron.patch) |

Run from the patched checkout with the policy's recorded inputs and weights. These entry points warm the model, then schedule 5,000 releases at 50 Hz by default. Each writes `requests.csv` and `summary.json` with release, dispatch, host completion and skipped-slot counts. Pass `--device cpu` or `--device cuda` for placement.

```sh
python gear_sonic_deploy/scripts/profile_wbc_replay.py --inputs replay_inputs.npz --output run/homie \
    --device cpu homie --balance balance.onnx --walk walk.onnx
python gear_sonic_deploy/scripts/profile_wbc_replay.py --inputs cup_shelf_r0_feedback.npz --output run/sonic \
    --device cuda sonic-full --encoder model_encoder.onnx --decoder model_decoder.onnx
python -m deployment.profile_metatron_replay --checkpoint data/pretrained_models/metatron/G1/inference_last.ckpt \
    --inputs inputs.json.gz --output run/metatron --device cuda
```

HOMIE reads `observations[N,1,516]` and the recorded `model_ids[N]` (0 for balance, 1 for walk). Full SONIC reads paired `encoder[N,1751]` and `decoder_tail[N,930]` arrays. For prepared decoder inputs, use `sonic-decoder --decoder model_decoder.onnx` with an NPZ containing `decoder[N,994]`. Native Metatron reads the recorded JSON list keyed by the actor's input names. Its ONNX mode takes `--onnx`, an NPZ keyed by graph input names with a leading frame axis, and `--action-output` if the graph's action output has a different name from `actions`.

## Adding a policy or a benchmark

A workload that is not listed above needs the same hooks as the listed ones. [`examples/minimal_policy.py`](../examples/minimal_policy.py) and [`examples/minimal_control.py`](../examples/minimal_control.py) run each pattern end to end with a stand-in policy.

### A policy on a benchmark that is already hooked

The benchmark's patch already opens each episode and reports its outcome. Wrap the policy's inference call in one request stage, and end the stage when the actions are on the CPU.

```python
with episode.stage("my-policy", kind="policy_inference"):
    actions = policy.infer(observation)["actions"]
```

The [TurboVLA client patch](robotwin/turbovla.patch) for RoboTwin is this change. It adds 17 lines and reads the episode that the shared rollout hook stores on the task environment.

- Mark a call only when it runs inference. A step that reuses a cached action chunk is not a request.
- For an asynchronous backend, wait for the output inside the stage. For RPC, time the request at the client.
- Leave the policy's own preprocessing, action post-processing and observation history as upstream has them.

### A benchmark or an evaluator

Create one profiler for the run, open one episode per rollout, and report the evaluator's own outcome.

```python
from embodiedperf.integrations import evaluator_profiler

profiler = evaluator_profiler("MyBenchmark", {"task_suite": suite, "policy_name": name},
                              output_dir=save_dir, model=name, checkpoint=checkpoint)
for trial in trials:
    observation = env.reset()                      # reset and warm-up stay outside
    with profiler.episode(trial.name, metadata={"task_id": trial.task}) as episode:
        success = rollout(env, policy, observation, episode)
        episode.finish(success=bool(success))      # every attempt, failed ones included
report = profiler.finalize()
```

`evaluator_profiler` selects the energy scope with `hardware="auto"` and writes under `save_dir/embodiedperf`. The helpers in `embodiedperf.integrations` for LIBERO, RoboTwin, RoboCasa and SimplerEnv are 13 or 14 lines each and only name the benchmark and its identity fields. Pass the episode to the code that calls the policy, as the [RoboTwin rollout patch](robotwin/pi05.patch) does through the task environment.

- Keep the tasks, the episodes, the success criterion and the action timing of the upstream evaluator.
- Give each episode a `task_id` in its metadata so the summary can count tasks.
- Use a fresh output directory for each run.

### Task latency and energy on the target hardware

Record the successful episodes of the simulation run, then replay them with `embodiedperf.replay.replay_episode`. One `ReplayStep` holds the observation before an action, the physical duration of that action, and whether a policy call was dispatched before it. Put `source_successes` and `source_attempts` in the profiler's metadata so the summary reports the success rate of the simulation run.

### A periodic controller

Load and warm the controller, then pass one update function to `profile_control`.

```python
from embodiedperf.hf import profile_control

def update(slot):
    return controller.infer(inputs[slot % len(inputs)])   # output on the CPU

summary = profile_control("run/my-controller", update, model="my-controller", releases=5000, hz=50)
```

The [HOMIE and SONIC entry point](wbc/homie-sonic.patch) and the [Metatron entry point](wbc/metatron.patch) are this pattern with argument parsing and input loading. For co-execution, run `run_periodic` in each policy process and hold `record_workers` in the launcher, as the top-level README shows.
