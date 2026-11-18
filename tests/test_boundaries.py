import json
from types import SimpleNamespace

import pytest

from embodiedperf import Profiler, ProfilerConfig
from embodiedperf.hardware import ORIN_RAILS, hardware_options, window_energy
from embodiedperf.hf import _record, control
from embodiedperf.integrations import libero, robocasa, robotwin, simplerenv
from embodiedperf.replay import ReplayStep, replay_episode


def test_paired_capture_stops_sampler_on_worker_failure(tmp_path, monkeypatch):
    stopped = []

    def sampler(directory, *, pids, stop_event, **options):
        assert pids == [101, 202]
        (directory / "trace.bin").write_bytes(b"ready")
        assert stop_event.wait(5)
        stopped.append(True)
        return SimpleNamespace(stats={"stop_reason": "signal"})

    monkeypatch.setattr(_record, "sampler_binary", lambda: "sampler")
    monkeypatch.setattr(_record, "record_session", sampler)
    path = tmp_path / "shared"
    with pytest.raises(RuntimeError, match="worker failed"):
        with _record.record_workers(path, [101, 202]):
            assert (path / "trace.bin").read_bytes() == b"ready"
            raise RuntimeError("worker failed")
    assert stopped == [True]


def test_requests_and_success_populations(tmp_path):
    config = ProfilerConfig(
        output_dir=tmp_path,
        model="test",
        benchmark="test",
        cold_start_episodes=1,
        **hardware_options("cpu"),
    )
    with Profiler(config) as profiler:
        for index, success in enumerate((False, True, False)):
            with profiler.episode(
                str(index), metadata={"task_id": index % 2}
            ) as episode:
                with episode.stage("policy", kind="policy_inference"):
                    with episode.stage(
                        "websocket_policy_round_trip", kind="communication_wait"
                    ):
                        pass
                with pytest.raises(ValueError):
                    with episode.stage("incomplete", kind="policy_inference"):
                        raise ValueError("inference failed")
                episode.finish(success=success)
    traces = [json.loads(line) for line in profiler.trace_path.read_text().splitlines()]
    report = profiler.finalize()["data"]
    assert report["coverage"]["completed_requests"] == 2
    assert report["coverage"]["tasks"] == 2 and report["coverage"]["repetitions"] == 1
    assert report["success_rate"] == 0.5
    assert report["successful_task_mean_ms"] == traces[1]["duration_ms"]
    assert report["request_ms"]["p99"] >= report["request_ms"]["p50"]


def test_replay_uses_source_outcome_and_host_completion(tmp_path):
    config = ProfilerConfig(
        output_dir=tmp_path,
        model="test",
        benchmark="replay",
        metadata={"source_successes": 7, "source_attempts": 10},
        cold_start_episodes=0,
        **hardware_options("cpu"),
    )
    calls = []
    steps = [
        ReplayStep("a", 0, True, "next"),
        ReplayStep("b", 0, False),
        ReplayStep("c", 0, True),
    ]
    with Profiler(config) as profiler:
        replay_episode(
            profiler,
            "successful-source",
            steps,
            lambda obs: obs.upper(),
            wait_for_output=calls.append,
            after_action=calls.append,
        )
    report = profiler.finalize()["data"]
    assert calls == ["A", "next", "C"]
    assert report["success_rate"] == 0.7
    assert report["coverage"]["completed_requests"] == 2
    assert report["coverage"]["successful_episodes"] == 1


def test_periodic_response_includes_delay_and_skipped_releases(monkeypatch):
    clock = [0]
    fake = SimpleNamespace(
        perf_counter_ns=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + round(seconds * 1e9)),
    )
    monkeypatch.setattr(control, "time", fake)

    def wait_for_output(slot):
        # Three releases elapse during the first update.
        clock[0] += 65_000_000 if slot == 0 else 1_000_000

    result = control.run_periodic(
        lambda slot: slot, releases=5, hz=50, wait_for_output=wait_for_output
    )
    summary = result.summary()
    assert result.dispatch_ns.tolist() == [0, -1, -1, 65_000_000, 80_000_000]
    assert summary["completed"] == 3 and summary["skipped"] == 2
    assert summary["completed_deadline_misses"] == 1
    assert summary["response_ms"]["p50"] == 6 and summary["service_ms"]["p50"] == 1
    assert summary["end_ns"] == 100_000_000


def test_energy_window_and_hardware_domains():
    def sample(second):
        rails = {name: {"power_w": float(i + 1)} for i, name in enumerate(ORIN_RAILS)}
        rails.update({"VIN": {"power_w": 12.0}, "VDD_GPU": {"power_w": 5.0}})
        return {
            "timestamp_ns": second * 1_000_000_000,
            "jetson": {"rails": rails},
            "gpu": {"power_w": 20, "devices": [{"energy_counter_mj": second * 15000}]},
        }

    samples = [sample(0), sample(1), sample(2)]
    begin, end = 250_000_000, 1_750_000_000
    assert window_energy(samples, begin, end, ("VIN", "VDD_GPU"), ())["joules"] == 18
    assert window_energy(samples, begin, end, ORIN_RAILS, ())["joules"] == 9
    gpu = window_energy(samples, begin, end, (), (0,))
    assert gpu["joules"] == 22.5 and gpu["integrated_power_j"] == 30


@pytest.mark.parametrize(
    ("module", "identity"),
    [
        (libero, {"task_suite": "libero_spatial"}),
        (robotwin, {"task_name": "task"}),
        (robocasa, {"env_name": "task", "split": "target"}),
        (simplerenv, {"env_name": "task", "policy_setup": "google_robot"}),
    ],
)
def test_evaluator_factory_uses_native_boundaries(tmp_path, module, identity):
    with module.create_profiler(
        output_dir=tmp_path,
        model="test",
        policy_name="test",
        runtime_mode="test",
        eval_script="test.py",
        checkpoint="test",
        hardware="cpu",
        **identity,
    ) as profiler:
        with profiler.episode("test") as ep:
            ep.finish(success=True)
    assert profiler.finalize()["data"]["success_rate"] == 1
