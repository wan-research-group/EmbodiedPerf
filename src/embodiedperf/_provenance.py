"""One-shot run provenance for cross-machine comparison."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform as platform_module
import re
from typing import Any

import psutil


SYSTEM_FINGERPRINT_SCHEMA = "embodiedperf.system_fingerprint.v1"
_CGROUP_ROOT = Path("/sys/fs/cgroup")
_CPU_ROOT = Path("/sys/devices/system/cpu")
_NODE_ROOT = Path("/sys/devices/system/node")


def _text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _read(path: Path, unavailable: list[str], label: str) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        unavailable.append(label)
        return None


def _active_choice(value: str | None) -> str | None:
    if value is None:
        return None
    match = re.search(r"\[([^\]]+)\]", value)
    return match.group(1) if match else None


def _cpu_list_count(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    intervals: list[tuple[int, int]] = []
    try:
        for part in value.split(","):
            bounds = part.strip().split("-", 1)
            start = int(bounds[0])
            end = int(bounds[-1])
            if start < 0 or end < start:
                return None
            intervals.append((start, end))
    except (IndexError, ValueError):
        return None
    if not intervals:
        return None
    intervals.sort()
    total = 0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end + 1:
            current_end = max(current_end, end)
            continue
        total += current_end - current_start + 1
        current_start, current_end = start, end
    return total + current_end - current_start + 1


def _proc_status_lists(unavailable: list[str]) -> dict[str, str | None]:
    status = _read(Path("/proc/self/status"), unavailable, "numa.proc_status")
    result = {"cpus_allowed_list": None, "mems_allowed_list": None}
    if status is None:
        return result
    for line in status.splitlines():
        key, _, value = line.partition(":")
        if key == "Cpus_allowed_list":
            result["cpus_allowed_list"] = value.strip()
        elif key == "Mems_allowed_list":
            result["mems_allowed_list"] = value.strip()
    return result


def _cpu_model(unavailable: list[str]) -> str | None:
    cpuinfo = _read(Path("/proc/cpuinfo"), unavailable, "cpu.model")
    if cpuinfo is None:
        return None
    for wanted in ("model name", "Hardware", "Processor"):
        for line in cpuinfo.splitlines():
            key, _, value = line.partition(":")
            if key.strip() == wanted and value.strip():
                return value.strip()
    unavailable.append("cpu.model")
    return None


def _cpu_fingerprint(unavailable: list[str]) -> dict[str, Any]:
    logical = psutil.cpu_count(logical=True)
    physical = psutil.cpu_count(logical=False)
    smt_raw = _read(_CPU_ROOT / "smt/active", unavailable, "cpu.smt_active")
    if smt_raw in {"0", "1"}:
        smt_active: bool | None = smt_raw == "1"
        smt_source = "sysfs"
    elif logical is not None and physical is not None:
        smt_active = logical > physical
        smt_source = "logical_vs_physical_inference"
    else:
        smt_active = None
        smt_source = "unavailable"

    governors: set[str] = set()
    governor_paths = sorted(_CPU_ROOT.glob("cpu[0-9]*/cpufreq/scaling_governor"))
    for path in governor_paths:
        try:
            value = path.read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            continue
        if value:
            governors.add(value)
    if not governor_paths or not governors:
        unavailable.append("cpu.governors")

    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = []
        unavailable.append("cpu.process_affinity")
    return {
        "model": _cpu_model(unavailable),
        "architecture": platform_module.machine(),
        "logical_count": logical,
        "physical_core_count": physical,
        "process_affinity_cpus": affinity,
        "process_affinity_count": len(affinity) if affinity else None,
        "smt": {"active": smt_active, "source": smt_source},
        "governors": sorted(governors),
    }


def _memory_fingerprint(unavailable: list[str]) -> dict[str, Any]:
    enabled = _read(
        Path("/sys/kernel/mm/transparent_hugepage/enabled"),
        unavailable,
        "memory.transparent_hugepage.enabled",
    )
    defrag = _read(
        Path("/sys/kernel/mm/transparent_hugepage/defrag"),
        unavailable,
        "memory.transparent_hugepage.defrag",
    )
    try:
        total_bytes: int | None = int(psutil.virtual_memory().total)
    except Exception:
        total_bytes = None
        unavailable.append("memory.total_bytes")
    try:
        page_size: int | None = int(os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError):
        page_size = None
        unavailable.append("memory.page_size_bytes")
    return {
        "total_bytes": total_bytes,
        "page_size_bytes": page_size,
        "transparent_hugepage": {
            "enabled": _active_choice(enabled),
            "enabled_raw": enabled,
            "defrag": _active_choice(defrag),
            "defrag_raw": defrag,
        },
    }


def _numa_fingerprint(unavailable: list[str]) -> dict[str, Any]:
    online = _read(_NODE_ROOT / "online", unavailable, "numa.online_nodes")
    status = _proc_status_lists(unavailable)
    nodes = sorted(
        int(path.name[4:])
        for path in _NODE_ROOT.glob("node[0-9]*")
        if path.name[4:].isdigit()
    )
    if not nodes:
        unavailable.append("numa.nodes")
    return {
        "online_nodes": online,
        "node_ids": nodes,
        "node_count": len(nodes) if nodes else None,
        **status,
    }


def _limit(value: str | None) -> dict[str, Any]:
    if value is None:
        return {"raw": None, "unlimited": None, "bytes": None}
    if value == "max":
        return {"raw": value, "unlimited": True, "bytes": None}
    try:
        parsed = int(value)
    except ValueError:
        parsed = None
    return {"raw": value, "unlimited": False, "bytes": parsed}


def _cgroup_fingerprint(unavailable: list[str]) -> dict[str, Any]:
    membership = _read(Path("/proc/self/cgroup"), unavailable, "cgroup.membership")
    if membership is None:
        return {"version": None, "membership": None, "limits": {}}
    v2_path = None
    v1_controllers: dict[str, str] = {}
    for line in membership.splitlines():
        hierarchy, controllers, path = (line.split(":", 2) + ["", ""])[:3]
        if hierarchy == "0" and not controllers:
            v2_path = path
        elif controllers:
            for controller in controllers.split(","):
                v1_controllers[controller] = path
    if v2_path is None:
        unavailable.append("cgroup.v1_limits")
        return {
            "version": 1,
            "membership": v1_controllers,
            "limits": {},
        }

    root = _CGROUP_ROOT.resolve()
    path = (_CGROUP_ROOT / v2_path.lstrip("/")).resolve()
    try:
        path.relative_to(root)
    except ValueError:
        unavailable.append("cgroup.path_outside_root")
        return {"version": 2, "membership": v2_path, "limits": {}}

    values = {
        name: _read(path / name, unavailable, f"cgroup.{name}")
        for name in (
            "cpu.max",
            "cpuset.cpus.effective",
            "cpuset.mems.effective",
            "memory.max",
            "memory.high",
            "pids.max",
        )
    }
    cpu_max = values["cpu.max"]
    quota_cores = None
    if cpu_max is not None:
        parts = cpu_max.split()
        if len(parts) == 2 and parts[0] != "max":
            try:
                quota, period = int(parts[0]), int(parts[1])
                quota_cores = quota / period if quota >= 0 and period > 0 else None
            except ValueError:
                unavailable.append("cgroup.cpu.max_parse")
    return {
        "version": 2,
        "membership": v2_path,
        "limits": {
            "cpu_max_raw": cpu_max,
            "cpu_quota_cores": quota_cores,
            "cpuset_cpus": values["cpuset.cpus.effective"],
            "cpuset_cpu_count": _cpu_list_count(values["cpuset.cpus.effective"]),
            "cpuset_mems": values["cpuset.mems.effective"],
            "memory_max": _limit(values["memory.max"]),
            "memory_high": _limit(values["memory.high"]),
            "pids_max_raw": values["pids.max"],
        },
    }


def _slurm_fingerprint() -> dict[str, str]:
    names = (
        "SLURM_JOB_ID",
        "SLURM_STEP_ID",
        "SLURM_JOB_NUM_NODES",
        "SLURM_CPUS_PER_TASK",
        "SLURM_JOB_CPUS_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_MEM_PER_NODE",
        "SLURM_CPU_BIND",
        "SLURM_CPU_BIND_LIST",
        "SLURM_JOB_GPUS",
        "SLURM_STEP_GPUS",
        "SLURM_GPUS_ON_NODE",
    )
    return {name: os.environ[name] for name in names if os.environ.get(name)}


def _decode_cuda_version(value: int) -> str:
    return f"{value // 1000}.{(value % 1000) // 10}"


def _feature_name(value: object, module: Any) -> str | None:
    if value == getattr(module, "NVML_FEATURE_ENABLED", 1):
        return "enabled"
    if value == getattr(module, "NVML_FEATURE_DISABLED", 0):
        return "disabled"
    return None


def _compute_mode_name(value: object, module: Any) -> str:
    names = {
        getattr(module, "NVML_COMPUTEMODE_DEFAULT", 0): "default",
        getattr(module, "NVML_COMPUTEMODE_EXCLUSIVE_THREAD", 1): "exclusive_thread",
        getattr(module, "NVML_COMPUTEMODE_PROHIBITED", 2): "prohibited",
        getattr(module, "NVML_COMPUTEMODE_EXCLUSIVE_PROCESS", 3): "exclusive_process",
    }
    return names.get(value, f"unknown:{value}")


def _nvml_value(
    function: Any,
    *args: object,
    unavailable: list[str],
    label: str,
) -> Any | None:
    try:
        return function(*args)
    except Exception:
        unavailable.append(label)
        return None


def _nvml_named_value(
    module: Any,
    function_names: tuple[str, ...],
    *args: object,
    unavailable: list[str],
    label: str,
) -> Any | None:
    for name in function_names:
        function = getattr(module, name, None)
        if not callable(function):
            continue
        try:
            return function(*args)
        except Exception:
            continue
    unavailable.append(label)
    return None


def _pci_numa_node(
    bus_id: str | None, unavailable: list[str], gpu_id: int
) -> int | None:
    if not bus_id:
        return None
    parts = bus_id.split(":", 1)
    normalized = f"{parts[0][-4:]}:{parts[1]}" if len(parts) == 2 else bus_id
    value = _read(
        Path("/sys/bus/pci/devices") / normalized / "numa_node",
        unavailable,
        f"gpu[{gpu_id}].pci.numa_node",
    )
    try:
        parsed = int(value) if value is not None else None
    except ValueError:
        return None
    return parsed if parsed is not None and parsed >= 0 else None


def _gpu_fingerprint(
    gpu_ids: tuple[int, ...], platform: str, unavailable: list[str]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "platform_backend": platform,
        "selected_physical_gpu_ids": list(gpu_ids),
        "driver_version": None,
        "nvml_version": None,
        "driver_supported_cuda_version": None,
        "devices": [],
    }
    if not gpu_ids:
        return result
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
    except Exception:
        unavailable.append("gpu.nvml_init")
        return result
    try:
        driver = _nvml_value(
            pynvml.nvmlSystemGetDriverVersion,
            unavailable=unavailable,
            label="gpu.driver_version",
        )
        nvml_version = _nvml_value(
            pynvml.nvmlSystemGetNVMLVersion,
            unavailable=unavailable,
            label="gpu.nvml_version",
        )
        cuda_version = _nvml_named_value(
            pynvml,
            ("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"),
            unavailable=unavailable,
            label="gpu.driver_supported_cuda_version",
        )
        result["driver_version"] = _text(driver) if driver is not None else None
        result["nvml_version"] = (
            _text(nvml_version) if nvml_version is not None else None
        )
        result["driver_supported_cuda_version"] = (
            _decode_cuda_version(int(cuda_version))
            if cuda_version is not None
            else None
        )

        devices: list[dict[str, Any]] = []
        for gpu_id in gpu_ids:
            handle = _nvml_value(
                pynvml.nvmlDeviceGetHandleByIndex,
                gpu_id,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].handle",
            )
            if handle is None:
                continue
            name = _nvml_value(
                pynvml.nvmlDeviceGetName,
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].name",
            )
            uuid = _nvml_value(
                pynvml.nvmlDeviceGetUUID,
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].uuid",
            )
            pci_info = _nvml_value(
                pynvml.nvmlDeviceGetPciInfo,
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].pci.info",
            )
            bus_id_value = getattr(pci_info, "busId", None)
            bus_id = _text(bus_id_value) if bus_id_value is not None else None
            persistence = _nvml_value(
                pynvml.nvmlDeviceGetPersistenceMode,
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].persistence_mode",
            )
            ecc = _nvml_value(
                pynvml.nvmlDeviceGetEccMode,
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].ecc_mode",
            )
            compute_mode = _nvml_value(
                pynvml.nvmlDeviceGetComputeMode,
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].compute_mode",
            )
            mig = _nvml_named_value(
                pynvml,
                ("nvmlDeviceGetMigMode",),
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].mig_mode",
            )
            mps = _nvml_named_value(
                pynvml,
                (
                    "nvmlDeviceGetMPSComputeRunningProcesses_v3",
                    "nvmlDeviceGetMPSComputeRunningProcesses_v2",
                    "nvmlDeviceGetMPSComputeRunningProcesses",
                ),
                handle,
                unavailable=unavailable,
                label=f"gpu[{gpu_id}].mps_clients",
            )
            devices.append(
                {
                    "physical_gpu_id": gpu_id,
                    "name": _text(name) if name is not None else None,
                    "uuid": _text(uuid) if uuid is not None else None,
                    "persistence_mode": _feature_name(persistence, pynvml),
                    "ecc": {
                        "current": _feature_name(ecc[0], pynvml) if ecc else None,
                        "pending": _feature_name(ecc[1], pynvml) if ecc else None,
                    },
                    "compute_mode": (
                        _compute_mode_name(compute_mode, pynvml)
                        if compute_mode is not None
                        else None
                    ),
                    "mig": {
                        "current": _feature_name(mig[0], pynvml) if mig else None,
                        "pending": _feature_name(mig[1], pynvml) if mig else None,
                    },
                    "mps": {
                        "running_client_process_count": len(mps)
                        if mps is not None
                        else None,
                        "pipe_directory_env": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
                        "scope": "running_clients_not_daemon_enablement",
                    },
                    "pci": {
                        "bus_id": bus_id,
                        "numa_node": _pci_numa_node(bus_id, unavailable, gpu_id),
                        "current_link_generation": _nvml_named_value(
                            pynvml,
                            ("nvmlDeviceGetCurrPcieLinkGeneration",),
                            handle,
                            unavailable=unavailable,
                            label=f"gpu[{gpu_id}].pci.current_link_generation",
                        ),
                        "max_link_generation": _nvml_named_value(
                            pynvml,
                            ("nvmlDeviceGetMaxPcieLinkGeneration",),
                            handle,
                            unavailable=unavailable,
                            label=f"gpu[{gpu_id}].pci.max_link_generation",
                        ),
                        "current_link_width": _nvml_named_value(
                            pynvml,
                            ("nvmlDeviceGetCurrPcieLinkWidth",),
                            handle,
                            unavailable=unavailable,
                            label=f"gpu[{gpu_id}].pci.current_link_width",
                        ),
                        "max_link_width": _nvml_named_value(
                            pynvml,
                            ("nvmlDeviceGetMaxPcieLinkWidth",),
                            handle,
                            unavailable=unavailable,
                            label=f"gpu[{gpu_id}].pci.max_link_width",
                        ),
                    },
                }
            )
        result["devices"] = devices
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            unavailable.append("gpu.nvml_shutdown")
    return result


def _os_fingerprint() -> dict[str, Any]:
    try:
        distro = platform_module.freedesktop_os_release()
    except (AttributeError, OSError):
        distro = {}
    return {
        "system": platform_module.system(),
        "kernel_release": platform_module.release(),
        "kernel_version": platform_module.version(),
        "machine": platform_module.machine(),
        "distribution": {
            key: distro.get(key)
            for key in ("ID", "VERSION_ID", "PRETTY_NAME")
            if distro.get(key)
        },
    }


def _digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _tegra_fingerprint(unavailable: list[str]) -> dict[str, Any]:
    """Tegra identity and power-mode state; results are meaningless without it."""

    model = _read(
        Path("/proc/device-tree/model"), unavailable, "tegra.device_tree_model"
    )
    return {
        "l4t_release": _read(
            Path("/etc/nv_tegra_release"), unavailable, "tegra.l4t_release"
        ),
        "device_tree_model": None if model is None else model.rstrip("\x00"),
        "nvpmodel_status": _read(
            Path("/var/lib/nvpmodel/status"), unavailable, "tegra.nvpmodel_status"
        ),
    }


def collect_system_fingerprint(
    gpu_ids: tuple[int, ...], *, platform: str
) -> dict[str, Any]:
    """Collect stable run provenance once; unavailable fields remain explicit."""

    unavailable: list[str] = []
    payload: dict[str, Any] = {
        "schema": SYSTEM_FINGERPRINT_SCHEMA,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": _os_fingerprint(),
        "cpu": _cpu_fingerprint(unavailable),
        "memory": _memory_fingerprint(unavailable),
        "numa": _numa_fingerprint(unavailable),
        "cgroup": _cgroup_fingerprint(unavailable),
        "slurm": _slurm_fingerprint(),
        "gpu": _gpu_fingerprint(gpu_ids, platform, unavailable),
        "tegra": _tegra_fingerprint(unavailable) if platform == "jetson" else None,
        "unavailable": sorted(set(unavailable)),
    }
    payload["content_sha256"] = _digest(payload)
    return payload


__all__ = ["SYSTEM_FINGERPRINT_SCHEMA", "collect_system_fingerprint"]
