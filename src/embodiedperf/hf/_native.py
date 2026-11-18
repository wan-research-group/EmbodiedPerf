"""Locate or build the native ``hf_sampler`` binary.

The C source ships inside the package (``embodiedperf/hf/native``); the
binary is compiled on first use into a per-source-hash cache directory so a
package upgrade or source edit transparently rebuilds. ``EMBODIEDPERF_HF_BIN``
overrides the binary path entirely (useful on targets with a prebuilt
binary or without a compiler).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path


class NativeBuildError(RuntimeError):
    pass


def source_path() -> Path:
    return Path(__file__).resolve().parent / "native" / "hf_sampler.c"


def _cache_root() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "embodiedperf" / "hf"


def sampler_binary(*, rebuild: bool = False) -> Path:
    """Return a runnable hf_sampler path, building it if needed."""
    override = os.environ.get("EMBODIEDPERF_HF_BIN")
    if override:
        path = Path(override)
        if not path.is_file() or not os.access(path, os.X_OK):
            raise NativeBuildError(
                f"EMBODIEDPERF_HF_BIN={override} is not an executable file"
            )
        return path

    src = source_path()
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    out_dir = _cache_root() / digest
    binary = out_dir / "hf_sampler"
    if binary.is_file() and os.access(binary, os.X_OK) and not rebuild:
        return binary

    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        raise NativeBuildError(
            "no C compiler found (cc/gcc); install one (on Jetson: apt install "
            "build-essential), build src/embodiedperf/hf/native/hf_sampler.c "
            "manually, and point EMBODIEDPERF_HF_BIN at the binary"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir) as build_dir:
        tmp = Path(build_dir) / "hf_sampler"
        cmd = [
            compiler,
            "-O2",
            "-Wall",
            "-Wextra",
            "-std=c11",
            "-o",
            str(tmp),
            str(src),
            "-lpthread",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise NativeBuildError(
                f"building hf_sampler failed ({' '.join(cmd)}):\n{result.stderr}"
            )
        tmp.replace(binary)
    return binary
