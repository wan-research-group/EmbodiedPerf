#!/usr/bin/env python3
"""A complete periodic-control run with a stand-in controller.

    python examples/minimal_control.py --output run/minimal-control

No controller weights or GPU are needed. To measure a real controller, replace
update() with its inference call on recorded inputs.
"""

from __future__ import annotations

import argparse
import json
import time

from embodiedperf.hf import profile_control


def update(slot):
    """One control update: 2 ms, except every 100th, which overruns two 20 ms periods."""
    time.sleep(0.045 if slot % 100 == 50 else 0.002)
    return slot


def main():
    parser = argparse.ArgumentParser(description="EmbodiedPerf run with a stand-in controller.")
    parser.add_argument("--output", default="run/minimal-control", help="output directory, which must be empty")
    parser.add_argument("--releases", type=int, default=250)
    parser.add_argument("--hz", type=float, default=50)
    parser.add_argument("--hardware", default="cpu", choices=("cpu", "auto", "h100", "thor", "orin"),
                        help="cpu records timing only; the others add that platform's energy scope")
    args = parser.parse_args()

    summary = profile_control(args.output, update, model="stand-in", releases=args.releases,
                              hz=args.hz, hardware=args.hardware)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
