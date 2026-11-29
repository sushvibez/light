#!/usr/bin/env python3
"""Cold-process image benchmark matrix; requires local checkpoints and light.

Records failures as failures, includes load time in wall_s, and never fills
missing measurements with paper timings or estimates. Peak RAM/quality are
separate assessments. Example configuration: docs/design/jeveration.md.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix", type=Path, help="JSON list of {name, args: [light arguments]}")
    ap.add_argument("--light", default="light")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--out", type=Path, default=Path("scratch/jeveration-bench.json"))
    args = ap.parse_args()
    if args.runs < 1 or args.timeout <= 0:
        ap.error("runs and timeout must be positive")
    rows = []
    for case in json.loads(args.matrix.read_text()):
        for run in range(args.runs):
            cmd = [args.light, *case["args"]]
            start = time.perf_counter()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                row = dict(name=case["name"], run=run, args=case["args"],
                           wall_s=time.perf_counter() - start, exit_code=p.returncode,
                           stdout=p.stdout, stderr=p.stderr)
            except subprocess.TimeoutExpired:
                row = dict(name=case["name"], run=run, wall_s=time.perf_counter() - start,
                           exit_code=None, error="timeout")
            rows.append(row)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rows, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
