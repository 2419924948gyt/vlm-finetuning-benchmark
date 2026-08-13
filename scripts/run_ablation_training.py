from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one or more training commands from an ablation plan.")
    parser.add_argument("--plan", default="outputs/ablations/ablation_plan.json")
    parser.add_argument("--run-id", action="append", default=[], help="Run only this ablation id; repeatable.")
    args = parser.parse_args()

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    selected = set(args.run_id)
    runs = [run for run in plan["runs"] if not selected or run["run_id"] in selected]
    missing = selected - {run["run_id"] for run in runs}
    if missing:
        raise SystemExit(f"Unknown ablation run id(s): {', '.join(sorted(missing))}")
    for run in runs:
        print(f"Running ablation {run['run_id']} ({run['factor']}={run['value']})")
        subprocess.run(run["command"], check=True)


if __name__ == "__main__":
    main()
