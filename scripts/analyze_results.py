#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentdoctor.adapters import extract_simulations, normalize_trajectory
from agentdoctor.diagnose import diagnose_trajectory
from agentdoctor.repair import build_repair_plan
from agentdoctor.reporting import report_dict


def load_json_files(path: Path):
    if path.is_file():
        return [path]
    files = sorted(path.rglob("results.json"))
    if not files:
        files = sorted(path.glob("*.json"))
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="results.json or directory")
    p.add_argument("--output", required=True)
    p.add_argument("--failed-only", action="store_true")
    args = p.parse_args()

    reports = []
    files = load_json_files(Path(args.input))
    if not files:
        raise SystemExit("No JSON result files found")

    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for sim in extract_simulations(payload):
            traj = normalize_trajectory(sim)
            diagnosis = diagnose_trajectory(traj)
            if args.failed_only and diagnosis.primary == "pass":
                continue
            plan = build_repair_plan(traj, diagnosis)
            report = report_dict(traj, diagnosis, plan)
            report["source_file"] = str(path)
            reports.append(report)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(reports, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    counts = {}
    for report in reports:
        label = report["diagnosis"]["primary"]
        counts[label] = counts.get(label, 0) + 1

    print(f"trajectories analyzed: {len(reports)}")
    for label, count in sorted(counts.items()):
        print(f"{label}: {count}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
