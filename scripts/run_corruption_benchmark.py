#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentdoctor.benchmark import (
    evaluate_diagnostics,
    generate_corruption_benchmark,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()

    samples = generate_corruption_benchmark(
        per_class=args.per_class,
        seed=args.seed,
    )
    summary, details = evaluate_diagnostics(samples)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    details.to_csv(out / "predictions.csv", index=False)

    print(json.dumps(summary, indent=2))
    print(f"outputs -> {out}")


if __name__ == "__main__":
    main()
