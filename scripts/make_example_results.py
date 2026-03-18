#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from agentdoctor.benchmark import base_success_trajectory
from agentdoctor.corruptions import (
    corrupt_missing_communication,
    corrupt_repeated_loop,
    corrupt_tool_error,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    args = p.parse_args()

    rng = random.Random(42)
    simulations = [
        base_success_trajectory("example_pass"),
        corrupt_tool_error(base_success_trajectory("example_tool_error"), rng),
        corrupt_repeated_loop(base_success_trajectory("example_loop"), rng),
        corrupt_missing_communication(
            base_success_trajectory("example_communication"),
            rng,
        ),
    ]
    payload = {
        "metadata": {
            "note": "Synthetic τ²-style examples for AgentDoctor smoke testing."
        },
        "simulations": simulations,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    print(out)


if __name__ == "__main__":
    main()
