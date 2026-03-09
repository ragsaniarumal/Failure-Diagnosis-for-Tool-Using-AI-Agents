from __future__ import annotations

import random
from collections import Counter
import pandas as pd

from .adapters import normalize_trajectory
from .corruptions import CORRUPTIONS
from .diagnose import diagnose_trajectory
from .repair import build_repair_plan


def base_success_trajectory(task_id: str) -> dict:
    return {
        "task_id": task_id,
        "reward": 1.0,
        "reward_info": {
            "db_reward": 1.0,
            "communicate_reward": 1.0,
        },
        "termination_reason": "user_stop",
        "evaluation_criteria": {
            "reward_basis": ["DB", "COMMUNICATE"],
            "actions": [
                {
                    "name": "lookup_record",
                    "arguments": {"record_id": "R-17"},
                },
                {
                    "name": "update_record",
                    "arguments": {"record_id": "R-17", "status": "updated"},
                },
            ],
            "communicate_info": ["updated"],
        },
        "messages": [
            {
                "role": "user",
                "content": "Please update my record.",
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "lookup_record",
                            "arguments": {"record_id": "R-17"},
                        }
                    }
                ],
            },
            {
                "role": "tool",
                "name": "lookup_record",
                "content": '{"record_id":"R-17","status":"old"}',
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "update_record",
                            "arguments": {
                                "record_id": "R-17",
                                "status": "updated",
                            },
                        }
                    }
                ],
            },
            {
                "role": "tool",
                "name": "update_record",
                "content": '{"ok":true}',
            },
            {
                "role": "assistant",
                "content": "Your record has been updated.",
            },
        ],
    }


def generate_corruption_benchmark(
    per_class: int = 15,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for label, corruption in CORRUPTIONS.items():
        for i in range(per_class):
            base = base_success_trajectory(f"{label}_{i:03d}")
            sample = corruption(base, rng)
            # Mild irrelevant variation prevents every fixture from being byte-identical.
            if rng.random() < 0.5:
                sample["messages"].insert(
                    1,
                    {
                        "role": "assistant",
                        "content": "I will check the relevant details first.",
                    },
                )
            rows.append(sample)
    rng.shuffle(rows)
    return rows


def evaluate_diagnostics(samples: list[dict]) -> tuple[dict, pd.DataFrame]:
    records = []
    for sim in samples:
        traj = normalize_trajectory(sim)
        diagnosis = diagnose_trajectory(traj)
        plan = build_repair_plan(traj, diagnosis)
        expected = str(sim["expected_failure"])
        records.append(
            {
                "task_id": traj.task_id,
                "expected": expected,
                "predicted": diagnosis.primary,
                "correct": int(expected == diagnosis.primary),
                "confidence": diagnosis.confidence,
                "repair_objective": plan.objective,
            }
        )

    df = pd.DataFrame(records)
    accuracy = float(df["correct"].mean()) if len(df) else 0.0

    per_class = (
        df.groupby("expected")["correct"]
        .agg(["mean", "count"])
        .reset_index()
        .rename(columns={"mean": "accuracy"})
    )

    confusion = Counter(
        (row.expected, row.predicted)
        for row in df.itertuples()
        if row.expected != row.predicted
    )

    summary = {
        "examples": int(len(df)),
        "top1_diagnosis_accuracy": accuracy,
        "classes": int(df["expected"].nunique()) if len(df) else 0,
        "per_class": per_class.to_dict(orient="records"),
        "mistakes": [
            {
                "expected": expected,
                "predicted": predicted,
                "count": int(count),
            }
            for (expected, predicted), count in sorted(confusion.items())
        ],
        "note": (
            "This benchmark uses deliberately corrupted synthetic trajectories. "
            "It validates the rule engine, not real-world agent failure prevalence."
        ),
    }
    return summary, df
