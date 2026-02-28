from __future__ import annotations

from dataclasses import asdict
import json

from .schema import Diagnosis, NormalizedTrajectory, RepairPlan


def report_dict(
    traj: NormalizedTrajectory,
    diagnosis: Diagnosis,
    plan: RepairPlan,
):
    return {
        "task_id": traj.task_id,
        "reward": traj.reward,
        "termination_reason": traj.termination_reason,
        "reward_components": traj.reward_components,
        "tool_call_count": len(traj.tool_calls),
        "diagnosis": asdict(diagnosis),
        "repair_plan": asdict(plan),
    }


def report_json(
    traj: NormalizedTrajectory,
    diagnosis: Diagnosis,
    plan: RepairPlan,
):
    return json.dumps(
        report_dict(traj, diagnosis, plan),
        indent=2,
        ensure_ascii=False,
    )
