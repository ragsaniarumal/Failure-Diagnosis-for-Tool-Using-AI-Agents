from agentdoctor.adapters import normalize_trajectory
from agentdoctor.benchmark import base_success_trajectory
from agentdoctor.diagnose import diagnose_trajectory
from agentdoctor.repair import build_repair_plan


def test_db_failure_plan_warns_against_blind_reference_replay():
    sim = base_success_trajectory("db")
    sim["reward"] = 0
    sim["reward_info"]["db_reward"] = 0

    traj = normalize_trajectory(sim)
    diagnosis = diagnose_trajectory(traj)
    plan = build_repair_plan(traj, diagnosis)

    assert diagnosis.primary == "db_state_mismatch"
    assert "equivalent correct end state" in plan.retry_instruction
    assert any(
        "mandatory checklist" in warning
        for warning in plan.unsafe_assumptions_to_avoid
    )


def test_communication_failure_plan_does_not_redo_db_work():
    sim = base_success_trajectory("comm")
    sim["reward"] = 0
    sim["reward_info"]["communicate_reward"] = 0

    traj = normalize_trajectory(sim)
    diagnosis = diagnose_trajectory(traj)
    plan = build_repair_plan(traj, diagnosis)

    assert diagnosis.primary == "missing_required_communication"
    assert any(
        "successful environment changes" in action
        for action in plan.actions
    )
