import random

from agentdoctor.adapters import normalize_trajectory
from agentdoctor.benchmark import base_success_trajectory
from agentdoctor.corruptions import CORRUPTIONS
from agentdoctor.diagnose import diagnose_trajectory


def test_all_controlled_corruptions_get_expected_primary_label():
    rng = random.Random(42)
    for expected, corruption in CORRUPTIONS.items():
        sim = corruption(
            base_success_trajectory(expected),
            rng,
        )
        diagnosis = diagnose_trajectory(
            normalize_trajectory(sim)
        )
        assert diagnosis.primary == expected, (
            expected,
            diagnosis.primary,
            diagnosis.labels,
        )


def test_reference_actions_do_not_become_failure_without_action_reward():
    sim = base_success_trajectory("reference_action_semantics")
    sim["messages"] = [
        {"role": "user", "content": "Please update it."},
        {"role": "assistant", "content": "Done."},
    ]
    sim["reward"] = 1.0

    diagnosis = diagnose_trajectory(
        normalize_trajectory(sim)
    )

    assert diagnosis.primary == "pass"
    assert "required_action_missing" not in diagnosis.labels
    assert any(
        "ACTION is not in reward_basis" in item
        for item in diagnosis.evidence
    )


def test_local_tool_error_outranks_loop_and_step_limit():
    sim = base_success_trajectory("compound")
    repeated = {
        "role": "assistant",
        "tool_calls": [
            {
                "function": {
                    "name": "lookup",
                    "arguments": {"id": "bad"},
                }
            }
        ],
    }
    sim["messages"].extend(
        [repeated, repeated, repeated]
    )
    sim["messages"].append(
        {
            "role": "tool",
            "name": "lookup",
            "content": "Error: invalid id",
        }
    )
    sim["reward"] = 0.0
    sim["termination_reason"] = "max_steps"

    diagnosis = diagnose_trajectory(
        normalize_trajectory(sim)
    )
    assert diagnosis.primary == "tool_error"
    assert "repeated_tool_loop" in diagnosis.labels
    assert "step_limit" in diagnosis.labels
