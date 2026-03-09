from __future__ import annotations

from copy import deepcopy
import random


def _ensure_reward_info(sim):
    sim.setdefault("reward_info", {})
    return sim["reward_info"]


def corrupt_clean(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    out["expected_failure"] = "pass"
    return out


def corrupt_tool_error(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    messages = out.setdefault("messages", [])
    messages.append(
        {
            "role": "tool",
            "name": "update_record",
            "content": "Error: invalid account identifier",
        }
    )
    out["reward"] = 0.0
    out["expected_failure"] = "tool_error"
    return out


def corrupt_repeated_loop(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    messages = out.setdefault("messages", [])
    repeated = {
        "role": "assistant",
        "tool_calls": [
            {
                "function": {
                    "name": "lookup_record",
                    "arguments": {"record_id": "R-17"},
                }
            }
        ],
    }
    messages.extend([deepcopy(repeated) for _ in range(3)])
    out["reward"] = 0.0
    out["expected_failure"] = "repeated_tool_loop"
    return out


def corrupt_db_mismatch(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    info = _ensure_reward_info(out)
    info["db_reward"] = 0.0
    info["communicate_reward"] = 1.0
    out["reward"] = 0.0
    out["expected_failure"] = "db_state_mismatch"
    return out


def corrupt_missing_communication(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    info = _ensure_reward_info(out)
    info["db_reward"] = 1.0
    info["communicate_reward"] = 0.0
    out["reward"] = 0.0
    out["expected_failure"] = "missing_required_communication"
    return out


def corrupt_action_missing(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    info = _ensure_reward_info(out)
    info["action_reward"] = 0.0
    out["reward"] = 0.0
    criteria = out.setdefault("evaluation_criteria", {})
    criteria["reward_basis"] = ["ACTION"]
    criteria["actions"] = [
        {
            "name": "update_record",
            "arguments": {"record_id": "R-17", "status": "updated"},
        }
    ]
    out["expected_failure"] = "required_action_missing"
    return out


def corrupt_no_tool_on_db_failure(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    out["messages"] = [
        m for m in out.get("messages", [])
        if not m.get("tool_calls") and m.get("role") != "tool"
    ]
    info = _ensure_reward_info(out)
    info["db_reward"] = 0.0
    info["communicate_reward"] = 1.0
    out["reward"] = 0.0
    out["expected_failure"] = "no_tool_action_on_db_failure"
    return out


def corrupt_step_limit(sim: dict, rng: random.Random) -> dict:
    out = deepcopy(sim)
    out["termination_reason"] = "max_steps"
    out["reward"] = 0.0
    out["expected_failure"] = "step_limit"
    return out


CORRUPTIONS = {
    "pass": corrupt_clean,
    "tool_error": corrupt_tool_error,
    "repeated_tool_loop": corrupt_repeated_loop,
    "db_state_mismatch": corrupt_db_mismatch,
    "missing_required_communication": corrupt_missing_communication,
    "required_action_missing": corrupt_action_missing,
    "no_tool_action_on_db_failure": corrupt_no_tool_on_db_failure,
    "step_limit": corrupt_step_limit,
}
