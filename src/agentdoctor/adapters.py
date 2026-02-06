from __future__ import annotations

from typing import Any
import json

from .schema import NormalizedTrajectory, ToolCall, ToolResult


def _as_float(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(mapping: dict, names, default=None):
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return default


def extract_simulations(payload: Any) -> list[dict]:
    """Accept one trajectory or common results.json container shapes."""
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        raise TypeError("trajectory payload must be a dict or list")

    for key in ("simulations", "simulation_results", "results", "trajectories"):
        value = payload.get(key)
        if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
            return value

    return [payload]


def _messages_from(sim: dict) -> list[dict]:
    for key in ("messages", "trajectory", "conversation"):
        value = sim.get(key)
        if isinstance(value, list):
            return [m for m in value if isinstance(m, dict)]

    nested = sim.get("simulation")
    if isinstance(nested, dict):
        return _messages_from(nested)
    return []


def _parse_arguments(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except Exception:
            return {"raw": value}
    return {}


def _tool_calls(messages: list[dict]) -> list[ToolCall]:
    calls = []
    for idx, msg in enumerate(messages):
        candidates = msg.get("tool_calls")
        if not isinstance(candidates, list):
            # Some exports serialize an action/tool call directly as a message.
            if msg.get("role") in {"tool_call", "action"} or (
                "name" in msg and "arguments" in msg and msg.get("role") == "assistant"
            ):
                candidates = [msg]
            else:
                candidates = []

        for call in candidates:
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else call
            name = _first(function, ("name", "tool_name", "function_name"), "")
            arguments = _parse_arguments(
                _first(function, ("arguments", "args", "parameters"), {})
            )
            if name:
                calls.append(
                    ToolCall(
                        name=str(name),
                        arguments=arguments,
                        index=idx,
                        raw=call,
                    )
                )
    return calls


def _tool_results(messages: list[dict]) -> list[ToolResult]:
    results = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "")).lower()
        if role not in {"tool", "tool_result", "environment"}:
            continue
        name = str(_first(msg, ("name", "tool_name"), ""))
        content = _first(msg, ("content", "result", "output"), "")
        if isinstance(content, (dict, list)):
            content = json.dumps(content, default=str)
        results.append(ToolResult(name=name, content=str(content), index=idx))
    return results


def _reward_components(sim: dict) -> dict[str, float]:
    candidates = []
    for key in ("reward_info", "reward_components", "rewards", "evaluation"):
        value = sim.get(key)
        if isinstance(value, dict):
            candidates.append(value)

    reward = sim.get("reward")
    if isinstance(reward, dict):
        candidates.append(reward)

    out = {}
    aliases = {
        "db": ("db", "db_reward", "database", "database_reward"),
        "communicate": (
            "communicate", "communicate_reward", "communication",
            "communication_reward"
        ),
        "action": ("action", "action_reward"),
        "env_assertion": ("env_assertion", "env_assertion_reward"),
        "nl_assertion": ("nl_assertion", "nl_assertion_reward"),
    }

    for container in candidates:
        lowered = {str(k).lower(): v for k, v in container.items()}
        for canonical, names in aliases.items():
            if canonical in out:
                continue
            for name in names:
                if name in lowered:
                    val = _as_float(lowered[name])
                    if val is not None:
                        out[canonical] = val
                        break
    return out


def normalize_trajectory(sim: dict) -> NormalizedTrajectory:
    messages = _messages_from(sim)

    task_id = _first(sim, ("task_id", "taskId", "id"), "")
    if isinstance(sim.get("task"), dict):
        task_id = task_id or _first(sim["task"], ("id", "task_id"), "")

    reward_raw = sim.get("reward")
    reward = _as_float(reward_raw) if not isinstance(reward_raw, dict) else None
    if reward is None:
        reward = _as_float(
            _first(sim, ("total_reward", "final_reward", "score"), None)
        )

    termination = _first(
        sim,
        ("termination_reason", "termination", "stop_reason", "status"),
        "",
    )
    if hasattr(termination, "value"):
        termination = termination.value

    criteria = sim.get("evaluation_criteria", {})
    if not isinstance(criteria, dict) and isinstance(sim.get("task"), dict):
        criteria = sim["task"].get("evaluation_criteria", {})
    if not isinstance(criteria, dict):
        criteria = {}

    return NormalizedTrajectory(
        task_id=str(task_id),
        reward=reward,
        reward_components=_reward_components(sim),
        termination_reason=str(termination or ""),
        messages=messages,
        tool_calls=_tool_calls(messages),
        tool_results=_tool_results(messages),
        evaluation_criteria=criteria,
        raw=sim,
    )
