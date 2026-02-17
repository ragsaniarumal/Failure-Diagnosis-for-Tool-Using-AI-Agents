from __future__ import annotations

from collections import Counter

from .schema import Diagnosis, NormalizedTrajectory


DEFAULT_ERROR_TERMS = (
    "error",
    "exception",
    "invalid",
    "not found",
    "failed",
    "denied",
)


def _failed_components(traj: NormalizedTrajectory) -> list[str]:
    return sorted(
        name
        for name, value in traj.reward_components.items()
        if value <= 0.0
    )


def _repeated_signatures(traj: NormalizedTrajectory, threshold=3):
    counts = Counter(call.signature for call in traj.tool_calls)
    return [
        (signature, count)
        for signature, count in counts.items()
        if count >= threshold
    ]


def _tool_errors(traj: NormalizedTrajectory, error_terms=DEFAULT_ERROR_TERMS):
    hits = []
    for result in traj.tool_results:
        low = result.content.lower()
        if any(term in low for term in error_terms):
            hits.append(result)
    return hits


def _reward_basis(traj: NormalizedTrajectory):
    raw = traj.evaluation_criteria.get("reward_basis", [])
    if not isinstance(raw, list):
        return []
    return [str(x).lower() for x in raw]


def diagnose_trajectory(
    traj: NormalizedTrajectory,
    repeat_threshold: int = 3,
    error_terms=DEFAULT_ERROR_TERMS,
) -> Diagnosis:
    labels = []
    evidence = []
    failed = _failed_components(traj)
    basis = _reward_basis(traj)
    termination = traj.termination_reason.lower()

    errors = _tool_errors(traj, error_terms=error_terms)
    repeats = _repeated_signatures(traj, threshold=repeat_threshold)

    if errors:
        labels.append("tool_error")
        for hit in errors[:3]:
            evidence.append(
                f"tool result at message {hit.index} contains an error signal: "
                f"{hit.content[:140]}"
            )

    if repeats:
        labels.append("repeated_tool_loop")
        for (name, args), count in repeats[:3]:
            evidence.append(
                f"tool call {name} with the same arguments appears {count} times"
            )

    if "db" in failed:
        labels.append("db_state_mismatch")
        evidence.append("DB reward component is 0")

        if not traj.tool_calls:
            labels.append("no_tool_action_on_db_failure")
            evidence.append(
                "DB check failed but the trajectory contains no parsed tool calls"
            )

    if "communicate" in failed:
        labels.append("missing_required_communication")
        evidence.append("COMMUNICATE reward component is 0")

    if "action" in failed:
        labels.append("required_action_missing")
        evidence.append("ACTION reward component is 0")

    if any(marker in termination for marker in ("max_steps", "max steps", "step limit")):
        labels.append("step_limit")
        evidence.append(
            f"termination reason indicates a step limit: {traj.termination_reason}"
        )

    if (
        "user_stop" in termination
        or "user stop" in termination
        or "user_stopped" in termination
    ) and (traj.reward is not None and traj.reward <= 0):
        labels.append("unsuccessful_user_stop")
        evidence.append(
            "trajectory ended with user stop while final reward was 0"
        )

    # Evaluation-aware warning: reference actions should not be treated as a
    # mandatory checklist unless ACTION is actually part of reward_basis.
    if (
        traj.evaluation_criteria.get("actions")
        and "action" not in basis
        and "required_action_missing" not in labels
    ):
        evidence.append(
            "reference actions exist, but ACTION is not in reward_basis; "
            "they should not be diagnosed as mandatory by themselves"
        )

    if traj.reward is not None and traj.reward >= 1 and not failed and not errors and not repeats:
        labels.append("pass")

    if not labels:
        labels.append("unclassified_failure" if (traj.reward or 0) < 1 else "pass")

    priority = [
        "tool_error",
        "repeated_tool_loop",
        "step_limit",
        "required_action_missing",
        "missing_required_communication",
        "no_tool_action_on_db_failure",
        "db_state_mismatch",
        "unsuccessful_user_stop",
        "pass",
        "unclassified_failure",
    ]
    primary = next(label for label in priority if label in labels)

    confidence_map = {
        "tool_error": 0.95,
        "repeated_tool_loop": 0.95,
        "step_limit": 0.98,
        "required_action_missing": 0.95,
        "missing_required_communication": 0.95,
        "no_tool_action_on_db_failure": 0.90,
        "db_state_mismatch": 0.85,
        "unsuccessful_user_stop": 0.65,
        "pass": 0.98,
        "unclassified_failure": 0.35,
    }

    return Diagnosis(
        primary=primary,
        confidence=confidence_map[primary],
        labels=labels,
        evidence=evidence,
        unresolved_reward_components=failed,
    )
