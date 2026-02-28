from __future__ import annotations

from .schema import Diagnosis, NormalizedTrajectory, RepairPlan


def build_repair_plan(
    traj: NormalizedTrajectory,
    diagnosis: Diagnosis,
) -> RepairPlan:
    label = diagnosis.primary

    plans = {
        "tool_error": (
            "Recover from the failed tool interaction without repeating the same invalid call.",
            [
                "Return to the last successful tool result.",
                "Read the failed tool response and identify the rejected/missing argument.",
                "Change the tool arguments or choose the correct tool before retrying.",
                "Do not issue the identical failing tool signature again.",
            ],
            "Retry the unresolved user goal from the last successful state. "
            "Use the tool error as feedback, correct the failed call, and avoid "
            "repeating the identical invalid call.",
        ),
        "repeated_tool_loop": (
            "Break the repeated tool-call loop and re-plan around the unresolved goal.",
            [
                "Suppress the repeated tool signature.",
                "Summarize what has already been established from previous tool results.",
                "Identify the next unresolved subgoal instead of calling the same tool again.",
                "Terminate or ask for missing information if no new action can make progress.",
            ],
            "Do not repeat previously completed tool calls. Re-plan from the latest "
            "successful state and take only an action that can change the unresolved state.",
        ),
        "step_limit": (
            "Finish the unresolved task with fewer redundant steps.",
            [
                "Discard repeated read-only lookups whose results are already known.",
                "Prioritize the reward component or user goal that remains unresolved.",
                "Perform the minimum necessary write/communication actions.",
                "Stop once the user goal and required communication are satisfied.",
            ],
            "Retry with a compact plan. Reuse information already obtained, avoid loops, "
            "and focus only on unresolved task requirements.",
        ),
        "missing_required_communication": (
            "Provide the information required by the communication criterion.",
            [
                "Keep successful environment changes intact.",
                "Identify the user-facing information that still needs to be stated.",
                "Send a concise final response containing that information before termination.",
            ],
            "The environment work may already be correct. Before ending, explicitly "
            "communicate every required user-facing fact that remains missing.",
        ),
        "required_action_missing": (
            "Satisfy the action-gated evaluation requirement.",
            [
                "Inspect the ACTION-gated reference action requirement.",
                "Check whether the required tool call is absent or has mismatched arguments.",
                "Execute the required action with valid arguments.",
            ],
            "ACTION is part of the reward gate for this task. Retry while ensuring the "
            "required action is actually executed with matching arguments.",
        ),
        "no_tool_action_on_db_failure": (
            "Perform the state-changing operation needed to reach the target environment.",
            [
                "Infer which part of the user goal requires an environment change.",
                "Use read-only tools only as needed to obtain identifiers/constraints.",
                "Execute the necessary write action and verify its result.",
            ],
            "The DB outcome failed and no tool action was observed. Retry by identifying "
            "and executing the minimum state-changing operation required by the user goal.",
        ),
        "db_state_mismatch": (
            "Correct the final environment state rather than copying a reference trajectory blindly.",
            [
                "Identify which requested state change is missing or incorrect.",
                "Review successful tool results and avoid undoing correct changes.",
                "Perform only the state-changing action needed to reach the intended final state.",
                "Verify the final state if an appropriate read tool is available.",
            ],
            "The final DB state is wrong. Retry from the user goal and current evidence; "
            "produce an equivalent correct end state rather than blindly replaying reference actions.",
        ),
        "unsuccessful_user_stop": (
            "Determine why the interaction ended before the task was successfully resolved.",
            [
                "Inspect the last assistant message and unresolved reward components.",
                "Avoid assuming the user stop itself proves an agent error.",
                "Retry only the unresolved part of the task and communicate progress clearly.",
            ],
            "The user stopped before a successful score. Review the final exchange and "
            "unresolved evaluation components, then retry only if the task still requires action.",
        ),
        "pass": (
            "No repair is required.",
            ["Preserve the successful trajectory."],
            "No retry needed; the trajectory passed the available checks.",
        ),
        "unclassified_failure": (
            "Gather more evidence before selecting a repair.",
            [
                "Inspect the full conversation and tool responses.",
                "Check task policy and reward components.",
                "Avoid guessing a missing action solely from a reference trajectory.",
            ],
            "The available structured signals do not identify a reliable failure mode. "
            "Review the trajectory manually or with an optional reviewer before retrying.",
        ),
    }

    objective, actions, instruction = plans[label]

    avoid = [
        "Do not assume evaluation_criteria.actions is a mandatory checklist unless ACTION gates reward.",
        "Do not repeat a failed tool call without changing the cause of failure.",
        "Do not undo successful environment changes unless evidence shows they are wrong.",
    ]

    return RepairPlan(
        diagnosis=label,
        objective=objective,
        actions=actions,
        retry_instruction=instruction,
        unsafe_assumptions_to_avoid=avoid,
    )
