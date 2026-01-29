from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    index: int = -1
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def signature(self) -> tuple[str, str]:
        import json
        return (
            self.name,
            json.dumps(self.arguments, sort_keys=True, default=str),
        )


@dataclass
class ToolResult:
    name: str
    content: str
    index: int = -1


@dataclass
class NormalizedTrajectory:
    task_id: str
    reward: float | None
    reward_components: dict[str, float]
    termination_reason: str
    messages: list[dict[str, Any]]
    tool_calls: list[ToolCall]
    tool_results: list[ToolResult]
    evaluation_criteria: dict[str, Any]
    raw: dict[str, Any]


@dataclass
class Diagnosis:
    primary: str
    confidence: float
    labels: list[str]
    evidence: list[str]
    unresolved_reward_components: list[str]


@dataclass
class RepairPlan:
    diagnosis: str
    objective: str
    actions: list[str]
    retry_instruction: str
    unsafe_assumptions_to_avoid: list[str]
