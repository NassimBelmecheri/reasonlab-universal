"""Planner/researcher/coder/verifier/critic orchestration."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from copilot_adapter import _extract_json_value
from repository_agent import RepositoryAgent
from repository_graph import RepositoryGraph


@dataclass
class RoleResult:
    role: str
    output: dict
    usage: dict
    error: str | None = None


class ReasoningOrchestrator:
    """Coordinate distinct reasoning roles around one verified patch loop."""

    def __init__(self, agent: RepositoryAgent, provider):
        self.agent = agent
        self.provider = provider
        self.graph = RepositoryGraph.from_index(agent.index)

    def _role(self, role: str, prompt: str) -> RoleResult:
        request = getattr(self.provider, "request", None)
        if request is None:
            return RoleResult(role, {}, {}, "provider has no role-request API")
        try:
            response = request(
                f"You are the {role} role in a verified repository agent. "
                "Return only JSON with no markdown.\n" + prompt
            )
            return RoleResult(role, _extract_json_value(response.content), response.usage)
        except (ValueError, RuntimeError) as exc:
            return RoleResult(role, {}, {}, str(exc))

    def run(
        self,
        goal: str,
        attempts: int = 3,
        test_command=None,
        apply: bool = False,
    ) -> dict:
        context = self.agent.index.context(goal)
        plan = self._role(
            "planner",
            f'Return keys "objective", "steps", and "risks". Goal:\n{goal}\n'
            f"Context:\n{context}",
        )
        research = self._role(
            "researcher",
            f'Return keys "files", "symbols", "tests", and "unknowns". Goal:\n{goal}\n'
            f"Plan:\n{json.dumps(plan.output)}\nGraph scope:\n"
            f"{json.dumps(self.graph.scope(plan.output.get('files', [])))}",
        )
        augmented_goal = (
            f"{goal}\n\nPlanner:\n{json.dumps(plan.output)}"
            f"\nResearcher:\n{json.dumps(research.output)}"
        )
        result = self.agent.solve(
            augmented_goal,
            self.provider,
            attempts=attempts,
            test_command=test_command,
            apply=apply,
        )
        critic = self._role(
            "critic",
            f'Return keys "risks", "missing_tests", and "confidence". Goal:\n{goal}\n'
            f"Result:\n{json.dumps(result)}",
        )
        result["roles"] = [
            asdict(plan),
            asdict(research),
            asdict(critic),
        ]
        return result
