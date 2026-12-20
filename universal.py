"""Repository-scale ReasonLab entry point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from abstractions import AbstractionLibrary
from copilot_adapter import CopilotCLI
from repository import RepositoryIndex
from repository_agent import RepositoryAgent
from orchestrator import ReasoningOrchestrator
from search_control import SearchController


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("goal")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--model", default="mai-code-2-flash")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--test-command")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--orchestrate", action="store_true")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--search-state", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    state = root / ".reasonlab"
    index_path = args.index or state / "index.json"
    library_path = args.library or state / "abstractions.json"
    search_path = args.search_state or state / "search.json"
    index = RepositoryIndex.build(root)
    index.save(index_path)
    agent = RepositoryAgent(
        root,
        index=index,
        library=AbstractionLibrary(library_path),
        controller=SearchController(search_path),
    )
    provider = CopilotCLI(
        model=args.model,
        cwd=root,
        usage_dir=state / "usage",
        reasoning_effort=args.reasoning_effort,
    )
    if args.orchestrate:
        result = ReasoningOrchestrator(agent, provider).run(
            args.goal,
            attempts=args.attempts,
            test_command=args.test_command,
            apply=args.apply,
        )
    else:
        result = agent.solve(
            args.goal,
            provider,
            attempts=args.attempts,
            test_command=args.test_command,
            apply=args.apply,
        )
    result["usage"] = provider.total_usage
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
