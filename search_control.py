"""Persistent budget-aware search control using an uncertainty bonus."""
from __future__ import annotations

import json
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class StrategyStats:
    attempts: int = 0
    successes: int = 0
    total_reward: float = 0.0
    total_cost: float = 0.0
    updated_at: float = 0.0

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.attempts if self.attempts else 0.0


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class SearchController:
    """Choose search strategies with UCB-style exploration and cost awareness."""

    def __init__(self, path: str | Path, exploration: float = 0.7):
        self.path = Path(path)
        self.exploration = float(exploration)
        self.stats: dict[str, StrategyStats] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        value = json.loads(self.path.read_text(encoding="utf-8"))
        for name, raw in value.get("strategies", {}).items():
            self.stats[name] = StrategyStats(**raw)

    def save(self) -> None:
        _atomic_json(
            self.path,
            {
                "exploration": self.exploration,
                "strategies": {
                    name: asdict(stats) for name, stats in self.stats.items()
                },
            },
        )

    def _get(self, name: str) -> StrategyStats:
        if name not in self.stats:
            self.stats[name] = StrategyStats()
        return self.stats[name]

    def score(self, name: str, estimated_cost: float = 0.0) -> float:
        stats = self._get(name)
        if stats.attempts == 0:
            return float("inf")
        total = sum(item.attempts for item in self.stats.values()) + 1
        uncertainty = self.exploration * math.sqrt(
            math.log(total) / stats.attempts
        )
        cost_penalty = min(0.5, max(0.0, float(estimated_cost)) / 100_000)
        return stats.mean_reward + uncertainty - cost_penalty

    def choose(
        self,
        candidates: list[str],
        estimated_costs: dict[str, float] | None = None,
    ) -> str:
        if not candidates:
            raise ValueError("at least one search strategy is required")
        costs = estimated_costs or {}
        return max(
            candidates,
            key=lambda name: (self.score(name, costs.get(name, 0.0)), name),
        )

    def order(
        self,
        candidates: list[str],
        estimated_costs: dict[str, float] | None = None,
    ) -> list[str]:
        costs = estimated_costs or {}
        return sorted(
            candidates,
            key=lambda name: (-self.score(name, costs.get(name, 0.0)), name),
        )

    def update(
        self,
        name: str,
        reward: float,
        cost: float = 0.0,
        success: bool | None = None,
        persist: bool = True,
    ) -> None:
        stats = self._get(name)
        stats.attempts += 1
        stats.total_reward += float(reward)
        stats.total_cost += max(0.0, float(cost))
        stats.updated_at = time.time()
        if success is None:
            success = reward > 0
        if success:
            stats.successes += 1
        if persist:
            self.save()

    def snapshot(self) -> dict[str, dict]:
        return {name: asdict(stats) for name, stats in self.stats.items()}
