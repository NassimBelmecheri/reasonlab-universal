"""Repeatable paired evaluation and confidence intervals."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable


@dataclass
class CaseResult:
    case_id: str
    correct: bool
    cost: float = 0.0
    latency_s: float = 0.0
    answered: bool = True
    metadata: dict = field(default_factory=dict)


@dataclass
class Aggregate:
    correct: int
    total: int
    accuracy: float
    wilson_low: float
    wilson_high: float
    cost: float
    latency_s: float
    answered: int


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def aggregate(results: Iterable[CaseResult]) -> Aggregate:
    rows = list(results)
    correct = sum(row.correct for row in rows)
    total = len(rows)
    low, high = wilson_interval(correct, total)
    return Aggregate(
        correct=correct,
        total=total,
        accuracy=correct / total if total else 0.0,
        wilson_low=low,
        wilson_high=high,
        cost=sum(row.cost for row in rows),
        latency_s=sum(row.latency_s for row in rows),
        answered=sum(row.answered for row in rows),
    )


def paired_evaluate(
    cases: Iterable[dict],
    baseline: Callable[[dict], CaseResult],
    reasonlab: Callable[[dict], CaseResult],
    repeats: int = 1,
    seed: int = 0,
) -> dict:
    source = list(cases)
    runs = []
    for repetition in range(repeats):
        order = list(source)
        random.Random(seed + repetition).shuffle(order)
        base_rows = [baseline(case) for case in order]
        rl_rows = [reasonlab(case) for case in order]
        runs.append(
            {
                "repeat": repetition,
                "baseline": [asdict(row) for row in base_rows],
                "reasonlab": [asdict(row) for row in rl_rows],
                "baseline_aggregate": asdict(aggregate(base_rows)),
                "reasonlab_aggregate": asdict(aggregate(rl_rows)),
            }
        )
    return {"repeats": repeats, "seed": seed, "runs": runs}


def save_report(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
