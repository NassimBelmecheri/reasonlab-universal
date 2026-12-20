"""Bounded parallel hypothesis evaluation for search-heavy agents."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass
class SearchResult:
    candidate: object
    value: object | None
    score: float
    error: str | None = None


class ParallelSearch:
    def __init__(self, max_workers: int = 4):
        self.max_workers = max(1, int(max_workers))

    def run(
        self,
        candidates: Iterable[T],
        evaluate: Callable[[T], tuple[R, float]],
        limit: int | None = None,
    ) -> list[SearchResult]:
        selected = list(candidates)
        if limit is not None:
            selected = selected[: max(0, limit)]
        results: list[SearchResult] = []

        def one(candidate: T) -> SearchResult:
            try:
                value, score = evaluate(candidate)
                return SearchResult(candidate, value, float(score))
            except Exception as exc:
                return SearchResult(candidate, None, float("-inf"), type(exc).__name__)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = [pool.submit(one, candidate) for candidate in selected]
            for future in as_completed(futures):
                results.append(future.result())
        return sorted(results, key=lambda result: (-result.score, str(result.candidate)))
