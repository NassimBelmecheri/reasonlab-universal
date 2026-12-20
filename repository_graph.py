"""Dependency, symbol, and test-impact graph derived from RepositoryIndex."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from repository import FileRecord, RepositoryIndex


def _module_names(value: str) -> set[str]:
    normalized = value.replace("\\", "/").replace(".", "/")
    path = Path(normalized)
    return {value.lower(), path.name.lower(), path.stem.lower()}


@dataclass
class RepositoryGraph:
    root: str
    edges: dict[str, list[str]]
    reverse_edges: dict[str, list[str]]
    symbols: dict[str, list[str]]
    tests: list[str]

    @classmethod
    def from_index(cls, index: RepositoryIndex) -> "RepositoryGraph":
        records = index.records
        by_name: dict[str, list[str]] = {}
        symbols: dict[str, list[str]] = {}
        for record in records.values():
            by_name.setdefault(Path(record.path).stem.lower(), []).append(record.path)
            for symbol in record.symbols:
                symbols.setdefault(symbol, []).append(record.path)

        edges = {path: set() for path in records}
        for record in records.values():
            for imported in record.imports:
                names = _module_names(imported)
                for name in names:
                    for candidate in by_name.get(name, []):
                        if candidate != record.path:
                            edges[record.path].add(candidate)
        normalized = {path: sorted(values) for path, values in edges.items()}
        reverse: dict[str, set[str]] = {path: set() for path in records}
        for source, targets in normalized.items():
            for target in targets:
                reverse.setdefault(target, set()).add(source)
        tests = sorted(
            path
            for path in records
            if Path(path).name.startswith("test_")
            or Path(path).name.endswith("_test.py")
            or "/tests/" in f"/{path.lower()}/"
        )
        return cls(
            root=str(index.root),
            edges=normalized,
            reverse_edges={path: sorted(values) for path, values in reverse.items()},
            symbols={key: sorted(values) for key, values in symbols.items()},
            tests=tests,
        )

    def related(self, paths: list[str], depth: int = 1) -> list[str]:
        seen = set(paths)
        frontier = set(paths)
        for _ in range(max(0, depth)):
            next_frontier = set()
            for path in frontier:
                next_frontier.update(self.edges.get(path, ()))
                next_frontier.update(self.reverse_edges.get(path, ()))
            next_frontier -= seen
            seen.update(next_frontier)
            frontier = next_frontier
        return sorted(seen)

    def impacted(self, paths: list[str]) -> list[str]:
        seen = set(paths)
        frontier = set(paths)
        while frontier:
            next_frontier = set()
            for path in frontier:
                next_frontier.update(self.reverse_edges.get(path, ()))
            next_frontier -= seen
            seen.update(next_frontier)
            frontier = next_frontier
        return sorted(seen)

    def tests_for(self, paths: list[str]) -> list[str]:
        impacted = set(self.impacted(paths))
        selected = set()
        for test in self.tests:
            if test in impacted:
                selected.add(test)
                continue
            test_stem = Path(test).stem.removeprefix("test_")
            if any(Path(path).stem == test_stem for path in paths):
                selected.add(test)
        return sorted(selected or self.tests)

    def scope(self, paths: list[str]) -> dict:
        return {
            "changed": sorted(paths),
            "related": self.related(paths, depth=1),
            "impacted": self.impacted(paths),
            "tests": self.tests_for(paths),
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RepositoryGraph":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
