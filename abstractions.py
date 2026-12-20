"""Persistent, evidence-backed abstraction storage and retrieval."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


def _tokens(value: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(value)}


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


@dataclass
class Abstraction:
    id: str
    name: str
    goal: str
    source: str
    language: str = "python"
    tags: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    successes: int = 0
    failures: int = 0
    uses: int = 0
    total_cost: float = 0.0
    status: str = "draft"
    evidence: list[dict] = field(default_factory=list)
    signature: str = ""
    effects: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    validation_runs: int = 0
    holdout_runs: int = 0
    generalization_score: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @classmethod
    def create(
        cls,
        name: str,
        goal: str,
        source: str,
        language: str = "python",
        tags: Iterable[str] = (),
        files: Iterable[str] = (),
        signature: str = "",
        effects: Iterable[str] = (),
        domains: Iterable[str] = (),
    ) -> "Abstraction":
        digest = hashlib.sha256(
            f"{name}\0{goal}\0{language}\0{source}".encode("utf-8")
        ).hexdigest()[:24]
        return cls(
            id=digest,
            name=name,
            goal=goal,
            source=source,
            language=language,
            tags=sorted(set(tags)),
            files=sorted(set(files)),
            signature=signature,
            effects=sorted(set(effects)),
            domains=sorted(set(domains)),
        )

    @classmethod
    def from_dict(cls, value: dict) -> "Abstraction":
        fields = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value[key] for key in fields if key in value})


class AbstractionLibrary:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.items: dict[str, Abstraction] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        value = json.loads(self.path.read_text(encoding="utf-8"))
        raw_items = value.get("abstractions", value) if isinstance(value, dict) else {}
        if not isinstance(raw_items, dict):
            raise ValueError("abstraction library must contain an object")
        for key, raw in raw_items.items():
            if isinstance(raw, dict):
                item = Abstraction.from_dict({"id": key, **raw})
                self.items[item.id] = item

    def save(self) -> None:
        _atomic_json(
            self.path,
            {"abstractions": {key: asdict(value) for key, value in self.items.items()}},
        )

    def add(self, abstraction: Abstraction, persist: bool = True) -> str:
        current = self.items.get(abstraction.id)
        if current is None:
            self.items[abstraction.id] = abstraction
        else:
            current.tags = sorted(set(current.tags) | set(abstraction.tags))
            current.files = sorted(set(current.files) | set(abstraction.files))
            current.updated_at = time.time()
        if persist:
            self.save()
        return abstraction.id

    def remember_code(
        self,
        goal: str,
        source: str,
        name: str = "solve",
        tags: Iterable[str] = (),
        files: Iterable[str] = (),
        persist: bool = True,
    ) -> str:
        return self.add(
            Abstraction.create(
                name=name,
                goal=goal,
                source=source,
                tags=tags,
                files=files,
            ),
            persist=persist,
        )

    def promote(
        self,
        abstraction_id: str,
        validation_passed: bool,
        holdout_passed: bool,
        evidence: dict | None = None,
    ) -> bool:
        item = self.items.get(abstraction_id)
        if item is None:
            return False
        item.updated_at = time.time()
        item.validation_runs += int(validation_passed)
        item.holdout_runs += int(holdout_passed)
        total_runs = item.validation_runs + item.holdout_runs
        item.generalization_score = (
            item.holdout_runs / total_runs if total_runs else 0.0
        )
        if evidence is not None:
            item.evidence.append(evidence)
            item.evidence = item.evidence[-20:]
        if validation_passed and holdout_passed:
            item.status = "verified"
            item.successes += 1
        else:
            item.status = "rejected"
            item.failures += 1
        self.save()
        return item.status == "verified"

    def record_use(
        self,
        abstraction_id: str,
        passed: bool,
        cost: float = 0.0,
        evidence: dict | None = None,
    ) -> None:
        item = self.items.get(abstraction_id)
        if item is None:
            return
        item.uses += 1
        item.total_cost += max(0.0, float(cost))
        if passed:
            item.successes += 1
        else:
            item.failures += 1
        if evidence is not None:
            item.evidence.append(evidence)
            item.evidence = item.evidence[-20:]
        item.updated_at = time.time()
        self.save()

    def retrieve(
        self,
        goal: str,
        language: str | None = None,
        tags: Iterable[str] = (),
        limit: int = 8,
        include_drafts: bool = False,
    ) -> list[Abstraction]:
        query_terms = _tokens(goal)
        wanted_tags = {tag.lower() for tag in tags}
        total_uses = sum(item.uses for item in self.items.values()) + 1
        scored: list[tuple[float, Abstraction]] = []
        for item in self.items.values():
            if not include_drafts and item.status != "verified":
                continue
            if language and item.language != language:
                continue
            item_terms = _tokens(f"{item.name} {item.goal} {' '.join(item.tags)}")
            overlap = len(query_terms & item_terms) / max(1, len(query_terms))
            tag_score = len(wanted_tags & {tag.lower() for tag in item.tags})
            mean = (item.successes + 1) / (item.successes + item.failures + 2)
            exploration = math.sqrt(math.log(total_uses) / max(1, item.uses))
            generalization = 0.2 * item.generalization_score
            reliability = 0.6 * mean + 0.2 * exploration + generalization
            cost_penalty = min(0.2, item.total_cost / max(1, item.uses) / 100_000)
            score = overlap + 0.15 * tag_score + reliability - cost_penalty
            scored.append((score, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [item for _, item in scored[:limit]]

    def sources(
        self,
        goal: str,
        language: str | None = None,
        limit: int = 4,
    ) -> list[str]:
        return [
            item.source
            for item in self.retrieve(goal, language=language, limit=limit)
        ]
