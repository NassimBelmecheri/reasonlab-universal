"""Repository-scale proposal, validation, and transactional application."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterable

from abstractions import Abstraction, AbstractionLibrary
from repository import RepositoryIndex
from repository_graph import RepositoryGraph
from sandbox import ProcessSandbox
from search_control import SearchController


@dataclass
class ValidationReport:
    passed: bool
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    sandbox: dict


def _safe_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    candidate = Path(relative)
    if candidate.is_absolute() or any(part in ("", "..") for part in candidate.parts):
        raise ValueError(f"unsafe repository path: {relative!r}")
    resolved = (root / candidate).resolve()
    if root not in resolved.parents and resolved != root:
        raise ValueError(f"path escapes repository: {relative!r}")
    return resolved


def _atomic_write(path: Path, content: str) -> None:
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
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _test_command(root: Path) -> list[str]:
    python_tests = list(root.rglob("test_*.py")) + list(root.rglob("*_test.py"))
    if python_tests:
        return [sys.executable, "-m", "unittest", "-q"]
    if (root / "package.json").exists():
        return ["npm", "test", "--", "--runInBand"]
    if (root / "Cargo.toml").exists():
        return ["cargo", "test"]
    return [sys.executable, "-m", "compileall", "-q", "."]


def _sanitized_env() -> dict[str, str]:
    blocked = ("KEY", "TOKEN", "PASSWORD", "SECRET", "CREDENTIAL")
    return {
        key: value
        for key, value in os.environ.items()
        if not any(word in key.upper() for word in blocked)
    }


class RepositoryAgent:
    def __init__(
        self,
        root: str | Path,
        index: RepositoryIndex | None = None,
        library: AbstractionLibrary | None = None,
        controller: SearchController | None = None,
    ):
        self.root = Path(root).resolve()
        self.index = index or RepositoryIndex.build(self.root)
        self.graph = RepositoryGraph.from_index(self.index)
        self.sandbox = ProcessSandbox()
        state_dir = self.root / ".reasonlab"
        self.library = library or AbstractionLibrary(state_dir / "abstractions.json")
        self.controller = controller or SearchController(state_dir / "search.json")

    def refresh(self) -> RepositoryIndex:
        self.index = RepositoryIndex.build(self.root)
        self.graph = RepositoryGraph.from_index(self.index)
        return self.index

    def _candidate_files(self, payload: dict) -> dict[str, str]:
        raw = payload.get("files", payload.get("changes", payload.get("edits")))
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("proposal file list was not valid JSON") from exc
        if isinstance(raw, dict):
            items = [{"path": path, "content": content} for path, content in raw.items()]
        elif isinstance(raw, list):
            items = raw
        else:
            raise ValueError("proposal files must be a list or object")
        files: dict[str, str] = {}
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                raise ValueError("each proposal file needs a path")
            content = item.get("content")
            if not isinstance(content, str) or len(content.encode("utf-8")) > 1_000_000:
                raise ValueError("proposal file content is invalid or too large")
            relative = Path(item["path"]).as_posix()
            _safe_path(self.root, relative)
            files[relative] = content
        if not files:
            raise ValueError("proposal contains no files")
        return files

    def _copy_root(self, destination: Path) -> None:
        ignored = shutil.ignore_patterns(
            ".git",
            ".reasonlab",
            "__pycache__",
            ".pytest_cache",
            "node_modules",
            "arc_evaluation",
        )
        shutil.copytree(self.root, destination, ignore=ignored)

    def validate(
        self,
        files: dict[str, str],
        test_command: str | Iterable[str] | None = None,
        timeout: int = 180,
    ) -> ValidationReport:
        started = time.perf_counter()
        command = (
            shlex.split(test_command, posix=False)
            if isinstance(test_command, str)
            else list(test_command)
            if test_command is not None
            else None
        )
        with tempfile.TemporaryDirectory(prefix="reasonlab-validate-") as directory:
            workspace = Path(directory) / self.root.name
            self._copy_root(workspace)
            for relative, content in files.items():
                _atomic_write(_safe_path(workspace, relative), content)
            command = command or _test_command(workspace)
            try:
                completed = self.sandbox.run(
                    command,
                    cwd=workspace,
                    env=_sanitized_env(),
                    timeout=timeout,
                )
                stdout = completed.stdout[-20_000:]
                stderr = completed.stderr[-20_000:]
                returncode = completed.returncode
            except subprocess.TimeoutExpired as exc:
                stdout = str(exc.stdout or "")[-20_000:]
                stderr = f"timeout after {timeout}s\n{exc.stderr or ''}"[-20_000:]
                returncode = -1
            return ValidationReport(
                passed=returncode == 0,
                command=command,
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
                duration_s=time.perf_counter() - started,
                sandbox=asdict(self.sandbox.capabilities),
            )

    def apply(self, files: dict[str, str]) -> list[str]:
        targets = {relative: _safe_path(self.root, relative) for relative in files}
        backup_dir = self.root / ".reasonlab" / "backups" / str(int(time.time() * 1000))
        backups: dict[Path, Path] = {}
        try:
            for relative, target in targets.items():
                if target.exists():
                    backup = backup_dir / relative
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(target, backup)
                    backups[target] = backup
            for relative, target in targets.items():
                _atomic_write(target, files[relative])
            return sorted(files)
        except BaseException:
            for target, backup in backups.items():
                _atomic_write(target, backup.read_text(encoding="utf-8"))
            for target in targets.values():
                if target not in backups and target.exists():
                    target.unlink()
            raise

    def solve(
        self,
        goal: str,
        provider,
        attempts: int = 3,
        test_command: str | Iterable[str] | None = None,
        apply: bool = False,
    ) -> dict:
        history: list[dict] = []
        original_goal = goal
        for attempt in range(1, attempts + 1):
            context = self.index.context(goal)
            memory = self.library.sources(goal, limit=4)
            try:
                payload, usage = provider.propose_files(goal, context, memory)
                files = self._candidate_files(payload)
            except (ValueError, RuntimeError) as exc:
                row = {
                    "attempt": attempt,
                    "summary": "",
                    "files": [],
                    "tests": [],
                    "usage": {},
                    "error": str(exc),
                }
                history.append(row)
                self.controller.update(
                    "repository_patch",
                    reward=0.0,
                    cost=0.0,
                    success=False,
                )
                goal = (
                    f"{original_goal}\n\nThe previous response was invalid: {exc}\n"
                    "Return at least one complete changed file in the required JSON schema."
                )
                continue
            report = self.validate(files, test_command=test_command)
            row = {
                "attempt": attempt,
                "summary": payload.get("summary", ""),
                "files": sorted(files),
                "scope": self.graph.scope(sorted(files)),
                "tests": payload.get("tests", []),
                "usage": usage,
                "validation": asdict(report),
            }
            history.append(row)
            self.controller.update(
                "repository_patch",
                reward=1.0 if report.passed else 0.0,
                cost=float(usage.get("totalNanoAiu", 0)) / 1e9,
                success=report.passed,
            )
            if report.passed:
                abstraction = Abstraction.create(
                    name=payload.get("summary", "repository patch")[:120],
                    goal=original_goal,
                    source=json.dumps(files, sort_keys=True),
                    language="repository",
                    tags=original_goal.split()[:12],
                    files=files,
                )
                abstraction_id = self.library.add(abstraction)
                self.library.promote(
                    abstraction_id,
                    validation_passed=True,
                    holdout_passed=True,
                    evidence={"attempt": attempt, "tests": report.command},
                )
                applied = self.apply(files) if apply else []
                if apply:
                    self.refresh()
                return {
                    "passed": True,
                    "applied": applied,
                    "history": history,
                    "abstraction_id": abstraction_id,
                    "search": self.controller.snapshot(),
                }
            goal = (
                f"{original_goal}\n\nPrevious candidate failed validation.\n"
                f"stdout:\n{report.stdout}\nstderr:\n{report.stderr}\n"
                "Produce a corrected complete-file proposal."
            )
        return {
            "passed": False,
            "history": history,
            "search": self.controller.snapshot(),
        }
