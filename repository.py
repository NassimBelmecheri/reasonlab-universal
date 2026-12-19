"""Repository indexing and context selection for repository-scale reasoning."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


IGNORED_DIRS = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
    ".mypy_cache",
    ".pytest_cache",
    ".reasonlab",
}
TEXT_SUFFIXES = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".py",
    ".rs",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".yaml",
    ".yml",
}
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")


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


def _language(path: Path) -> str:
    return {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".java": "java",
        ".go": "go",
        ".rs": "rust",
        ".c": "c",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".h": "c",
        ".hpp": "cpp",
        ".cs": "csharp",
    }.get(path.suffix.lower(), "text")


def _python_symbols(text: str) -> tuple[list[str], list[str]]:
    symbols: list[str] = []
    imports: list[str] = []
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return symbols, imports
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(node.name)
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    return sorted(set(symbols)), sorted(set(imports))


def _generic_symbols(text: str) -> tuple[list[str], list[str]]:
    symbols = re.findall(
        r"(?m)^\s*(?:export\s+)?(?:async\s+)?(?:function|class|def|func|fn)\s+([A-Za-z_][A-Za-z0-9_]*)",
        text,
    )
    imports = re.findall(
        r"(?m)^\s*(?:import|from|use|require\s*\()\s*['\"]?([A-Za-z_][A-Za-z0-9_.-]*)",
        text,
    )
    return sorted(set(symbols)), sorted(set(imports))


@dataclass
class FileRecord:
    path: str
    language: str
    size: int
    digest: str
    symbols: list[str]
    imports: list[str]

    @classmethod
    def from_dict(cls, value: dict) -> "FileRecord":
        return cls(
            path=str(value["path"]),
            language=str(value["language"]),
            size=int(value["size"]),
            digest=str(value["digest"]),
            symbols=list(value.get("symbols", [])),
            imports=list(value.get("imports", [])),
        )


class RepositoryIndex:
    """A small, deterministic code index with lexical and symbol retrieval."""

    def __init__(self, root: str | Path, records: Iterable[FileRecord] = ()):
        self.root = Path(root).resolve()
        self.records = {record.path: record for record in records}

    @classmethod
    def build(
        cls,
        root: str | Path,
        max_file_bytes: int = 512_000,
    ) -> "RepositoryIndex":
        root_path = Path(root).resolve()
        records: list[FileRecord] = []
        for path in sorted(root_path.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if any(part in IGNORED_DIRS for part in path.relative_to(root_path).parts):
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if len(raw) > max_file_bytes:
                continue
            text = raw.decode("utf-8", errors="replace")
            if path.suffix.lower() == ".py":
                symbols, imports = _python_symbols(text)
            else:
                symbols, imports = _generic_symbols(text)
            records.append(
                FileRecord(
                    path=path.relative_to(root_path).as_posix(),
                    language=_language(path),
                    size=len(raw),
                    digest=hashlib.sha256(raw).hexdigest(),
                    symbols=symbols,
                    imports=imports,
                )
            )
        return cls(root_path, records)

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path) if path else self.root / ".reasonlab" / "index.json"
        _atomic_json(
            target,
            {
                "root": str(self.root),
                "records": [asdict(record) for record in self.records.values()],
            },
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "RepositoryIndex":
        source = Path(path)
        value = json.loads(source.read_text(encoding="utf-8"))
        return cls(
            value.get("root", source.parent),
            [FileRecord.from_dict(record) for record in value.get("records", [])],
        )

    def _read(self, record: FileRecord) -> str:
        try:
            return (self.root / Path(record.path)).read_text(
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            return ""

    def search(self, query: str, limit: int = 8) -> list[FileRecord]:
        terms = {token.lower() for token in TOKEN_RE.findall(query)}
        scored: list[tuple[float, FileRecord]] = []
        for record in self.records.values():
            haystack = " ".join(
                (
                    record.path,
                    record.language,
                    " ".join(record.symbols),
                    " ".join(record.imports),
                    self._read(record)[:100_000],
                )
            ).lower()
            if not terms:
                score = 1.0
            else:
                score = sum(term in haystack for term in terms) / len(terms)
            if score:
                score += 0.15 * sum(term in record.path.lower() for term in terms)
                score += 0.1 * sum(term in record.symbols for term in terms)
                scored.append((score, record))
        scored.sort(key=lambda item: (-item[0], item[1].path))
        return [record for _, record in scored[:limit]]

    def related(self, record: FileRecord, limit: int = 4) -> list[FileRecord]:
        stem = Path(record.path).stem.lower()
        imported = {Path(value.replace(".", "/")).name.lower() for value in record.imports}
        scored: list[tuple[int, FileRecord]] = []
        for candidate in self.records.values():
            if candidate.path == record.path:
                continue
            candidate_stem = Path(candidate.path).stem.lower()
            score = int(candidate_stem in imported)
            score += int(stem in {Path(value).stem.lower() for value in candidate.imports})
            score += int(candidate_stem == stem)
            if score:
                scored.append((score, candidate))
        scored.sort(key=lambda item: (-item[0], item[1].path))
        return [candidate for _, candidate in scored[:limit]]

    def context(
        self,
        goal: str,
        limit_files: int = 8,
        max_chars: int = 24_000,
    ) -> str:
        records = self.search(goal, limit_files)
        related = []
        for record in records:
            related.extend(self.related(record, limit=2))
        records = list(
            {
                record.path: record
                for record in records + related
            }.values()
        )[:limit_files]
        if not records:
            records = sorted(self.records.values(), key=lambda item: item.path)[:limit_files]
        chunks: list[str] = []
        remaining = max_chars
        for record in records:
            text = self._read(record)
            if not text:
                continue
            lines = text.splitlines()
            numbered = "\n".join(
                f"{index:4}: {line}" for index, line in enumerate(lines, start=1)
            )
            header = (
                f"\n### {record.path} ({record.language})\n"
                f"symbols={','.join(record.symbols[:20])}\n"
            )
            chunk = header + numbered
            if len(chunk) > remaining:
                chunk = chunk[:remaining] + "\n...[truncated]"
            chunks.append(chunk)
            remaining -= len(chunk)
            if remaining <= 0:
                break
        return "\n".join(chunks)
