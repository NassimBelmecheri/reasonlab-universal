"""Copilot CLI model adapter for bounded, auditable ReasonLab calls."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelResponse:
    content: str
    usage: dict[str, Any]
    raw: list[dict[str, Any]]


def _json_objects(text: str):
    decoder = json.JSONDecoder()
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        try:
            yield json.loads(candidate)
        except json.JSONDecodeError:
            continue
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            yield value


def _extract_json_value(text: str) -> Any:
    values = list(_json_objects(text))
    for value in reversed(values):
        if isinstance(value, dict):
            if "files" in value or "programs" in value or "answer" in value:
                return value
    for value in reversed(values):
        if isinstance(value, dict) and "data" not in value and "type" not in value:
            return value
    raise ValueError("model response did not contain a JSON object")


def _usage(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _strip_fence(value: str) -> str:
    value = value.strip()
    if value.startswith("```"):
        value = value.partition("\n")[2]
        value = value.rsplit("```", 1)[0]
    return value.strip()


class CopilotCLI:
    def __init__(
        self,
        model: str = "mai-code-2-flash",
        cwd: str | Path | None = None,
        usage_dir: str | Path | None = None,
        timeout: int = 180,
        reasoning_effort: str = "low",
    ):
        self.command = shutil.which("copilot") or "copilot"
        self.model = model
        self.cwd = str(Path(cwd).resolve()) if cwd else None
        self.usage_dir = (
            Path(usage_dir)
            if usage_dir
            else Path(tempfile.mkdtemp(prefix="reasonlab-usage-"))
        )
        self.usage_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = int(timeout)
        self.reasoning_effort = reasoning_effort
        self.calls = 0
        self.total_usage: dict[str, float] = {
            "premium_requests": 0.0,
            "ai_credits": 0.0,
            "input_tokens": 0.0,
            "output_tokens": 0.0,
            "cache_read_tokens": 0.0,
            "api_duration_ms": 0.0,
        }

    def _add_usage(self, value: dict[str, Any]) -> None:
        self.total_usage["premium_requests"] += float(
            value.get("totalPremiumRequestCost", 0)
        )
        self.total_usage["ai_credits"] += float(value.get("totalNanoAiu", 0)) / 1e9
        details = value.get("tokenDetails", {})
        for key, output_key in (
            ("input", "input_tokens"),
            ("output", "output_tokens"),
            ("cache_read", "cache_read_tokens"),
        ):
            self.total_usage[output_key] += float(
                details.get(key, {}).get("tokenCount", 0)
            )
        self.total_usage["api_duration_ms"] += float(
            value.get("totalApiDurationMs", 0)
        )

    def request(self, prompt: str) -> ModelResponse:
        usage_path = self.usage_dir / f"usage-{self.calls}.json"
        self.calls += 1
        command = [
            self.command,
            "--silent",
            "--model",
            self.model,
            "--reasoning-effort",
            self.reasoning_effort,
            "--output-format",
            "json",
            "--usage-output-file",
            str(usage_path),
            "--no-ask-user",
            "--prompt",
            prompt,
        ]
        completed = subprocess.run(
            command,
            cwd=self.cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout,
            check=False,
        )
        usage = _usage(usage_path)
        self._add_usage(usage)
        if completed.returncode:
            raise RuntimeError(
                f"copilot exited with code {completed.returncode}: "
                f"{completed.stderr.strip()[:500]}"
            )
        events = list(_json_objects(completed.stdout))
        messages = [
            event.get("data", {}).get("content", "")
            for event in events
            if event.get("type") == "assistant.message"
        ]
        content = messages[-1] if messages else completed.stdout.strip()
        if not content:
            raise RuntimeError("copilot returned an empty response")
        return ModelResponse(content=content, usage=usage, raw=events)

    def generate_program(self, packet: dict, cap: int) -> tuple[str, dict]:
        prompt = (
            "Write one general Python implementation of solve(x) for the goal and "
            "examples below. Return Python source only, defining solve(x). Do not "
            "hardcode example cases, access files, use network, or include markdown. "
            "Use only pure computation and standard-library imports.\n"
            f"Budget: {cap} output tokens.\n"
            f"Packet:\n{json.dumps(packet, ensure_ascii=False)}"
        )
        response = self.request(prompt)
        return _strip_fence(response.content), response.usage

    def engine_provider(self):
        return self.generate_program

    def propose_files(self, goal: str, context: str, memory: list[str] = ()) -> tuple[dict, dict]:
        prompt = (
            "You are a repository-level coding agent. Return only one JSON object "
            'with keys "summary", "files", and "tests". "files" must be a list of '
            'objects {"path": relative_path, "content": complete_file_text}. '
            "Change only files needed for the goal. Never use absolute paths, parent "
            "traversal, secrets, or generated dependency directories. Preserve "
            "existing behavior and include focused tests when appropriate.\n"
            f"Goal:\n{goal}\n"
            f"Verified reusable abstractions:\n{json.dumps(list(memory))}\n"
            f"Repository context:\n{context}"
        )
        response = self.request(prompt)
        payload = _extract_json_value(response.content)
        if not isinstance(payload, dict):
            raise ValueError("repository proposal was not an object")
        return payload, response.usage
