"""Provider-neutral adapters for agentic systems."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from copilot_adapter import _extract_json_value, _strip_fence


@dataclass
class ProviderMessage:
    content: str
    usage: dict


class AgentProvider(Protocol):
    def generate_program(self, packet: dict, cap: int) -> tuple[str, dict]:
        ...

    def propose_files(
        self,
        goal: str,
        context: str,
        memory: list[str] = (),
    ) -> tuple[dict, dict]:
        ...


class OpenAICompatibleProvider:
    """Adapter for OpenAI-compatible chat-completions gateways."""

    def __init__(
        self,
        url: str,
        model: str,
        api_key: str | None = None,
        timeout: int = 180,
    ):
        self.url = url
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout
        self.total_usage: dict[str, float] = {
            "input_tokens": 0.0,
            "output_tokens": 0.0,
            "requests": 0.0,
        }

    def _request(self, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            value = json.loads(response.read().decode("utf-8"))
        content = value["choices"][0]["message"]["content"]
        usage = value.get("usage", {})
        self.total_usage["requests"] += 1
        self.total_usage["input_tokens"] += float(usage.get("prompt_tokens", 0))
        self.total_usage["output_tokens"] += float(usage.get("completion_tokens", 0))
        return str(content), usage

    def request(self, prompt: str) -> ProviderMessage:
        content, usage = self._request(
            "You are a planning/research/review role in a verified coding agent. "
            "Return only JSON when requested.",
            prompt,
            4096,
        )
        return ProviderMessage(content, usage)

    def generate_program(self, packet: dict, cap: int) -> tuple[str, dict]:
        system = (
            "Write one general Python solve(x) implementation. Return source only. "
            "Do not hardcode examples, use files, or use network."
        )
        content, usage = self._request(system, json.dumps(packet), cap)
        return _strip_fence(content), usage

    def propose_files(
        self,
        goal: str,
        context: str,
        memory: list[str] = (),
    ) -> tuple[dict, dict]:
        system = (
            "Return one JSON object with summary, files, and tests. files must be a "
            "list of {path, content} complete-file objects. Use relative paths only."
        )
        user = (
            f"Goal:\n{goal}\n"
            f"Verified abstractions:\n{json.dumps(memory)}\n"
            f"Repository context:\n{context}"
        )
        content, usage = self._request(system, user, 4096)
        return _extract_json_value(content), usage


class CommandProvider:
    """Adapter for any agent CLI that accepts a prompt argument or stdin."""

    def __init__(
        self,
        command: str | list[str],
        prompt_argument: str | None = None,
        cwd: str | Path | None = None,
        timeout: int = 180,
    ):
        self.command = (
            [shutil.which(command) or command]
            if isinstance(command, str)
            else list(command)
        )
        self.prompt_argument = prompt_argument
        self.cwd = str(Path(cwd).resolve()) if cwd else None
        self.timeout = timeout

    def _call(self, prompt: str) -> str:
        command = list(self.command)
        input_data = None
        if self.prompt_argument:
            command.extend([self.prompt_argument, prompt])
        else:
            input_data = prompt
        completed = subprocess.run(
            command,
            cwd=self.cwd,
            input=input_data,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(
                f"agent CLI exited with code {completed.returncode}: "
                f"{completed.stderr[-500:]}"
            )
        return completed.stdout.strip()

    def generate_program(self, packet: dict, cap: int) -> tuple[str, dict]:
        prompt = (
            "Return only Python source defining solve(x).\n"
            f"Budget: {cap}\n{json.dumps(packet)}"
        )
        return _strip_fence(self._call(prompt)), {}

    def propose_files(
        self,
        goal: str,
        context: str,
        memory: list[str] = (),
    ) -> tuple[dict, dict]:
        prompt = (
            "Return only JSON with summary, files, and tests. files is a list of "
            "{path,content} complete-file objects.\n"
            f"Goal:\n{goal}\nMemory:\n{json.dumps(memory)}\nContext:\n{context}"
        )
        return _extract_json_value(self._call(prompt)), {}
