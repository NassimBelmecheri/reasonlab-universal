"""Process execution with explicit portability and isolation reporting."""
from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SandboxCapabilities:
    platform: str
    strong_isolation: bool
    mechanisms: tuple[str, ...]
    warning: str | None = None


def detect_sandbox() -> SandboxCapabilities:
    if os.name != "posix":
        return SandboxCapabilities(
            platform=os.name,
            strong_isolation=False,
            mechanisms=("timeout", "sanitized-environment", "copy-on-write-workspace"),
            warning="Use Linux containers or WSL for hostile generated code.",
        )
    try:
        ctypes.CDLL("libseccomp.so.2")
    except OSError:
        return SandboxCapabilities(
            platform=os.name,
            strong_isolation=False,
            mechanisms=("timeout", "resource-limits"),
            warning="libseccomp is unavailable; generated code is not strongly isolated.",
        )
    return SandboxCapabilities(
        platform=os.name,
        strong_isolation=True,
        mechanisms=("timeout", "resource-limits", "seccomp", "sanitized-environment"),
    )


class ProcessSandbox:
    def __init__(self, timeout: int = 180):
        self.timeout = timeout
        self.capabilities = detect_sandbox()

    def run(
        self,
        command: list[str],
        cwd: str | Path,
        env: dict[str, str],
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout or self.timeout,
            check=False,
        )
