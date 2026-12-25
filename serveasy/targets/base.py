"""Deployment adapters: turn a package into what a platform expects, and optionally run the platform's CLI.

Three levels, in increasing amount of work done for you:

  1 export     files are written; you run the platform's tooling
  2 guided     files are written and the exact steps are printed; nothing is run
  3 automated  files are written and `deploy()` runs the platform's CLI for you

Nothing here talks to a platform unless `deploy(..., dry_run=False)` is called, and the CLI only does
that after an explicit confirmation. Every adapter takes a `runner` so tests (and `--dry-run`) never
reach a real service.
"""
from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from serveasy.targets.package import Package

EXPORT, GUIDED, AUTOMATED = 1, 2, 3
LEVEL_NAMES = {EXPORT: "export", GUIDED: "guided", AUTOMATED: "automated"}


@dataclass
class DeploymentResult:
    ok: bool
    adapter: str
    executed: bool = False
    url: str | None = None
    steps: list[str] = field(default_factory=list)       # what was (or would be) run, in order
    files: list[Path] = field(default_factory=list)      # what prepare() wrote
    message: str = ""


class DeploymentAdapter(ABC):
    name: str = ""
    level: int = EXPORT
    description: str = ""
    tools: tuple[str, ...] = ()          # executables the platform's CLI needs
    # what the target is good at, used by `serveasy recommend`
    strengths: tuple[str, ...] = ()

    @abstractmethod
    def prepare(self, package: Package, out_dir: Path) -> list[Path]:
        """Write the target's files into out_dir (usually the package folder). Returns the paths written."""

    def commands(self, package: Package, out_dir: Path) -> list[list[str]]:
        """The platform CLI calls `deploy()` would make, in order. Level 1 adapters have none."""
        return []

    def guide(self, package: Package, out_dir: Path) -> list[str]:
        """Plain-English steps for the person doing the last mile."""
        return [" ".join(c) for c in self.commands(package, out_dir)]

    def missing_tools(self) -> list[str]:
        return [t for t in self.tools if shutil.which(t) is None]

    def deploy(
        self,
        package: Package,
        out_dir: Path,
        *,
        dry_run: bool = True,
        runner: Callable[..., "subprocess.CompletedProcess"] | None = None,
    ) -> DeploymentResult:
        files = self.prepare(package, out_dir)
        cmds = self.commands(package, out_dir)
        steps = [" ".join(c) for c in cmds]
        if self.level < AUTOMATED or not cmds:
            return DeploymentResult(
                ok=True, adapter=self.name, steps=self.guide(package, out_dir), files=files,
                message=f"{self.name}: files written; the steps above finish the deployment.",
            )
        if dry_run:
            return DeploymentResult(ok=True, adapter=self.name, steps=steps, files=files,
                                    message=f"{self.name}: dry run. Nothing was executed.")
        missing = self.missing_tools()
        if missing:
            return DeploymentResult(
                ok=False, adapter=self.name, steps=steps, files=files,
                message=f"{self.name}: missing tool(s) on PATH: {', '.join(missing)}",
            )
        runner = runner or subprocess.run   # looked up now, so a test that patches subprocess.run is honoured
        for cmd in cmds:
            done = runner(cmd, cwd=str(out_dir), capture_output=True, text=True)
            if done.returncode != 0:
                tail = (done.stderr or done.stdout or "").strip()[-400:]
                return DeploymentResult(
                    ok=False, adapter=self.name, executed=True, steps=steps, files=files,
                    message=f"{self.name}: `{' '.join(cmd)}` failed: {tail}",
                )
        return DeploymentResult(ok=True, adapter=self.name, executed=True, steps=steps, files=files,
                                url=self.url(package), message=f"{self.name}: deployed.")

    def url(self, package: Package) -> str | None:
        return None


_REGISTRY: dict[str, DeploymentAdapter] = {}


def register(adapter: DeploymentAdapter) -> DeploymentAdapter:
    _REGISTRY[adapter.name] = adapter
    return adapter


def get_adapter(name: str) -> DeploymentAdapter:
    from serveasy.targets import adapters  # noqa: F401  (registers the built-ins)
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown target {name!r}. Choose from: {', '.join(sorted(_REGISTRY))}") from None


def list_adapters() -> list[DeploymentAdapter]:
    from serveasy.targets import adapters  # noqa: F401
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]
