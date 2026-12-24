"""Validation loop for generated load() and predict() — Phase 4."""
from __future__ import annotations

import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from serveasy.cli.core.inspector import ArtifactMetadata

# Template that wraps the two generated method bodies into a full definition.py
_DEFINITION_TEMPLATE = """\
from serveasy.domain.models.base import BaseModel
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
from serveasy.domain.pipelines.base import InferencePipeline

MODEL_NAME = {name!r}
MODEL_VERSION = {version!r}

class _GeneratedModel(BaseModel):
{load_body}

{predict_body}

def build_pipeline() -> InferencePipeline:
    model = _GeneratedModel()
    model.load()
    return InferencePipeline(
        preprocessor=IdentityPreprocessor(),
        model=model,
        postprocessor=IdentityPostprocessor(),
    )
"""


@dataclass
class ValidationResult:
    success: bool
    output: Any = None
    error: str | None = None
    error_type: str | None = None


def _indent(code: str, spaces: int = 4) -> str:
    """Indent every line of code by `spaces` spaces."""
    return textwrap.indent(code, " " * spaces)


def build_definition_source(
    meta: ArtifactMetadata,
    name: str,
    version: str,
    load_body: str,
    predict_body: str,
) -> str:
    """Render the full definition.py source from the two generated method bodies."""
    return _DEFINITION_TEMPLATE.format(
        name=name,
        version=version,
        load_body=_indent(load_body),
        predict_body=_indent(predict_body),
    )


_RUNNER = r"""
import importlib.util, json, sys, traceback
definition_path, payload_path = sys.argv[1], sys.argv[2]
sentinel = "@@SERVEASY_RESULT@@"
try:
    sample = json.load(open(payload_path, encoding="utf-8"))["sample"]
    spec = importlib.util.spec_from_file_location("definition", definition_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.build_pipeline().run(sample)
    print(sentinel + json.dumps({"ok": True, "output": out}, default=repr))
except BaseException as e:
    print(sentinel + json.dumps({"ok": False, "error": traceback.format_exc(), "type": type(e).__name__}))
"""

_TIMEOUT_S = 180


def validate_pipeline(
    source: str,
    sample_input: Any,
    tmp_dir: Path,
) -> ValidationResult:
    """
    Write `source` to a temp file, then import it, call build_pipeline() and run the
    sample input in a separate Python process. Loading the artifact and running the
    generated code therefore never happens inside the CLI process itself, and a crash
    or hang in the model code cannot take the CLI down.
    """
    import json
    import os
    import subprocess

    definition_path = tmp_dir / "definition.py"
    definition_path.write_text(source, encoding="utf-8")
    payload_path = tmp_dir / "sample.json"
    try:
        payload_path.write_text(json.dumps({"sample": sample_input}, default=repr), encoding="utf-8")
    except (TypeError, ValueError) as e:
        return ValidationResult(success=False, error=f"sample input is not JSON serialisable: {e}", error_type=type(e).__name__)

    import serveasy as _app_pkg
    repo_root = str(Path(_app_pkg.__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [repo_root, env.get("PYTHONPATH", "")]))
    env.setdefault("PYTHONIOENCODING", "utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _RUNNER, str(definition_path), str(payload_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=_TIMEOUT_S, cwd=str(tmp_dir), env=env,
        )
    except subprocess.TimeoutExpired:
        return ValidationResult(success=False, error=f"validation timed out after {_TIMEOUT_S}s", error_type="TimeoutExpired")

    line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("@@SERVEASY_RESULT@@")), None)
    if line is None:
        return ValidationResult(
            success=False,
            error=f"validation process produced no result (exit {proc.returncode}):\n{proc.stderr[-1500:]}",
            error_type="ValidationProcessError",
        )
    data = json.loads(line[len("@@SERVEASY_RESULT@@"):])
    if data["ok"]:
        return ValidationResult(success=True, output=data["output"])
    return ValidationResult(success=False, error=data["error"], error_type=data["type"])
