"""Repair without an LLM: diagnose the error, then regenerate candidates from what the artifact is.

`serveasy fix` first asks this module. It reads the deployment record (metadata.json), inspects the
artifact again, and builds the same candidate code `deploy` would (templates, then the ladder). Each
candidate is validated by the caller; the first that passes is spliced into definition.py. The LLM
is only the last resort, for what understanding the artifact cannot settle.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from serveasy.cli.core.agent import GeneratedCode

# error pattern -> plain advice. Matched in order; every match is shown.
_HINTS: list[tuple[str, str]] = [
    (r"No module named '([\w\.]+)'", "The model needs the package `{0}`, which is not installed here. Install it (`pip install {pip}`) and re-run."),
    (r"Can't get attribute '(\w+)' on <module '([\w\.]+)'",
     "The pickle refers to your class `{0}` in module `{1}`. Put that module on PYTHONPATH (or re-save the model from an importable module), then re-run."),
    (r"X has (\d+) features, but \w+ is expecting (\d+) features",
     "The model expects {1} features but the sample input has {0}. Use a sample with {1} values."),
    (r"Expected 2D array|Reshape your data", "The model wants a 2D batch. The generated code wraps one row; check the sample has the right shape."),
    (r"feature names", "The model was trained on a DataFrame: send an object with the training column names, e.g. {\"age\": 30, ...}."),
    (r"numpy\._core|numpy\.core", "The artifact was saved with a different NumPy major version. Re-save it, or install the NumPy version that wrote it."),
    (r"unsupported pickle protocol|STACK_GLOBAL|invalid load key", "The file is not a pickle this Python can read (wrong Python version, or not a pickle at all)."),
    (r"weights_only|WeightsUnpickler", "PyTorch refused to load a full pickled model with weights_only. Export TorchScript (`torch.jit.save`) or ONNX, which load without running code."),
    (r"CUDA|cuda", "The model was saved on a GPU. It is loaded with map_location=cpu here; if your code moves it to cuda, use --device cpu."),
    (r"InconsistentVersionWarning|version .* when using version", "The model was saved by a different library version than the one installed. Install the version that trained it."),
    (r"JSON serialisable|not JSON serializable", "The prediction is a type JSON cannot hold. The generated code converts arrays and scalars; a custom object needs converting by hand."),
]

_PIP_NAMES = {"sklearn": "scikit-learn", "cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml", "skimage": "scikit-image"}


def diagnose(error: str | None) -> list[str]:
    """Advice for the error text, from a fixed table. Empty when nothing matches."""
    out: list[str] = []
    for pattern, advice in _HINTS:
        m = re.search(pattern, error or "")
        if not m:
            continue
        groups = list(m.groups())
        pip = _PIP_NAMES.get((groups[0] if groups else "").split(".")[0], (groups[0] if groups else "").split(".")[0])
        out.append(advice.format(*groups, pip=pip))
    return out


def candidates_for(model_dir: str | Path) -> tuple[list[GeneratedCode], str]:
    """Candidate code for a deployed model, plus a note on where it came from or why there is none."""
    model_dir = Path(model_dir)
    record_path = model_dir / "metadata.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [], "no metadata.json, so the artifact cannot be identified"
    artifact = model_dir / str((record.get("artifact") or {}).get("file") or "")
    if not artifact.exists():
        return [], f"the artifact {artifact.name or '(unknown)'} is not in {model_dir}"

    from serveasy.cli.core.inspector import inspect_artifact
    from serveasy.cli.core.templates import deterministic_code, ladder

    # A model that validated at deploy time was loaded with the owner's consent; one that did not is
    # inspected statically only.
    meta = inspect_artifact(str(artifact), allow_load=bool(record.get("validated")))
    dest = str(artifact.resolve())
    first = deterministic_code(meta, dest)
    found = ([first] if first else []) + ladder(meta, dest, exclude=first)
    if not found:
        return [], f"no template or candidate fits a {meta.framework} artifact"
    return found, f"{len(found)} candidate(s) built from the {meta.framework} artifact"


# ── reading the outcome of a failed validation ─────────────────────────────────────────────────
def brief(error: str | None) -> str:
    """One line for a traceback: the exception, and the function of definition.py it came from."""
    lines = [l for l in (error or "").strip().splitlines() if l.strip()]
    if not lines:
        return "unknown error"
    exc = lines[-1].strip()
    where = None
    for l in lines:
        m = re.search(r'definition\.py", line (\d+), in (\w+)', l)
        if m:
            where = f"{m.group(2)}() line {m.group(1)}"
    return f"{exc}" + (f"  [in {where}]" if where else "")


def failed_in_load(error: str | None) -> bool:
    """True when the traceback shows the failure inside load(): every candidate shares that load(), so
    trying another predict() body cannot help."""
    return bool(re.search(r'definition\.py", line \d+, in load\b', error or ""))


_READABLE_FORMATS = ("pickle", "joblib", "onnx", "pytorch", "safetensors", "xgboost_native", "lightgbm_native",
                     "catboost_native", "keras")


def why_unreadable(meta, artifact_path: str) -> str | None:
    """Why this is not a model that can be served, or None. Only for what is certainly broken: an empty
    file or folder, or a file in a model format that cannot be read. A readable file in a format with
    no template is not refused: it gets a scaffold the user finishes."""
    rf = meta.raw_facts or {}
    if rf.get("deserialization_skipped") or rf.get("blocked"):
        return None
    p = Path(artifact_path)
    if p.is_file() and p.stat().st_size == 0:
        return "the file is empty"
    if p.is_dir() and not any(p.iterdir()):
        return "the folder is empty"
    fw = str(meta.framework) if meta.framework is not None else "unknown"
    if fw in ("unknown", "None", ""):
        errors = [e for e in rf.get("errors", []) if e.get("layer") != "structural"]
        if errors and rf.get("format") in _READABLE_FORMATS:
            return f"it is not a readable {rf.get('format')} file ({str(errors[0].get('error'))[:200]})"
    return None
