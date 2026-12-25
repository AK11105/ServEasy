"""A deployment package: one folder (and zip) that holds everything needed to serve a model elsewhere.

    dist/<name>-<version>/
        models/<name>/<version>/definition.py      what `serveasy deploy` wrote
        models/<name>/<version>/<artifact>         the model file or folder
        models/<name>/<version>/metadata.json
        models/routes.json                         this version, routed statically
        requirements.txt                           serveasy plus the framework, pinned to what validated it
        manifest.json                              names, versions, file hashes
        README.md                                  how to run it

The package needs no network and no LLM to build. Adapters (docker, modal, ...) turn it into the
files a platform expects; see `serveasy.targets.base`.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from serveasy.config.paths import models_dir

# framework -> (import name -> distribution name) that its definition.py imports at runtime
_FRAMEWORK_DISTS: dict[str, list[str]] = {
    "sklearn": ["scikit-learn", "joblib", "numpy", "pandas"],
    "xgboost": ["xgboost", "joblib", "numpy", "pandas", "scikit-learn"],
    "lightgbm": ["lightgbm", "joblib", "numpy", "pandas", "scikit-learn"],
    "catboost": ["catboost", "joblib", "numpy", "pandas"],
    "onnx": ["onnxruntime", "numpy"],
    "pytorch": ["torch", "numpy"],
    "transformers": ["transformers", "torch", "numpy"],
    "sentence_transformers": ["sentence-transformers", "torch", "numpy"],
    "safetensors": ["safetensors", "torch"],
}


@dataclass
class Package:
    root: Path
    name: str
    version: str
    manifest: dict
    zip_path: Path | None = None

    @property
    def model_dir(self) -> Path:
        return self.root / "models" / self.name / self.version

    @property
    def requirements(self) -> list[str]:
        return list(self.manifest.get("requirements", []))

    @property
    def framework(self) -> str | None:
        return self.manifest.get("framework")


def installed_version(dist: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception:
        return None


def requirements_for(framework: str | None, extra: list[str] | None = None) -> list[str]:
    """`serveasy` plus what the framework needs, pinned to the versions installed here (the ones that validated it)."""
    out = ["serveasy"]
    seen = {"serveasy"}
    for dist in list(_FRAMEWORK_DISTS.get(framework or "", [])) + list(extra or []):
        if dist in seen:
            continue
        seen.add(dist)
        v = installed_version(dist)
        out.append(f"{dist}=={v}" if v else dist)
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _relative_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


_README = """\
# {name} {version}

Packaged by ServEasy on {when}. Framework: {framework}.

## Run it

    pip install -r requirements.txt
    serveasy serve --models-dir models --port 8000

Then:

    curl -X POST http://localhost:8000/predict \\
      -H "X-API-Key: dev-key" -H "Content-Type: application/json" \\
      -d '{{"model": "{name}", "version": "{version}", "data": {sample}}}'

`dev-key` is a development key. Set real keys before exposing the server.

## What is in here

{files}

`manifest.json` lists every file with its SHA-256, so a copy can be checked against the original.
"""


def build_package(
    name: str,
    version: str,
    *,
    models_root: str | Path | None = None,
    out_dir: str | Path = "dist",
    make_zip: bool = True,
) -> Package:
    """Build dist/<name>-<version>/ (and .zip) from a model deployed with `serveasy deploy`."""
    src = models_dir(models_root) / name / version
    if not (src / "definition.py").is_file():
        raise FileNotFoundError(f"No deployed model {name}:{version} under {models_dir(models_root)}")

    root = Path(out_dir) / f"{name}-{version}"
    if root.exists():
        shutil.rmtree(root)
    dest = root / "models" / name / version
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    record: dict = {}
    try:
        record = json.loads((src / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    framework = record.get("framework")

    (root / "models" / "routes.json").write_text(
        json.dumps({name: {"strategy": "static", "version": version}}, indent=2), encoding="utf-8"
    )
    requirements = requirements_for(framework)
    (root / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")

    files = [p for p in _relative_files(root)]
    manifest = {
        "schema": 1,
        "name": name,
        "version": version,
        "framework": framework,
        "generated_by": record.get("generated_by"),
        "validated": record.get("validated"),
        "device": record.get("device"),
        "sample_input": record.get("sample_input"),
        "requirements": requirements,
        "entrypoint": "serveasy serve --models-dir models --port 8000",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "files": {str(p.relative_to(root)).replace("\\", "/"): _sha256(p) for p in files},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sample = record.get("sample_input")
    (root / "README.md").write_text(
        _README.format(
            name=name, version=version, framework=framework or "unknown",
            when=manifest["created_at"][:10], sample=sample if sample is not None else "null",
            files="\n".join(f"- `{k}`" for k in manifest["files"]),
        ),
        encoding="utf-8",
    )

    pkg = Package(root=root, name=name, version=version, manifest=manifest)
    if make_zip:
        zip_path = root.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in _relative_files(root):
                z.write(p, f"{root.name}/{p.relative_to(root).as_posix()}")
        pkg.zip_path = zip_path
    return pkg


def verify_package(root: str | Path) -> list[str]:
    """Problems found comparing a package folder with its manifest (empty list = intact)."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    problems = []
    for rel, digest in manifest["files"].items():
        p = root / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
        elif _sha256(p) != digest:
            problems.append(f"changed: {rel}")
    return problems
