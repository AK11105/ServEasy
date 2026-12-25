"""File writer and routing patcher for the deploy command — Phase 5."""
from __future__ import annotations

import ast
import shutil
from pathlib import Path

from serveasy.config.paths import models_dir
from serveasy.cli.core.inspector import ArtifactMetadata
from serveasy.cli.core.prompts import DeployAnswers
from serveasy.cli.core.validator import build_definition_source
from serveasy.services import deploy_metadata

_ROUTING_PATH = Path("serveasy/config/routing.py")


def _routing_entry(name: str, version: str, strategy: str) -> str:
    """Return the routing dict literal for the given strategy."""
    if strategy == "static":
        return (
            f'    "{name}": {{\n'
            f'        "strategy": "static",\n'
            f'        "version": "{version}",\n'
            f'    }},\n'
        )
    if strategy == "canary":
        return (
            f'    "{name}": {{\n'
            f'        "strategy": "canary",\n'
            f'        "primary": "{version}",\n'
            f'        "canary": "{version}",\n'
            f'        "canary_percent": 10,\n'
            f'    }},\n'
        )
    # ab
    return (
        f'    "{name}": {{\n'
        f'        "strategy": "ab",\n'
        f'        "variants": {{"{version}": 100}},\n'
        f'    }},\n'
    )


def _patch_routing(routing_path: Path, name: str, version: str, strategy: str) -> None:
    """
    Patch ROUTES in routing.py.
    - If the model name already exists, replace its entry (idempotent).
    - Otherwise append a new entry inside the ROUTES dict.
    Uses AST to locate the dict, then string surgery to insert/replace.
    """
    source = routing_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Find the ROUTES assignment
    routes_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "ROUTES":
                    routes_node = node.value
                    break

    if routes_node is None:
        raise ValueError("Could not find ROUTES dict in routing.py")

    new_entry = _routing_entry(name, version, strategy)

    # Check if the model name already exists as a key
    existing_key_node = None
    for knode in routes_node.keys:
        if isinstance(knode, ast.Constant) and knode.value == name:
            existing_key_node = knode
            break

    lines = source.splitlines(keepends=True)

    if existing_key_node is not None:
        # Find the corresponding value node to determine the span to replace
        idx = routes_node.keys.index(existing_key_node)
        val_node = routes_node.values[idx]

        # The entry spans from the key line to the end of the value node
        key_line = existing_key_node.lineno - 1   # 0-indexed
        val_end_line = val_node.end_lineno         # 1-indexed, inclusive

        # Walk back from val_end_line to include the trailing comma/newline
        end_idx = val_end_line  # 0-indexed exclusive = val_end_line
        # Include a trailing comma line if present
        if end_idx < len(lines) and lines[end_idx].strip() in (",", "},"):
            end_idx += 1

        print(f"  (Replacing existing routing entry for {name!r})")
        lines[key_line:end_idx] = [new_entry]
    else:
        # Append before the closing brace of ROUTES
        close_line = routes_node.end_lineno - 1  # 0-indexed
        lines.insert(close_line, new_entry)

    routing_path.write_text("".join(lines), encoding="utf-8")

    # Verify the result is valid Python
    try:
        ast.parse("".join(lines))
    except SyntaxError as e:
        raise ValueError(f"routing.py is invalid after patch: {e}") from e


def _sample_as_json(sample_input) -> str:
    """The sample input as it should appear in a JSON request body."""
    import json
    if sample_input is None:
        return "null"
    from serveasy.cli.core.sample_input import parse_sample_input
    try:
        return json.dumps(parse_sample_input(sample_input))
    except Exception:
        return json.dumps(str(sample_input))


def _write_routing(routing_path: Path | None, name: str, version: str, strategy: str) -> Path:
    """
    Record the routing rule for a deployment.
    Default: the routes data file next to the models (see serveasy/services/routing_store.py).
    An explicit routing_path (a Python file holding a ROUTES dict) is still patched in place.
    """
    if routing_path is not None:
        _patch_routing(routing_path, name, version, strategy)
        return routing_path
    from serveasy.config.routing import ROUTES
    from serveasy.services import routing_store
    notes: list[str] = []

    def make(stored: dict | None) -> dict:
        entry, note = routing_store.build_entry(version, strategy, stored or ROUTES.get(name))
        if note:
            notes.append(note)
        return entry

    target = routing_store.update(name, make)
    for note in notes:
        print(f"  (Note: {note})")
    return target


def _copy_artifact(src: str, dest: Path) -> None:
    """Copy a file, or a whole model directory (Hugging Face / sentence-transformers folders)."""
    if Path(src).is_dir():
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
    else:
        shutil.copy2(src, dest)


def write_deployment(
    meta: ArtifactMetadata,
    answers: DeployAnswers,
    artifact_path: str,
    load_body: str,
    predict_body: str,
    *,
    models_root: str | None = None,
    routing_path: Path | None = None,
    generated_by: str = "template",
    validated: bool = True,
) -> None:
    """
    Write all deployment files:
    1. mkdir models/<name>/<version>/
    2. Copy artifact
    3. Write definition.py
    4. Record the routing rule (routes data file next to the models)
    5. Print the test curl command
    """
    dest_dir = models_dir(models_root) / answers.name / answers.version
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Copy artifact
    artifact_filename = Path(artifact_path).name
    dest_artifact = dest_dir / artifact_filename
    _copy_artifact(artifact_path, dest_artifact)

    artifact_dest = str(dest_artifact)
    abs_path = str(Path(artifact_path).resolve())

    source = build_definition_source(
        meta,
        name=answers.name,
        version=answers.version,
        load_body=load_body,
        predict_body=predict_body,
    )

    # Replace every occurrence of the validation-time absolute path with the
    # deployment path. Cover both forward-slash and backslash variants.
    for variant in (abs_path, abs_path.replace("\\", "/"), abs_path.replace("/", "\\")):
        source = source.replace(variant, artifact_dest)

    definition_path = dest_dir / "definition.py"
    definition_path.write_text(source, encoding="utf-8")
    deploy_metadata.write(dest_dir, deploy_metadata.build(meta, answers, dest_artifact, generated_by, validated))

    routing_target = _write_routing(routing_path, answers.name, answers.version, answers.routing)

    print(f"\nDone. Written:")
    print(f"  {dest_dir}/definition.py")
    print(f"  {dest_dir}/{deploy_metadata.FILE}")
    print(f"  {dest_dir}/{artifact_filename}")
    print(f"  {routing_target}  [updated]")
    print(f"\nA running server picks the model up on its first request (no restart needed).")
    print(f"\nTest it:")
    print(
        f"  curl -X POST http://localhost:8000/predict \\\n"
        f"    -H \"X-API-Key: dev-key\" \\\n"
        f"    -H \"Content-Type: application/json\" \\\n"
        f"    -d '{{\"model\": \"{answers.name}\", \"version\": \"{answers.version}\", "
        f"\"data\": {_sample_as_json(answers.sample_input)}}}'"
    )


_SCAFFOLD_TEMPLATE = """\
from serveasy.domain.models.base import BaseModel
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
from serveasy.domain.pipelines.base import InferencePipeline

MODEL_NAME = {name!r}
MODEL_VERSION = {version!r}

# Framework detected: {framework}
# Class: {class_name}
# Input hint: {input_hint}
# Output hint: {output_hint}

class _GeneratedModel(BaseModel):
    def load(self) -> None:
        # TODO: load your model artifact here
        # Artifact path: {artifact_path}
        raise NotImplementedError("Complete this load() method before deploying.")

    def predict(self, x):
        # TODO: run inference and return a plain Python type (int, float, str, list)
        raise NotImplementedError("Complete this predict() method before deploying.")


def build_pipeline() -> InferencePipeline:
    model = _GeneratedModel()
    model.load()
    return InferencePipeline(
        preprocessor=IdentityPreprocessor(),
        model=model,
        postprocessor=IdentityPostprocessor(),
    )
"""


def write_scaffold(
    meta: "ArtifactMetadata",
    answers: "DeployAnswers",
    artifact_path: str,
    *,
    models_root: str | None = None,
    routing_path: Path | None = None,
) -> None:
    """
    Write a scaffold definition.py with TODO comments when generation fails
    or the framework is unrecognised.  The file is valid Python but raises
    NotImplementedError at runtime until the developer fills in the TODOs.
    """
    dest_dir = models_dir(models_root) / answers.name / answers.version
    dest_dir.mkdir(parents=True, exist_ok=True)

    artifact_filename = Path(artifact_path).name
    dest_artifact = dest_dir / artifact_filename
    _copy_artifact(artifact_path, dest_artifact)

    _unk = "unknown"
    source = _SCAFFOLD_TEMPLATE.format(
        name=answers.name,
        version=answers.version,
        framework=meta.framework or _unk,
        class_name=meta.class_name or _unk,
        input_hint=meta.input_hint or _unk,
        output_hint=meta.output_hint or _unk,
        artifact_path=str(dest_artifact),
    )

    definition_path = dest_dir / "definition.py"
    definition_path.write_text(source, encoding="utf-8")
    deploy_metadata.write(dest_dir, deploy_metadata.build(meta, answers, dest_artifact, "scaffold", validated=False))

    routing_target = _write_routing(routing_path, answers.name, answers.version, answers.routing)

    print("\nScaffold written. Complete the TODOs before deploying.")
    print(f"  {dest_dir}/definition.py  [scaffold — fill in load() and predict()]")
    print(f"  {dest_dir}/{artifact_filename}")
    print(f"  {routing_target}  [updated]")
