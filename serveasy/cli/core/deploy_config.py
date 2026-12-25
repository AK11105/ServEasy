"""deploy.yaml: the deployment answers kept in a file, so `serveasy deploy` is repeatable.

    artifact: models/sentiment.pkl
    name: sentiment
    version: v3          # optional: next free version when omitted
    device: cpu
    routing: static
    sample_input: '"great film"'
    allow_load: false
    ai: false

Command-line flags win over the file.
"""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_FILE = "deploy.yaml"

_TYPES: dict[str, type | tuple] = {
    "artifact": str, "name": str, "version": (str, int, float), "device": str, "routing": str, "sample_input": (str, list, dict, int, float),
    "framework": str, "allow_load": bool, "ai": bool, "target": str, "mode": str, "allow_dangerous": bool,
}
_CHOICES = {
    "device": ("cpu", "gpu"), "routing": ("static", "canary", "ab"), "mode": ("local", "lan", "public"),
    "framework": ("sklearn", "pytorch", "transformers", "xgboost", "lightgbm", "catboost", "onnx", "sentence_transformers"),
}


def load_config(path: str | Path) -> dict:
    import yaml
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{p} not found. Create one with `serveasy init <artifact>`.")
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ValueError(f"{p} is not valid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{p} must be a mapping of keys to values.")
    unknown = sorted(set(data) - set(_TYPES))
    if unknown:
        raise ValueError(f"{p}: unknown key(s) {', '.join(unknown)}. Allowed: {', '.join(sorted(_TYPES))}")
    for key, value in data.items():
        if value is None:
            continue
        if not isinstance(value, _TYPES[key]) or (isinstance(value, bool) and _TYPES[key] is not bool):
            raise ValueError(f"{p}: {key} has the wrong type ({type(value).__name__})")
        if key in _CHOICES and value not in _CHOICES[key]:
            raise ValueError(f"{p}: {key} must be one of {', '.join(_CHOICES[key])} (got {value!r})")
    data = {k: v for k, v in data.items() if v is not None}
    if "sample_input" in data and not isinstance(data["sample_input"], str):
        data["sample_input"] = json.dumps(data["sample_input"])
    if "version" in data:
        data["version"] = str(data["version"])
    base = p.parent
    if "artifact" in data and not Path(data["artifact"]).is_absolute():
        data["artifact"] = str((base / data["artifact"]).resolve())
    return data


_TEMPLATE = """\
# ServEasy deployment. Run it with:  serveasy deploy
artifact: {artifact}
name: {name}
version: {version}          # leave out to use the next free version
device: {device}            # cpu | gpu
routing: {routing}          # static | canary | ab
{sample_line}
{framework_line}
allow_load: false           # true lets the CLI load pickles that import your own classes
ai: false                   # true asks an LLM to write the code (needs GROQ_API_KEY)
"""


def render_config(*, artifact: str, name: str, version: str, device: str, routing: str,
                  sample_input: str | None, framework: str | None) -> str:
    sample_line = (f"sample_input: {json.dumps(sample_input)}" if sample_input is not None
                   else "# sample_input: '[0.1, 0.2]'   # a JSON input the model accepts")
    framework_line = f"framework: {framework}" if framework else "# framework: sklearn   # only to override detection"
    return _TEMPLATE.format(
        artifact=json.dumps(artifact), name=name, version=version, device=device, routing=routing,
        sample_line=sample_line, framework_line=framework_line,
    )
