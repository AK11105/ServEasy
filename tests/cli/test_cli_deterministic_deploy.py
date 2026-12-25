"""Deploy without an LLM: templates, safe decline, --yes without a sample input."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from serveasy.cli.core.inspector import ArtifactMetadata, FieldValue
from serveasy.cli.core.templates import deterministic_code, suggest_sample_input
from serveasy.cli.core.validator import build_definition_source, validate_pipeline

from conftest import FIXTURE  # one definition, in tests/conftest.py


def _meta(framework, hierarchy=None, features=None, facts=None):
    return ArtifactMetadata(
        framework=FieldValue(framework, "extractor", "high"), class_name="X",
        class_hierarchy=hierarchy or [], input_hint="x", output_hint="y",
        feature_count=features, class_labels=None, artifact_path="a", artifact_size_mb=0.1,
        raw_facts=facts or {},
    )


def test_sklearn_text_pipeline_template_validates_against_real_artifact(tmp_path):
    meta = _meta("sklearn", ["TfidfVectorizer", "LogisticRegression"])
    code = deterministic_code(meta, str(FIXTURE))
    source = build_definition_source(meta, "s", "v1", code.load_body, code.predict_body)
    res = validate_pipeline(source, "this movie was great", tmp_path)
    assert res.success, res.error
    assert res.output in (0, 1)


def test_tabular_template_accepts_list_and_dict(tmp_path):
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    X = pd.DataFrame({"a": [0.0, 1, 2, 3], "b": [1.0, 0, 1, 0]})
    model = LogisticRegression().fit(X, [0, 0, 1, 1])
    art = tmp_path / "tab.joblib"
    joblib.dump(model, art)
    meta = _meta("sklearn", ["LogisticRegression"], features=2)
    code = deterministic_code(meta, str(art))
    source = build_definition_source(meta, "t", "v1", code.load_body, code.predict_body)
    (tmp_path / "d1").mkdir(); (tmp_path / "d2").mkdir()
    assert validate_pipeline(source, {"a": 3.0, "b": 0.0}, tmp_path / "d1").success
    assert validate_pipeline(source, [3.0, 0.0], tmp_path / "d2").success


def test_unknown_framework_has_no_template():
    assert deterministic_code(_meta("pytorch"), "m.pt") is None
    assert deterministic_code(_meta("unknown"), "m.bin") is None


def test_templates_exist_for_the_supported_frameworks():
    for fw in ("sklearn", "xgboost", "lightgbm", "catboost", "onnx", "sentence_transformers"):
        code = deterministic_code(_meta(fw, ["X"]), "model.bin")
        assert code and "def load(self)" in code.load_body and "def predict(self, x)" in code.predict_body
        compile(code.load_body, "load", "exec"); compile(code.predict_body, "predict", "exec")


def test_suggested_sample_inputs():
    assert suggest_sample_input(_meta("sklearn", ["TfidfVectorizer", "X"])).startswith('"')
    assert suggest_sample_input(_meta("xgboost", features=3)) == "[0.0, 0.0, 0.0]"
    assert suggest_sample_input(_meta("pytorch")) is None


def test_yes_without_sample_input_deploys_sklearn_text_model_without_llm(monkeypatch, tmp_path):
    from serveasy.cli.commands.deploy import run_deploy
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    models = tmp_path / "models"
    monkeypatch.setenv("MODELS_DIR", str(models))
    run_deploy(str(FIXTURE), name="s", version="v1", device="cpu", routing="static", yes=True)
    assert (models / "s" / "v1" / "definition.py").exists()
    assert json.loads((models / "routes.json").read_text())["s"] == {"strategy": "static", "version": "v1"}


class _MyOwnModel:
    """A pickled instance of this imports this test module: not a known ML library."""
    def predict(self, x):
        return 1


def test_declined_deserialization_writes_scaffold_and_never_loads_artifact(monkeypatch, tmp_path):
    import pickle
    from serveasy.cli.commands.deploy import run_deploy
    art = tmp_path / "mine.pkl"
    art.write_bytes(pickle.dumps(_MyOwnModel()))
    models = tmp_path / "models"
    monkeypatch.setenv("MODELS_DIR", str(models))
    monkeypatch.setattr("serveasy.cli.commands.deploy._is_interactive", lambda: False)
    called = []
    monkeypatch.setattr("serveasy.cli.commands.deploy.validate_pipeline", lambda *a, **k: called.append(1))
    run_deploy(str(art), name="s", version="v1", device="cpu", routing="static", sample_input="x")
    assert not called
    assert "NotImplementedError" in (models / "s" / "v1" / "definition.py").read_text()


def test_known_library_pickle_loads_without_asking(monkeypatch, tmp_path):
    from serveasy.cli.commands.deploy import run_deploy
    models = tmp_path / "models"
    monkeypatch.setenv("MODELS_DIR", str(models))
    monkeypatch.setattr("serveasy.cli.commands.deploy._is_interactive", lambda: False)
    run_deploy(str(FIXTURE), name="s", version="v1", device="cpu", routing="static", sample_input='"great"')
    assert "predict([x])" in (models / "s" / "v1" / "definition.py").read_text()


def test_no_template_and_no_ai_writes_scaffold(monkeypatch, tmp_path):
    from serveasy.cli.commands.deploy import run_deploy
    models = tmp_path / "models"
    monkeypatch.setenv("MODELS_DIR", str(models))
    meta = _meta("pytorch", ["Net"])
    monkeypatch.setattr("serveasy.cli.commands.deploy.inspect_artifact", lambda p, **kw: meta)
    run_deploy(str(FIXTURE), name="m", version="v1", device="cpu", routing="static", sample_input="[1]", yes=True)
    assert "NotImplementedError" in (models / "m" / "v1" / "definition.py").read_text()


def test_unrecognised_extension_pickle_is_not_loaded_without_allow_load(tmp_path):
    from serveasy.cli.core.inspector import inspect_artifact
    marker = tmp_path / "MARKER"
    import pickle

    class Bomb:
        def __reduce__(self):
            return (marker.write_text, ("executed",))

    art = tmp_path / "artifact.bin"
    art.write_bytes(pickle.dumps(Bomb(), protocol=2))
    inspect_artifact(str(art), allow_load=False)
    assert not marker.exists()
