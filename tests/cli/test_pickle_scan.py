"""Static pickle analysis: what a file imports is read, never run."""
from __future__ import annotations

import os
import pickle
import zipfile

import numpy as np
import pytest

from serveasy.cli.core import pickle_scan as ps
from serveasy.cli.core.components import flatten_sklearn, kind_of, summarise
from serveasy.cli.core.inspector import inspect_artifact

FIXTURE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "fixtures", "sentiment.pkl")


def _custom_function(x):          # module-level so a pipeline can pickle a reference to it
    return x


class _Mine:
    pass


def test_known_sklearn_pickle_is_known_and_readable_without_importing_sklearn():
    scan = ps.scan_file(FIXTURE)
    assert scan["verdict"] == "known"
    assert scan["root"] == "sklearn.pipeline.Pipeline"
    facts = scan["facts"]
    assert facts["pipeline_steps"] == ["TfidfVectorizer", "LogisticRegression"]
    assert facts["n_features_in"] == 6 and facts["classes"] == [0, 1]
    assert facts["component_classes"][-1] == "LogisticRegression"
    assert ps.framework_of(scan) == "sklearn"


def test_joblib_with_numpy_arrays_is_read(tmp_path):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    X = np.random.RandomState(0).rand(40, 5)
    model = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, (X[:, 0] > 0.5).astype(int))
    path = tmp_path / "rf.joblib"
    joblib.dump(model, path)
    scan = ps.scan_file(str(path))
    assert scan["verdict"] == "known" and scan["container"] == "joblib"
    assert scan["facts"]["class_name"] == "RandomForestClassifier"
    assert scan["facts"]["n_features_in"] == 5


def test_your_own_class_is_unknown(tmp_path):
    path = tmp_path / "mine.pkl"
    path.write_bytes(pickle.dumps(_Mine()))
    scan = ps.scan_file(str(path))
    assert scan["verdict"] == "unknown"
    assert any(g.endswith("_Mine") for g in scan["unknown"])


@pytest.mark.parametrize("payload", ["system", "eval", "subprocess"])
def test_dangerous_imports_are_flagged_and_never_run(tmp_path, monkeypatch, payload):
    marker = tmp_path / "PWNED"
    monkeypatch.chdir(tmp_path)

    class Evil:
        def __reduce__(self):
            if payload == "system":
                return (os.system, (f"echo x > {marker}",))
            if payload == "eval":
                return (eval, (f"open(r'{marker}', 'w').write('x')",))
            import subprocess
            return (subprocess.call, (f"echo x > {marker}",))

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(Evil()))
    scan = ps.scan_file(str(path))
    assert scan["verdict"] == "dangerous" and scan["dangerous"]
    assert not marker.exists()


def test_garbage_is_unreadable_not_a_crash(tmp_path):
    path = tmp_path / "junk.pkl"
    path.write_bytes(b"this is not a pickle at all")
    scan = ps.scan_file(str(path))
    assert scan["verdict"] == "unreadable" and scan["error"]


def test_classify_global_rules():
    assert ps.classify_global("sklearn.linear_model._logistic", "LogisticRegression") == "known"
    assert ps.classify_global("sklearn.datasets", "fetch_openml") == "dangerous"
    assert ps.classify_global("numpy", "load") == "dangerous"
    assert ps.classify_global("builtins", "eval") == "dangerous"
    assert ps.classify_global("builtins", "set") == "known"
    assert ps.classify_global("my_package.models", "Net") == "unknown"
    assert ps.classify_global("os", "system") == "dangerous"
    assert ps.classify_global("pandas.io.pickle", "read_pickle") == "dangerous"


# ---- PyTorch zips ---------------------------------------------------------------------------------------

torch = pytest.importorskip("torch")


def test_torch_state_dict_full_model_and_torchscript_are_told_apart(tmp_path):
    net = torch.nn.Sequential(torch.nn.Linear(3, 2))
    sd = tmp_path / "sd.pt"
    torch.save(net.state_dict(), sd)
    assert ps.torch_layout(ps.scan_file(str(sd)))["load_format"] == "state_dict"

    full = tmp_path / "full.pt"
    torch.save(net, full)
    layout = ps.torch_layout(ps.scan_file(str(full)))
    assert layout["load_format"] == "full_model"
    assert any("Linear" in c or "Sequential" in c for c in layout["model_classes"])

    scripted = tmp_path / "ts.pt"
    torch.jit.script(net).save(str(scripted))
    assert ps.torch_layout(ps.scan_file(str(scripted)))["load_format"] == "torchscript"


def test_inspecting_a_full_model_does_not_error_and_reports_its_classes(tmp_path):
    net = torch.nn.Sequential(torch.nn.Linear(3, 2))
    full = tmp_path / "full.pt"
    torch.save(net, full)
    meta = inspect_artifact(str(full), allow_load=True)
    assert str(meta.framework) == "pytorch"
    assert meta.raw_facts["load_format"] == "full_model"
    assert not meta.inspection_errors


# ---- inspector gate -------------------------------------------------------------------------------------

def test_inspector_loads_known_libs_without_allow_load():
    meta = inspect_artifact(FIXTURE, allow_load=False)
    assert meta.raw_facts["auto_allowed"] is True and not meta.raw_facts["deserialization_skipped"]
    assert str(meta.framework) == "sklearn"


def test_inspector_refuses_dangerous_even_with_allow_load(tmp_path, monkeypatch):
    marker = tmp_path / "PWNED"
    monkeypatch.chdir(tmp_path)

    class Evil:
        def __reduce__(self):
            return (os.system, (f"echo x > {marker}",))

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(Evil()))
    meta = inspect_artifact(str(path), allow_load=True)
    assert meta.raw_facts["blocked"] == "dangerous"
    assert not marker.exists()


def test_unknown_pickle_gives_static_facts_without_loading(tmp_path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    X = np.random.RandomState(1).rand(30, 4)
    pipe = Pipeline([("f", FunctionTransformer(_custom_function)), ("clf", LogisticRegression())])
    pipe.fit(X, (X[:, 0] > 0.5).astype(int))
    path = tmp_path / "custom.pkl"
    path.write_bytes(pickle.dumps(pipe))
    meta = inspect_artifact(str(path), allow_load=False)
    assert meta.raw_facts["deserialization_skipped"] is True
    assert meta.raw_facts["inspection_mode"] == "static"
    assert str(meta.framework) == "sklearn"
    assert meta.feature_count == 4
    assert meta.raw_facts["scan"]["verdict"] == "unknown"


def test_deploy_blocks_dangerous_pickle(tmp_path, monkeypatch):
    from serveasy.cli.commands.deploy import run_deploy
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.chdir(tmp_path)

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo x > PWNED",))

    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(SystemExit) as e:
        run_deploy(str(path), name="e", version="v1", device="cpu", routing="static", sample_input="1", yes=True)
    assert e.value.code == 1
    assert not (tmp_path / "PWNED").exists()
    assert not (tmp_path / "models" / "e").exists()


def test_deploy_declined_unknown_pickle_with_a_template_is_written_unvalidated(tmp_path, monkeypatch):
    import json
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    from serveasy.cli.commands.deploy import run_deploy
    X = np.random.RandomState(1).rand(30, 4)
    pipe = Pipeline([("f", FunctionTransformer(_custom_function)), ("clf", LogisticRegression())])
    pipe.fit(X, (X[:, 0] > 0.5).astype(int))
    path = tmp_path / "custom.pkl"
    path.write_bytes(pickle.dumps(pipe))
    models = tmp_path / "models"
    monkeypatch.setenv("MODELS_DIR", str(models))
    monkeypatch.setattr("serveasy.cli.commands.deploy._is_interactive", lambda: False)
    called = []
    monkeypatch.setattr("serveasy.cli.commands.deploy.validate_pipeline", lambda *a, **k: called.append(1))
    run_deploy(str(path), name="c", version="v1", device="cpu", routing="static", sample_input="[0.1, 0.2, 0.3, 0.4]")
    assert not called                                   # nothing was loaded to validate
    record = json.loads((models / "c" / "v1" / "metadata.json").read_text())
    assert record["validated"] is False and record["generated_by"] == "template"
    assert "predict" in (models / "c" / "v1" / "definition.py").read_text()


# ---- components -----------------------------------------------------------------------------------------

def test_components_text_pipeline_is_embedded():
    out = summarise({"framework": "sklearn", "pipeline_steps": ["TfidfVectorizer", "LogisticRegression"]})
    assert out["level"] == "embedded"
    assert out["components"][0] == {"kind": "vectorizer", "class": "TfidfVectorizer"}


def test_components_bare_tabular_model_warns():
    out = summarise({"framework": "sklearn", "pipeline_steps": ["RandomForestClassifier"], "n_features_in": 5})
    assert out["level"] == "none" and out["warnings"]


def test_components_scaler_then_model_is_embedded_no_warning():
    out = summarise({"framework": "sklearn", "pipeline_steps": ["StandardScaler", "SVC"], "n_features_in": 3})
    assert out["level"] == "embedded" and not out["warnings"]


def test_flatten_sklearn_walks_column_transformers():
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    pipe = Pipeline([
        ("ct", ColumnTransformer([("n", StandardScaler(), [0]), ("c", OneHotEncoder(), [1])])),
        ("clf", LogisticRegression()),
    ])
    names = flatten_sklearn(pipe)
    assert names[0] == "Pipeline" and "ColumnTransformer" in names
    assert {"StandardScaler", "OneHotEncoder", "LogisticRegression"} <= set(names)
    assert kind_of("OneHotEncoder") == "encoder"


def test_components_for_a_hugging_face_directory():
    out = summarise({"framework": "transformers", "is_directory": True,
                     "directory_files": ["config.json", "tokenizer.json", "model.safetensors"]})
    assert out["level"] == "embedded"
