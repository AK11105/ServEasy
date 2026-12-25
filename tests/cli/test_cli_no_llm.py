"""Understanding the artifact well enough that the LLM is optional.

Nothing here has a GROQ_API_KEY or a network: custom classes, native xgboost/lightgbm files,
the candidate ladder, and `fix` all work from what the artifact is.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT
from serveasy.cli.core import repair
from serveasy.cli.core.inspector import ArtifactMetadata
from serveasy.cli.core.templates import deterministic_code, ladder


def _meta(**raw) -> ArtifactMetadata:
    return ArtifactMetadata(
        framework="generic", class_name="X", class_hierarchy=["X"], input_hint=None, output_hint=None,
        feature_count=raw.pop("feature_count", None), class_labels=None, artifact_path="a.pkl",
        artifact_size_mb=0.0, raw_facts=raw,
    )


# ── the ladder's ordering is a decision, so it is tested ─────────────────────────────────────
def test_ladder_empty_for_non_pickle_and_for_unloaded():
    assert ladder(_meta(format="onnx"), "a.onnx") == []
    assert ladder(_meta(format="pickle", deserialization_skipped=True), "a.pkl") == []


def test_callable_objects_get_the_raw_input_first():
    first = ladder(_meta(format="pickle", methods=["__call__"]), "a.pkl")[0]
    assert "self._model(x)" in first.predict_body and "pd.DataFrame" not in first.predict_body


def test_predict_gets_the_batch_adapter_first_and_a_text_parameter_flips_it():
    batch = ladder(_meta(format="pickle", methods=["predict"], method_params={"predict": ["X"]}), "a.pkl")[0]
    assert "np.asarray([x]" in batch.predict_body and "self._model.predict(arg)" in batch.predict_body
    single = ladder(_meta(format="pickle", methods=["predict"], method_params={"predict": ["text"]}), "a.pkl")[0]
    assert "self._model.predict(x)" in single.predict_body


def test_ladder_excludes_the_code_already_tried():
    metas = _meta(format="pickle", methods=["predict"])
    every = ladder(metas, "a.pkl")
    assert len(ladder(metas, "a.pkl", exclude=every[0])) == len(every) - 1


# ── native formats are understood, not just pickles ──────────────────────────────────────────
def test_native_formats_get_templates():
    for native, needle in (("xgboost_native", "Booster()"), ("lightgbm_native", "lgb.Booster(model_file"),
                           ("catboost_native", "CatBoost()"), ("keras", "load_model")):
        fw = {"keras": "tensorflow"}.get(native, native.split("_")[0])
        meta = _meta(native=native)
        meta.framework = fw
        code = deterministic_code(meta, "/m/file")
        assert code is not None and needle in code.load_body, native


def test_diagnose_gives_actionable_advice():
    assert any("scikit-learn" in h for h in repair.diagnose("ModuleNotFoundError: No module named 'sklearn'"))
    assert any("expects 4 features" in h for h in repair.diagnose("X has 2 features, but LogisticRegression is expecting 4 features"))
    assert any("importable" in h for h in repair.diagnose("Can't get attribute 'Foo' on <module 'mymod'>"))
    assert repair.diagnose("something nobody has seen") == []


def test_repair_without_a_record_says_why(tmp_path):
    cands, note = repair.candidates_for(tmp_path)
    assert cands == [] and "metadata.json" in note


# ── end to end, as a user would run it ───────────────────────────────────────────────────────
def _env(tmp_path: Path) -> dict:
    env = dict(os.environ)
    env.update({"GROQ_API_KEY": "", "REDIS_URL": "", "DATABASE_URL": "",
                "MODELS_DIR": str(tmp_path / "models"),
                "PYTHONPATH": os.pathsep.join([str(ROOT), str(tmp_path)]), "SERVEASY_CACHE": "0"})
    return env


def _cli(tmp_path, *args):
    return subprocess.run([sys.executable, "-m", "serveasy.cli", *args], env=_env(tmp_path), cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=300)


@pytest.fixture()
def custom(tmp_path):
    (tmp_path / "ownmodel.py").write_text(
        "class Length:\n    def __call__(self, s):\n        return len(s)\n"
        "class Scorer:\n    def transform(self, rows):\n        return [[sum(r)] for r in rows]\n", encoding="utf-8")
    (tmp_path / "models").mkdir()
    code = ("import pickle, ownmodel\n"
            "pickle.dump(ownmodel.Length(), open('length.pkl','wb'))\n"
            "pickle.dump(ownmodel.Scorer(), open('scorer.pkl','wb'))\n")
    subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=_env(tmp_path), check=True)
    return tmp_path


def test_custom_class_deploys_with_the_right_answer_and_no_llm(custom):
    r = _cli(custom, "deploy", str(custom / "length.pkl"), "--name", "length", "--version", "v1",
             "--device", "cpu", "--routing", "static", "--sample-input", '"hello"', "--yes")
    assert r.returncode == 0, r.stdout[-600:] + r.stderr[-600:]
    assert "no LLM" in r.stdout
    assert "Output: 5" in r.stdout          # a string must not be wrapped into a batch: len(["hello"]) would be 1
    record = json.loads((custom / "models/length/v1/metadata.json").read_text(encoding="utf-8"))
    assert record["generated_by"] == "template" and record["validated"] is True


def test_custom_transform_class_picks_the_batch_form(custom):
    r = _cli(custom, "deploy", str(custom / "scorer.pkl"), "--name", "scorer", "--version", "v1",
             "--device", "cpu", "--routing", "static", "--sample-input", "[1,2,3]", "--yes")
    assert r.returncode == 0, r.stdout[-600:]
    assert "Output: [6" in r.stdout


def test_fix_repairs_a_broken_definition_without_a_key(custom):
    assert _cli(custom, "deploy", str(custom / "length.pkl"), "--name", "length", "--version", "v1", "--device", "cpu",
                "--routing", "static", "--sample-input", '"hello"', "--yes").returncode == 0
    definition = custom / "models/length/v1/definition.py"
    definition.write_text(definition.read_text(encoding="utf-8").replace("self._model(x)", "self._model.gone(x)"), encoding="utf-8")
    r = _cli(custom, "fix", str(custom / "models/length/v1"), "--sample-input", '"hello"', "--yes")
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    assert "no LLM" in r.stdout and "self._model(x)" in definition.read_text(encoding="utf-8")


def test_native_xgboost_and_lightgbm_files_deploy(tmp_path):
    xgb = pytest.importorskip("xgboost")
    lgb = pytest.importorskip("lightgbm")
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    xgb.XGBClassifier(n_estimators=5).fit(X, y).save_model(str(tmp_path / "m.json"))
    lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(X, y).booster_.save_model(str(tmp_path / "m.txt"))
    (tmp_path / "models").mkdir()
    for fname, name in (("m.json", "xg"), ("m.txt", "lg")):
        r = _cli(tmp_path, "deploy", str(tmp_path / fname), "--name", name, "--version", "v1", "--device", "cpu",
                 "--routing", "static", "--sample-input", "[5.1,3.5,1.4,0.2]", "--yes")
        assert r.returncode == 0, name + r.stdout[-700:] + r.stderr[-300:]
        assert "template (no LLM)" in r.stdout
        record = json.loads((tmp_path / f"models/{name}/v1/metadata.json").read_text(encoding="utf-8"))
        assert record["validated"] is True and record["framework"] == name.replace("xg", "xgboost").replace("lg", "lightgbm")
