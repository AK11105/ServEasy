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
    assert "arg = x" in first.predict_body and "self._model(arg)" in first.predict_body and "pd.DataFrame" not in first.predict_body


def test_predict_gets_the_batch_adapter_first_and_a_text_parameter_flips_it():
    batch = ladder(_meta(format="pickle", methods=["predict"], method_params={"predict": ["X"]}), "a.pkl")[0]
    assert "np.asarray([x]" in batch.predict_body and "self._model.predict(arg)" in batch.predict_body
    single = ladder(_meta(format="pickle", methods=["predict"], method_params={"predict": ["text"]}), "a.pkl")[0]
    assert "arg = x" in single.predict_body and "self._model.predict(arg)" in single.predict_body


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
    definition.write_text(definition.read_text(encoding="utf-8").replace("self._model(arg)", "self._model.gone(arg)"), encoding="utf-8")
    r = _cli(custom, "fix", str(custom / "models/length/v1"), "--sample-input", '"hello"', "--yes")
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    assert "no LLM" in r.stdout and "self._model(arg)" in definition.read_text(encoding="utf-8")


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


# ── what the real-artifact battery found ─────────────────────────────────────────────────────
def test_bundle_dict_applies_the_transformer_before_the_model():
    entries = {"scaler": {"class": "StandardScaler", "methods": ["transform"]}, "model": {"class": "LogisticRegression", "methods": ["predict"]},
               "labels": None}
    entries.pop("labels")
    meta = _meta(format="pickle", container={"type": "dict", "entries": entries, "size": 3})
    first = ladder(meta, "b.pkl")[0]
    assert "bundle['model']" in first.load_body and "bundle['scaler']" in first.load_body
    assert "step.transform(arg)" in first.predict_body        # dropping the scaler would silently give wrong answers


def test_bundle_with_two_predictors_is_not_guessed():
    entries = {"a": {"class": "M", "methods": ["predict"]}, "b": {"class": "M", "methods": ["predict"]}}
    assert ladder(_meta(format="pickle", container={"type": "dict", "entries": entries, "size": 2}), "b.pkl") == []
    named = {"model": {"class": "M", "methods": ["predict"]}, "other": {"class": "M", "methods": ["predict"]}}
    assert ladder(_meta(format="pickle", container={"type": "dict", "entries": named, "size": 2}), "b.pkl") != []


def test_a_loaded_object_with_nothing_to_call_gets_no_candidates():
    assert ladder(_meta(format="pickle", methods=[]), "a.pkl") == []


def test_ladder_has_a_batch_of_one_form_for_dict_records():
    bodies = [c.predict_body for c in ladder(_meta(format="pickle", methods=["predict"]), "a.pkl")]
    assert any("\n    arg = [x]\n" in b for b in bodies) and "pd.DataFrame" not in [b for b in bodies if "\n    arg = [x]\n" in b][0]


def test_brief_and_load_detection():
    tb = ('Traceback (most recent call last):\n  File "/t/definition.py", line 13, in load\n    self._model = joblib.load(p)\n'
          'EOFError: Ran out of input')
    assert repair.failed_in_load(tb) and "EOFError: Ran out of input" in repair.brief(tb) and "load() line 13" in repair.brief(tb)
    assert not repair.failed_in_load(tb.replace("in load", "in predict"))


def test_unreadable_artifacts_are_named_and_readable_ones_are_not_refused(tmp_path):
    empty = tmp_path / "e.pkl"
    empty.write_bytes(b"")
    assert repair.why_unreadable(_meta(format="pickle"), str(empty)) == "the file is empty"
    folder = tmp_path / "d"
    folder.mkdir()
    assert "empty" in repair.why_unreadable(_meta(format="directory"), str(folder))
    corrupt = tmp_path / "c.onnx"
    corrupt.write_bytes(b"junk")
    m = _meta(format="onnx", errors=[{"layer": "extraction", "error": "Protobuf parsing failed"}])
    m.framework = "unknown"
    assert "not a readable onnx file" in repair.why_unreadable(m, str(corrupt))
    unknown_but_intact = _meta(format="unknown", errors=[{"layer": "extraction", "error": "invalid load key"}])
    unknown_but_intact.framework = "unknown"
    assert repair.why_unreadable(unknown_but_intact, str(corrupt)) is None      # a scaffold for the user to finish
    gated = _meta(format="pickle", deserialization_skipped=True)
    gated.framework = "unknown"
    assert repair.why_unreadable(gated, str(corrupt)) is None                   # not loaded on purpose: the static path continues


def test_torchscript_loader_survives_a_torch_without_the_public_api():
    from serveasy.cli.core.templates import _TORCHSCRIPT_LOAD
    body = _TORCHSCRIPT_LOAD.format(path="m.pt")
    assert "except AttributeError" in body and "torch.jit._serialization" in body
    import ast
    ast.parse(body)


def test_tf_savedmodel_and_full_torch_templates():
    meta = _meta(format="tf_savedmodel")
    meta.framework = "tensorflow"
    assert "serving_default" in deterministic_code(meta, "/m/dir").load_body
    t = _meta(scan={"verdict": "known"})
    t.framework, t.load_format = "pytorch", "full_model"
    assert "weights_only=False" in deterministic_code(t, "/m/f.pt").load_body
    t2 = _meta(scan={"verdict": "unknown"})
    t2.framework, t2.load_format = "pytorch", "full_model"
    assert deterministic_code(t2, "/m/f.pt") is None          # a pickle that imports your own classes is never loaded for you


def test_scaffolds_are_recorded_as_not_validated(tmp_path):
    from serveasy.cli.core.writer import write_scaffold
    from serveasy.cli.core.prompts import DeployAnswers
    art = tmp_path / "x.bin"
    art.write_bytes(b"abc")
    meta = _meta()
    answers = DeployAnswers(name="s", version="v1", device="cpu", routing="static", sample_input=None, allow_load=False)
    write_scaffold(meta, answers, str(art), models_root=str(tmp_path / "models"))
    record = json.loads((tmp_path / "models/s/v1/metadata.json").read_text(encoding="utf-8"))
    assert record["generated_by"] == "scaffold" and record["validated"] is False
