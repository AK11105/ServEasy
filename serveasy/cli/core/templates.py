"""Deterministic load()/predict() generation: no LLM, no network.

For frameworks whose serving code does not depend on judgement, the inspector's facts
are enough to write the two method bodies directly. The result is the same GeneratedCode
the LLM path returns, so validation and writing are shared.

`deterministic_code()` returns None for anything it does not recognise; the caller then
decides between the LLM path (opt-in) and a scaffold.
"""
from __future__ import annotations

from serveasy.cli.core.agent import GeneratedCode
from serveasy.cli.core.inspector import ArtifactMetadata

_TEXT_VECTORIZERS = ("TfidfVectorizer", "CountVectorizer", "HashingVectorizer")

_LOAD_PICKLE = '''\
def load(self) -> None:
    try:
        import joblib
        self._model = joblib.load({path!r})
    except Exception:
        import pickle
        with open({path!r}, "rb") as f:
            self._model = pickle.load(f)'''

_TO_PLAIN = '''\
    if hasattr(out, "item") and getattr(out, "shape", None) == ():
        return out.item()
    if hasattr(out, "tolist"):
        return out.tolist()
    return out'''

_SKLEARN_TEXT = '''\
def predict(self, x):
    out = self._model.predict([x])[0]
''' + _TO_PLAIN

_SKLEARN_TABULAR = '''\
def predict(self, x):
    import numpy as np
    if isinstance(x, dict):
        import pandas as pd
        names = getattr(self._model, "feature_names_in_", None)
        row = pd.DataFrame([x])
        if names is not None:
            row = row[list(names)]
        out = self._model.predict(row)[0]
    else:
        out = self._model.predict(np.asarray([x]))[0]
''' + _TO_PLAIN

_XGBOOST = '''\
def predict(self, x):
    import numpy as np
    import xgboost as xgb
    row = np.asarray([x], dtype=float)
    if isinstance(self._model, xgb.Booster):
        out = self._model.predict(xgb.DMatrix(row))[0]
    else:
        out = self._model.predict(row)[0]
''' + _TO_PLAIN

_LIGHTGBM = '''\
def predict(self, x):
    import numpy as np
    out = self._model.predict(np.asarray([x], dtype=float))[0]
''' + _TO_PLAIN

_CATBOOST = '''\
def predict(self, x):
    out = self._model.predict([x])[0]
''' + _TO_PLAIN

_SENTENCE_TRANSFORMERS = '''\
def predict(self, x):
    return self._model.encode(x).tolist()'''

_ONNX_LOAD = '''\
def load(self) -> None:
    import onnxruntime as ort
    self._session = ort.InferenceSession({path!r}, providers=["CPUExecutionProvider"])
    self._input = self._session.get_inputs()[0]'''

_ONNX_PREDICT = '''\
def predict(self, x):
    import numpy as np
    kind = self._input.type
    if kind == "tensor(string)":
        arr = np.asarray([x if isinstance(x, (list, tuple)) else [x]], dtype=object)
    else:
        dtype = {"tensor(float)": np.float32, "tensor(double)": np.float64,
                 "tensor(int64)": np.int64, "tensor(int32)": np.int32}.get(kind, np.float32)
        arr = np.asarray([x], dtype=dtype)
    out = self._session.run(None, {self._input.name: arr})[0][0]
''' + _TO_PLAIN


def _is_text_pipeline(meta: ArtifactMetadata) -> bool:
    steps = list(meta.class_hierarchy or [])
    return bool(steps) and steps[0] in _TEXT_VECTORIZERS


def deterministic_code(meta: ArtifactMetadata, artifact_dest: str) -> GeneratedCode | None:
    fw = str(meta.framework) if meta.framework is not None else ""
    path = artifact_dest

    if fw == "sklearn":
        load = _LOAD_PICKLE.format(path=path)
        predict = _SKLEARN_TEXT if _is_text_pipeline(meta) else _SKLEARN_TABULAR
    elif fw == "xgboost":
        load, predict = _LOAD_PICKLE.format(path=path), _XGBOOST
    elif fw == "lightgbm":
        load, predict = _LOAD_PICKLE.format(path=path), _LIGHTGBM
    elif fw == "catboost":
        load, predict = _LOAD_PICKLE.format(path=path), _CATBOOST
    elif fw == "sentence_transformers":
        load, predict = _LOAD_PICKLE.format(path=path), _SENTENCE_TRANSFORMERS
    elif fw == "onnx":
        load, predict = _ONNX_LOAD.format(path=path), _ONNX_PREDICT
    else:
        return None
    return GeneratedCode(load_body=load, predict_body=predict, raw=f"{load}\n\n{predict}")


def suggest_sample_input(meta: ArtifactMetadata) -> str | None:
    """A sample input the deterministic path can validate with when the user gave none."""
    fw = str(meta.framework) if meta.framework is not None else ""
    if fw == "sklearn" and _is_text_pipeline(meta):
        return '"this is a sample sentence"'
    if fw == "sentence_transformers":
        return '"this is a sample sentence"'
    if fw in ("sklearn", "xgboost", "lightgbm", "catboost") and meta.feature_count:
        return "[" + ", ".join(["0.0"] * int(meta.feature_count)) + "]"
    if fw == "onnx":
        for item in meta.raw_facts.get("inputs") or []:
            shape = [d for d in item.get("shape", []) if isinstance(d, int)]
            if shape and len(shape) <= 2:
                n = shape[-1] if shape[-1] > 0 else 1
                return "[" + ", ".join(["0.0"] * n) + "]"
    return None
