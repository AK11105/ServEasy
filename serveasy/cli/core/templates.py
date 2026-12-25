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

_XGB_NATIVE_LOAD = '''\
def load(self) -> None:
    import xgboost as xgb
    self._model = xgb.Booster()
    self._model.load_model({path!r})'''

_LGB_NATIVE_LOAD = '''\
def load(self) -> None:
    import lightgbm as lgb
    self._model = lgb.Booster(model_file={path!r})'''

_CATBOOST_NATIVE_LOAD = '''\
def load(self) -> None:
    from catboost import CatBoost
    self._model = CatBoost()
    self._model.load_model({path!r})'''

_KERAS_LOAD = '''\
def load(self) -> None:
    import tensorflow as tf
    self._model = tf.keras.models.load_model({path!r}, compile=False)'''

_KERAS_PREDICT = '''\
def predict(self, x):
    import numpy as np
    out = self._model.predict(np.asarray([x], dtype="float32"), verbose=0)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return np.asarray(out)[0].tolist()'''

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


_TORCHSCRIPT_LOAD = '''\
def load(self) -> None:
    import torch
    self._model = torch.jit.load({path!r}, map_location="cpu")
    self._model.eval()'''

_TORCHSCRIPT_PREDICT = '''\
def predict(self, x):
    import torch
    with torch.no_grad():
        out = self._model(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0))
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out[0].tolist()'''

# Hugging Face architecture suffix -> pipeline task. Question answering needs two inputs, so it is absent.
_HF_TASKS = (
    ("ForSequenceClassification", "text-classification"),
    ("ForTokenClassification", "token-classification"),
    ("ForCausalLM", "text-generation"),
    ("LMHeadModel", "text-generation"),
    ("ForMaskedLM", "fill-mask"),
    ("ForConditionalGeneration", "text2text-generation"),
    ("ForSeq2SeqLM", "text2text-generation"),
    ("ForImageClassification", "image-classification"),
    ("ForAudioClassification", "audio-classification"),
)

_HF_LOAD = '''\
def load(self) -> None:
    from transformers import pipeline
    self._pipe = pipeline({task!r}, model={path!r})'''

_HF_PREDICT = '''\
def predict(self, x):
    out = self._pipe(x)
    if isinstance(out, list) and len(out) == 1:
        out = out[0]
    return out'''

_HF_FEATURES_PREDICT = '''\
def predict(self, x):
    import numpy as np
    out = self._pipe(x)
    return np.asarray(out[0]).mean(axis=0).tolist()'''

_ST_DIR_LOAD = '''\
def load(self) -> None:
    from sentence_transformers import SentenceTransformer
    self._model = SentenceTransformer({path!r}, device="cpu")'''


def hf_task(meta: ArtifactMetadata) -> str | None:
    """The transformers pipeline task for a Hugging Face folder, or None when it needs more than one input."""
    cfg = meta.raw_facts.get("hf_config") or {}
    for arch in cfg.get("architectures") or []:
        for suffix, task in _HF_TASKS:
            if str(arch).endswith(suffix):
                return task
        if str(arch).endswith("Model") and not cfg.get("is_decoder"):
            return "feature-extraction"
    return None


def _is_text_pipeline(meta: ArtifactMetadata) -> bool:
    steps = list(meta.class_hierarchy or [])
    return bool(steps) and steps[0] in _TEXT_VECTORIZERS


def deterministic_code(meta: ArtifactMetadata, artifact_dest: str) -> GeneratedCode | None:
    fw = str(meta.framework) if meta.framework is not None else ""
    path = artifact_dest

    native = meta.raw_facts.get("native")
    if native == "xgboost_native":
        load, predict = _XGB_NATIVE_LOAD.format(path=path), _XGBOOST
    elif native == "lightgbm_native":
        load, predict = _LGB_NATIVE_LOAD.format(path=path), _LIGHTGBM
    elif native == "catboost_native":
        load, predict = _CATBOOST_NATIVE_LOAD.format(path=path), _CATBOOST
    elif native == "keras":
        load, predict = _KERAS_LOAD.format(path=path), _KERAS_PREDICT
    elif fw == "sklearn":
        load = _LOAD_PICKLE.format(path=path)
        predict = _SKLEARN_TEXT if _is_text_pipeline(meta) else _SKLEARN_TABULAR
    elif fw == "xgboost":
        load, predict = _LOAD_PICKLE.format(path=path), _XGBOOST
    elif fw == "lightgbm":
        load, predict = _LOAD_PICKLE.format(path=path), _LIGHTGBM
    elif fw == "catboost":
        load, predict = _LOAD_PICKLE.format(path=path), _CATBOOST
    elif fw == "sentence_transformers" and not meta.raw_facts.get("is_directory"):
        load, predict = _LOAD_PICKLE.format(path=path), _SENTENCE_TRANSFORMERS
    elif fw == "onnx":
        load, predict = _ONNX_LOAD.format(path=path), _ONNX_PREDICT
    elif fw == "pytorch" and str(meta.load_format) == "torchscript":
        load, predict = _TORCHSCRIPT_LOAD.format(path=path), _TORCHSCRIPT_PREDICT
    elif fw == "transformers" and meta.raw_facts.get("is_directory") and not meta.raw_facts.get("is_peft_adapter"):
        task = hf_task(meta)
        if task is None:
            return None
        load = _HF_LOAD.format(task=task, path=path)
        predict = _HF_FEATURES_PREDICT if task == "feature-extraction" else _HF_PREDICT
    elif fw == "sentence_transformers" and meta.raw_facts.get("is_directory"):
        load, predict = _ST_DIR_LOAD.format(path=path), _SENTENCE_TRANSFORMERS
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
    if fw == "transformers" and meta.raw_facts.get("is_directory"):
        task = hf_task(meta)
        if task in ("text-classification", "token-classification", "feature-extraction", "text2text-generation"):
            return '"this is a sample sentence"'
        if task == "text-generation":
            return '"Once upon a time"'
        if task == "fill-mask":
            return '"The capital of France is [MASK]."'
    if fw == "pytorch" and str(meta.load_format) == "torchscript":
        return None
    if fw in ("sklearn", "xgboost", "lightgbm", "catboost", "tensorflow") and meta.feature_count:
        return "[" + ", ".join(["0.0"] * int(meta.feature_count)) + "]"
    if fw == "onnx":
        for item in meta.raw_facts.get("inputs") or []:
            shape = [d for d in item.get("shape", []) if isinstance(d, int)]
            if shape and len(shape) <= 2:
                n = shape[-1] if shape[-1] > 0 else 1
                return "[" + ", ".join(["0.0"] * n) + "]"
    return None


# --- The ladder: validation-driven candidates, still no LLM ---------------------------------
# For an object the templates above do not know (a hand-written class, a statsmodels result, a
# Keras-style wrapper), the code is not guessed: a short, fixed list of candidate predict() bodies is
# written, each is run against the sample input in the validation subprocess, and the first one that
# passes is kept. The candidates are ordered from most to least specific and every one is plain,
# readable code that ends up in definition.py.

_ADAPT = '''\
    if isinstance(x, dict):
        import pandas as pd
        arg = pd.DataFrame([x])
    elif isinstance(x, (list, tuple)) and x and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
        import numpy as np
        arg = np.asarray([x], dtype=float)
    else:
        arg = [x]'''

_ENTRY_ORDER = ("predict", "transform", "encode", "__call__")
_SINGLE_ITEM_NAMES = ("text", "sentence", "string", "s", "query", "prompt", "document", "doc", "item", "sample", "image", "img")


def _call_expr(method: str, arg: str) -> str:
    return f"self._model({arg})" if method == "__call__" else f"self._model.{method}({arg})"


def _method_body(method: str, adaptive: bool) -> str:
    call = _call_expr(method, "arg" if adaptive else "x")
    head = "def predict(self, x):\n" + (_ADAPT + "\n" if adaptive else "")
    # A batch of one comes back as a batch of one: unwrap it so the API returns one prediction.
    return head + f"    out = {call}\n" + _UNWRAP_ONE + "\n" + _TO_PLAIN


_UNWRAP_ONE = '''\
    if hasattr(out, "__len__") and not isinstance(out, (str, bytes, dict)) and len(out) == 1:
        out = out[0]'''


def ladder(meta: ArtifactMetadata, artifact_dest: str, *, exclude: GeneratedCode | None = None) -> list[GeneratedCode]:
    """Ordered candidate code for an artifact, loaded as a pickle/joblib. Empty when it is not one."""
    fmt = str(meta.raw_facts.get("format") or "")
    if fmt not in ("pickle", "joblib") or meta.raw_facts.get("deserialization_skipped"):
        return []
    known = [m for m in meta.raw_facts.get("methods") or []]
    methods = [m for m in _ENTRY_ORDER if m in known] or list(_ENTRY_ORDER)
    load = _LOAD_PICKLE.format(path=artifact_dest)
    params = meta.raw_facts.get("method_params") or {}
    out: list[GeneratedCode] = []
    for method in methods:
        # sklearn-style entry points take a batch; a callable, an encoder, or a parameter named
        # like a single item (text, sentence, query) takes one item as it is.
        first = (params.get(method) or [""])[0].lower()
        single = method in ("__call__", "encode") or first in _SINGLE_ITEM_NAMES
        for adaptive in ((False, True) if single else (True, False)):
            body = _method_body(method, adaptive)
            code = GeneratedCode(load_body=load, predict_body=body, raw=f"{load}\n\n{body}")
            if exclude is None or code.predict_body != exclude.predict_body:
                out.append(code)
    return out
