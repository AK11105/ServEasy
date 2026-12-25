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
    if getattr(out, "size", None) == 1:    # catboost returns labels as a (n, 1) array
        out = out.reshape(-1)[0]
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

_TF_SAVEDMODEL_LOAD = '''\
def load(self) -> None:
    import tensorflow as tf
    loaded = tf.saved_model.load({path!r})
    self._fn = loaded.signatures["serving_default"]
    self._input = next(iter(self._fn.structured_input_signature[1]))
    self._dtype = self._fn.structured_input_signature[1][self._input].dtype
    self._loaded = loaded'''

_TF_SAVEDMODEL_PREDICT = '''\
def predict(self, x):
    import numpy as np
    import tensorflow as tf
    out = self._fn(**{self._input: tf.constant(np.asarray([x]), dtype=self._dtype)})
    first = out[sorted(out)[0]].numpy()
    return first[0].tolist()'''

_SENTENCE_TRANSFORMERS = '''\
def predict(self, x):
    return self._model.encode(x).tolist()'''

_ONNX_LOAD = '''\
def load(self) -> None:
    import onnxruntime as ort
    self._session = ort.InferenceSession({path!r}, providers=["CPUExecutionProvider"])
    self._inputs = self._session.get_inputs()
    self._input = self._inputs[0]'''

_ONNX_PREDICT = '''\
def predict(self, x):
    import numpy as np

    def as_array(spec, value):
        if spec.type == "tensor(string)":
            return np.asarray([value if isinstance(value, (list, tuple)) else [value]], dtype=object)
        dtype = {"tensor(float)": np.float32, "tensor(double)": np.float64,
                 "tensor(int64)": np.int64, "tensor(int32)": np.int32}.get(spec.type, np.float32)
        return np.asarray([value], dtype=dtype)

    if len(self._inputs) > 1 and isinstance(x, dict):      # several named inputs: send {"name": value, ...}
        feeds = {i.name: as_array(i, x[i.name]) for i in self._inputs}
    else:
        feeds = {self._input.name: as_array(self._input, x)}
    out = self._session.run(None, feeds)[0][0]
''' + _TO_PLAIN


_TORCHSCRIPT_LOAD = '''\
def load(self) -> None:
    import torch
    try:
        loader = torch.jit.load
    except AttributeError:   # the newest torch releases no longer export it at the top of torch.jit
        from torch.jit._serialization import load as loader
    self._model = loader({path!r}, map_location="cpu")
    self._model.eval()'''

_TORCH_FULL_LOAD = '''\
def load(self) -> None:
    import torch
    self._model = torch.load({path!r}, map_location="cpu", weights_only=False)
    self._model.eval()'''

_TORCHSCRIPT_PREDICT = '''\
def predict(self, x):
    import torch
    with torch.no_grad():
        out = self._model(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0))
    if isinstance(out, dict):                      # several named outputs
        return {str(k): v[0].tolist() for k, v in out.items()}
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
    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(i) for k, i in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(i) for i in v]
        if hasattr(v, "tolist"):
            return v.tolist()
        return v
    return plain(out)'''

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
    elif meta.raw_facts.get("format") == "tf_savedmodel":
        load, predict = _TF_SAVEDMODEL_LOAD.format(path=path), _TF_SAVEDMODEL_PREDICT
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
    elif (fw == "pytorch" and str(meta.load_format) == "full_model"
          and (meta.raw_facts.get("scan") or {}).get("verdict") == "known"):
        # torch.save(model): a pickle whose every import is a torch class. Anything else is not loaded for you.
        load, predict = _TORCH_FULL_LOAD.format(path=path), _TORCHSCRIPT_PREDICT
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
    if meta.feature_count and fw not in ("transformers", "sentence_transformers", "pytorch", "onnx"):
        return "[" + ", ".join(["0.0"] * int(meta.feature_count)) + "]"
    if fw == "onnx":
        for item in meta.raw_facts.get("inputs") or []:
            shape = [d for d in item.get("shape", []) if isinstance(d, int)]
            if shape and len(shape) <= 2:
                n = shape[-1] if shape[-1] > 0 else 1
                return "[" + ", ".join(["0.0"] * n) + "]"
    return None


# --- The ladder: validation-driven candidates, still no LLM ---------------------------------
# For an object the templates above do not know (a hand-written class, a statsmodels result, a bundle
# dict), the code is not guessed: a short, fixed list of candidate predict() bodies is written, each
# is run against the sample input in the validation subprocess, and the first one that passes is kept.
# The candidates are ordered from most to least specific and every one is plain, readable code that
# ends up in definition.py.

_ADAPT = '''\
    if isinstance(x, dict):
        import pandas as pd
        arg = pd.DataFrame([x])
    elif isinstance(x, (list, tuple)) and x and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in x):
        import numpy as np
        arg = np.asarray([x], dtype=float)
    else:
        arg = [x]'''

_ENTRY_ORDER = ("predict", "transform", "encode", "__call__", "predict_proba")
_SINGLE_ITEM_NAMES = ("text", "sentence", "string", "s", "query", "prompt", "document", "doc", "item", "sample", "image", "img")
_MODEL_KEYS = ("model", "estimator", "clf", "classifier", "regressor", "pipeline", "pipe", "net", "best_estimator")

_UNWRAP_ONE = '''\
    if hasattr(out, "__len__") and not isinstance(out, (str, bytes, dict)) and len(out) == 1:
        out = out[0]'''

_FORMS = {
    "adaptive": _ADAPT,                       # dict -> DataFrame, numbers -> 2D array, anything else -> [x]
    "raw": "    arg = x",                      # the single item exactly as sent
    "batch1": "    arg = [x]",                 # a batch holding one item (a dict of records, say)
}


def _method_body(method: str, form: str, pre: int = 0) -> str:
    """predict() calling `method` on self._model with the input shaped as `form`; `pre` transformers run first."""
    call = f"self._model({{a}})" if method == "__call__" else f"self._model.{method}({{a}})"
    lines = ["def predict(self, x):", _FORMS[form]]
    if pre:
        lines.append("    for step in self._pre:\n        arg = step.transform(arg)")
    lines.append("    out = " + call.format(a="arg"))
    return "\n".join(lines) + "\n" + _UNWRAP_ONE + "\n" + _TO_PLAIN


def _bundle(meta: ArtifactMetadata) -> tuple[object, list, list[str]] | None:
    """(key of the model, keys of transformers to run first, its entry points) for a dict/list bundle, or None."""
    info = meta.raw_facts.get("container") or {}
    entries: dict = info.get("entries") or {}
    if not entries:
        return None
    if info.get("type") in ("list", "tuple"):      # JSON turned the positions into strings
        entries = {int(k): v for k, v in entries.items()}
    predictors = [k for k, v in entries.items() if "predict" in v["methods"]]
    others = [k for k, v in entries.items() if "predict" not in v["methods"] and "transform" in v["methods"]]
    if len(predictors) == 1:
        key = predictors[0]
    elif len(predictors) > 1:
        named = [k for k in predictors if str(k).lower() in _MODEL_KEYS]
        if len(named) != 1:
            return None                       # two models: which one is not for us to guess
        key = named[0]
    elif len(entries) == 1:
        key = next(iter(entries))
    else:
        return None
    pre = [k for k in others if k != key]
    return key, pre, entries[key]["methods"]


def ladder(meta: ArtifactMetadata, artifact_dest: str, *, exclude: GeneratedCode | None = None) -> list[GeneratedCode]:
    """Ordered candidate code for an artifact, loaded as a pickle/joblib. Empty when it is not one,
    or when the loaded object has no entry point to call."""
    fmt = str(meta.raw_facts.get("format") or "")
    if fmt not in ("pickle", "joblib") or meta.raw_facts.get("deserialization_skipped"):
        return []
    path = artifact_dest
    pickle_load = _LOAD_PICKLE.format(path=path)
    pre_keys: list = []
    if meta.raw_facts.get("container"):
        picked = _bundle(meta)
        if picked is None:
            return []
        key, pre_keys, known = picked
        load = pickle_load + "\n    bundle = self._model\n" + f"    self._model = bundle[{key!r}]"
        if pre_keys:
            load += "\n    self._pre = [" + ", ".join(f"bundle[{k!r}]" for k in pre_keys) + "]"
        params = {}
    else:
        known = list(meta.raw_facts.get("methods") or [])
        if "methods" in meta.raw_facts and not known:
            return []                         # it loaded, and nothing on it can be called
        load = pickle_load
        params = meta.raw_facts.get("method_params") or {}
    methods = [m for m in _ENTRY_ORDER if m in known] or list(_ENTRY_ORDER)
    out: list[GeneratedCode] = []
    for method in methods:
        # sklearn-style entry points take a batch; a callable, an encoder, or a parameter named
        # like a single item (text, sentence, query) takes one item as it is.
        first = (params.get(method) or [""])[0].lower()
        single = method in ("__call__", "encode") or first in _SINGLE_ITEM_NAMES
        for form in (("raw", "adaptive", "batch1") if single else ("adaptive", "raw", "batch1")):
            body = _method_body(method, form, pre=len(pre_keys))
            code = GeneratedCode(load_body=load, predict_body=body, raw=f"{load}\n\n{body}")
            if exclude is None or code.predict_body != exclude.predict_body:
                out.append(code)
    return out
