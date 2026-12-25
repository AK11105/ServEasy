"""What preprocessing is already inside the artifact?

A model is rarely the whole story: a text classifier needs its vectoriser, a tabular model its
scaler and encoder. If those are inside the artifact (a scikit-learn Pipeline, a Hugging Face
tokenizer next to the weights) nothing needs configuring: the server just calls predict.
If they are not, predictions are only right for inputs prepared the way training prepared them.

This module reports that as facts and warnings. It never decides anything and never writes code.

Levels
  embedded  the artifact carries its own preprocessing (nothing to configure)
  none      the artifact is a bare model that expects ready-made features
  unknown   the format cannot say (ONNX graphs, PyTorch weights): check how it was trained
"""
from __future__ import annotations

from typing import Any

_KINDS: dict[str, set[str]] = {
    "vectorizer": {"TfidfVectorizer", "CountVectorizer", "HashingVectorizer", "TfidfTransformer", "DictVectorizer"},
    "scaler": {"StandardScaler", "MinMaxScaler", "MaxAbsScaler", "RobustScaler", "Normalizer",
               "PowerTransformer", "QuantileTransformer"},
    "encoder": {"OneHotEncoder", "OrdinalEncoder", "LabelEncoder", "TargetEncoder", "LabelBinarizer"},
    "imputer": {"SimpleImputer", "KNNImputer", "IterativeImputer", "MissingIndicator"},
    "selector": {"SelectKBest", "VarianceThreshold", "SelectFromModel", "RFE", "SelectPercentile"},
    "decomposition": {"PCA", "TruncatedSVD", "NMF", "LatentDirichletAllocation", "KernelPCA"},
    "column_transformer": {"ColumnTransformer", "FeatureUnion"},
    "custom_function": {"FunctionTransformer"},
}
_TEXT = {"TfidfVectorizer", "CountVectorizer", "HashingVectorizer"}
_CONTAINERS = {"Pipeline", "ColumnTransformer", "FeatureUnion"}


def kind_of(class_name: str) -> str:
    for kind, names in _KINDS.items():
        if class_name in names:
            return kind
    return "other"


def flatten_sklearn(obj: Any, _depth: int = 0) -> list[str]:
    """Class names of every step inside a (possibly nested) pipeline, in order. Works on real
    scikit-learn objects and on the inert stubs the pickle scan produces."""
    if _depth > 6 or obj is None:
        return []
    cls = getattr(obj, "_name", None) or type(obj).__name__
    attrs = obj.attributes() if hasattr(obj, "attributes") else getattr(obj, "__dict__", {})
    out: list[str] = []
    children: list[Any] = []
    for key in ("steps", "transformer_list", "transformers", "transformers_"):
        items = attrs.get(key)
        if isinstance(items, (list, tuple)):
            for item in items:
                if isinstance(item, (tuple, list)) and len(item) >= 2:
                    children.append(item[1])
    if cls in _CONTAINERS:
        out.append(cls)
    elif not children:
        out.append(cls)
    for child in children:
        if isinstance(child, str):      # "passthrough" / "drop"
            continue
        out.extend(flatten_sklearn(child, _depth + 1))
    return out


def summarise(raw: dict) -> dict:
    """{'level', 'components', 'warnings'} from the inspector's raw facts."""
    framework = raw.get("framework")
    warnings: list[str] = []
    components: list[dict] = []
    level = "unknown"

    if framework == "sklearn":
        names = list(raw.get("component_classes") or raw.get("pipeline_steps") or [])
        steps = names[:-1] if len(names) > 1 else []
        for n in steps:
            kind = kind_of(n)
            if kind != "other" or n in _CONTAINERS:
                components.append({"kind": "pipeline" if n == "Pipeline" else kind, "class": n})
        real = [c for c in components if c["class"] != "Pipeline"]
        level = "embedded" if real else "none"
        if any(c["kind"] == "custom_function" for c in components):
            warnings.append(
                "A FunctionTransformer holds your own function; it must be importable on the server "
                "from the same module path it was saved under."
            )
        if level == "none":
            if names and names[0] in _TEXT:
                level = "embedded"
            elif raw.get("n_features_in"):
                warnings.append(
                    "No preprocessing is stored in this artifact. Predictions are only correct for "
                    "inputs already prepared the way the model was trained (scaled, encoded, imputed)."
                )

    elif framework in ("xgboost", "lightgbm", "catboost"):
        level = "none"
        warnings.append(
            "Tree-model files hold only the model. Send features exactly as they were at training time "
            "(same order, same encoding)."
        )

    elif framework in ("transformers", "sentence_transformers"):
        files = set(raw.get("directory_files") or [])
        if files & {"tokenizer.json", "tokenizer_config.json", "vocab.txt", "vocab.json", "spiece.model"}:
            components.append({"kind": "tokenizer", "class": raw.get("tokenizer_class") or "tokenizer"})
            level = "embedded"
        if files & {"preprocessor_config.json", "feature_extractor_config.json"}:
            components.append({"kind": "processor", "class": "preprocessor_config.json"})
            level = "embedded"
        if framework == "sentence_transformers":
            level = "embedded"
        if level == "unknown" and raw.get("is_directory"):
            warnings.append("No tokenizer or processor files found next to the weights.")

    elif framework in ("pytorch", "onnx", "safetensors", "tensorflow"):
        warnings.append(
            "This format holds the network only. Resizing, normalisation or tokenising done at training "
            "time is not part of the file."
        )

    return {"level": level, "components": components, "warnings": warnings}
