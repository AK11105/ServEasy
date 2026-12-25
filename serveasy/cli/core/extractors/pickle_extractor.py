"""PickleExtractor — handles .pkl, .pickle, .joblib serialized objects."""
from __future__ import annotations

import sys

from .base import BaseExtractor


class PickleExtractor(BaseExtractor):
    """Handles pickle/joblib serialized Python objects (sklearn, etc.)."""

    name = "pickle"
    priority = 60

    _FORMATS = {"pickle", "joblib"}

    def can_handle(self, path: str, raw_facts: dict) -> bool:
        return raw_facts.get("format") in self._FORMATS

    def extract(self, path: str, raw_facts: dict) -> dict:
        try:
            import joblib
            obj = joblib.load(path)
            raw_facts["load_via"] = "joblib"
        except Exception:
            import pickle
            with open(path, "rb") as f:
                obj = pickle.load(f)
            raw_facts["load_via"] = "pickle"

        raw_facts["class_name"] = type(obj).__name__
        raw_facts["module"] = type(obj).__module__ or ""
        try:
            raw_facts["attributes"] = list(vars(obj).keys())
        except Exception:
            raw_facts["attributes"] = []
        raw_facts["has_predict"] = hasattr(obj, "predict")
        raw_facts["has_predict_proba"] = hasattr(obj, "predict_proba")
        raw_facts["has_steps"] = hasattr(obj, "steps")
        raw_facts["methods"] = [n for n in ("predict", "transform", "encode", "__call__", "predict_proba")
                                if callable(getattr(obj, n, None))]
        if not raw_facts["methods"] and isinstance(obj, (dict, list, tuple)):
            # A bundle ({"model": ..., "scaler": ...}): say what is inside, so the code can pick the right part.
            _parts = list((obj.items() if isinstance(obj, dict) else enumerate(obj)))[:50]
            _entries = {}
            for _k, _v in _parts:
                _ms = [n for n in ("predict", "transform", "encode", "__call__", "predict_proba") if callable(getattr(_v, n, None))]
                if _ms:
                    _entries[_k if isinstance(_k, (str, int)) else str(_k)] = {"class": type(_v).__name__, "methods": _ms}
            raw_facts["container"] = {"type": type(obj).__name__, "entries": _entries, "size": len(obj)}
            # The input is shaped for the first transformer if there is one, else for the first entry that says.
            _counted = [(_k, getattr(_v, "n_features_in_", None)) for _k, _v in _parts if _k in _entries]
            _counted = [(k, n) for k, n in _counted if n is not None]
            _first = [n for k, n in _counted if "transform" in _entries[k]["methods"]] or [n for k, n in _counted]
            if _first:
                raw_facts["n_features_in"] = int(_first[0])
        raw_facts["method_params"] = {}
        for _m in raw_facts["methods"]:
            try:
                import inspect
                _ps = [p.name for p in inspect.signature(getattr(obj, _m)).parameters.values()
                       if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
                raw_facts["method_params"][_m] = _ps[:3]
            except Exception:
                pass

        # Framework detection
        framework = "generic"
        module = raw_facts["module"]

        try:
            if "sentence_transformers" not in sys.modules:   # an object of this library has already imported it
                raise ImportError
            from sentence_transformers import SentenceTransformer
            if isinstance(obj, SentenceTransformer):
                framework = "sentence_transformers"
        except Exception:
            pass

        if framework == "generic":
            try:
                if "transformers" not in sys.modules:   # an object of this library has already imported it
                    raise ImportError
                from transformers import PreTrainedModel
                if isinstance(obj, PreTrainedModel):
                    framework = "transformers"
            except Exception:
                pass

        if framework == "generic":
            try:
                if "torch" not in sys.modules:   # an object of this library has already imported it
                    raise ImportError
                import torch
                if isinstance(obj, torch.nn.Module):
                    framework = "pytorch"
            except Exception:
                pass

        if framework == "generic":
            try:
                if "xgboost" not in sys.modules:   # an object of this library has already imported it
                    raise ImportError
                import xgboost as xgb
                if isinstance(obj, (xgb.XGBModel, xgb.Booster)):
                    framework = "xgboost"
            except Exception:
                pass

        if framework == "generic":
            try:
                if "lightgbm" not in sys.modules:   # an object of this library has already imported it
                    raise ImportError
                import lightgbm as lgb
                if isinstance(obj, (lgb.Booster, lgb.LGBMModel)):
                    framework = "lightgbm"
            except Exception:
                pass

        if framework == "generic":
            try:
                if "catboost" not in sys.modules:   # an object of this library has already imported it
                    raise ImportError
                from catboost import CatBoost
                if isinstance(obj, CatBoost):
                    framework = "catboost"
            except Exception:
                pass

        if framework == "generic" and "sklearn" in module:
            framework = "sklearn"

        raw_facts["framework"] = framework
        try:
            if "n_features_in" not in raw_facts and getattr(obj, "n_features_in_", None) is not None:
                raw_facts["n_features_in"] = int(obj.n_features_in_)
        except Exception:
            pass

        # Deep attribute scan
        try:
            if framework == "sklearn":
                if hasattr(obj, "steps"):
                    raw_facts["pipeline_steps"] = [type(s).__name__ for _, s in obj.steps]
                    from serveasy.cli.core.components import flatten_sklearn
                    raw_facts["component_classes"] = flatten_sklearn(obj)
                if hasattr(obj, "n_features_in_"):
                    raw_facts["n_features_in"] = int(obj.n_features_in_)
                if hasattr(obj, "classes_"):
                    raw_facts["classes"] = obj.classes_.tolist()
                elif hasattr(obj, "steps"):
                    for _, step in obj.steps:
                        if hasattr(step, "classes_"):
                            raw_facts["classes"] = step.classes_.tolist()
                            break

            elif framework == "pytorch":
                import torch
                layer_count = sum(1 for _ in obj.modules())
                raw_facts["layer_count"] = layer_count
                children = list(obj.named_children())
                if children:
                    raw_facts["first_layer"] = type(children[0][1]).__name__
                    raw_facts["last_layer"] = type(children[-1][1]).__name__

            elif framework == "transformers":
                cfg = obj.config
                raw_facts["model_type"] = getattr(cfg, "model_type", None)
                raw_facts["hidden_size"] = getattr(cfg, "hidden_size", None)
                raw_facts["num_labels"] = getattr(cfg, "num_labels", None)
                raw_facts["tokenizer_class"] = getattr(cfg, "tokenizer_class", None)

            elif framework == "xgboost":
                import xgboost as xgb
                if isinstance(obj, xgb.XGBModel):
                    raw_facts["n_estimators"] = getattr(obj, "n_estimators", None)
                    raw_facts["objective"] = getattr(obj, "objective", None)
                    if hasattr(obj, "n_features_in_"):
                        raw_facts["n_features_in"] = int(obj.n_features_in_)
                elif isinstance(obj, xgb.Booster):
                    raw_facts["n_features_in"] = int(obj.num_features())
                    raw_facts["num_trees"] = int(obj.num_boosted_rounds())     # num_trees() is gone in xgboost 3

            elif framework == "lightgbm":
                import lightgbm as lgb
                if isinstance(obj, lgb.LGBMModel):
                    raw_facts["n_estimators"] = getattr(obj, "n_estimators", None)
                    raw_facts["objective"] = getattr(obj, "objective", None)
                    if hasattr(obj, "n_features_in_"):
                        raw_facts["n_features_in"] = int(obj.n_features_in_)
                elif isinstance(obj, lgb.Booster):
                    raw_facts["num_trees"] = obj.num_trees()
                    raw_facts["n_features_in"] = int(obj.num_feature())

            elif framework == "catboost":
                from catboost import CatBoost
                raw_facts["loss_function"] = obj.get_param("loss_function")
                fc = obj.get_param("feature_count") or obj.get_param("num_features")
                if fc is not None:
                    raw_facts["n_features_in"] = int(fc)
                elif getattr(obj, "feature_names_", None):
                    raw_facts["n_features_in"] = len(obj.feature_names_)

            elif framework == "sentence_transformers":
                raw_facts["model_name"] = (
                    getattr(obj, "_model_card_text", None) or type(obj).__name__
                )
                for m in obj.modules():
                    if hasattr(m, "word_embedding_dimension"):
                        raw_facts["embedding_dim"] = m.word_embedding_dimension
                        break

        except Exception as e:
            raw_facts.setdefault("errors", []).append({"layer": "deep", "error": str(e)})

        return raw_facts
