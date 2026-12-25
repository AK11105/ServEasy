"""NativeExtractor: model files that are not pickles and run no code when read.

xgboost (.json/.ubj), lightgbm (.txt), catboost (.cbm) and keras (.keras/.h5) each have their own
save format. Reading them is safe, so no pickle gate applies, and the facts are enough for a
deterministic template (see serveasy/cli/core/templates.py).
"""
from __future__ import annotations

from .base import BaseExtractor

_FORMAT_FRAMEWORK = {
    "xgboost_native": "xgboost",
    "lightgbm_native": "lightgbm",
    "catboost_native": "catboost",
    "keras": "tensorflow",
}


class NativeExtractor(BaseExtractor):
    name = "native"
    priority = 65

    def can_handle(self, path: str, raw_facts: dict) -> bool:
        return raw_facts.get("format") in _FORMAT_FRAMEWORK

    def extract(self, path: str, raw_facts: dict) -> dict:
        fmt = raw_facts["format"]
        # Set before loading: a missing library then still leaves a correct framework behind.
        raw_facts["framework"] = _FORMAT_FRAMEWORK[fmt]
        raw_facts["native"] = fmt
        raw_facts["load_via"] = fmt
        if fmt == "xgboost_native":
            import xgboost as xgb
            booster = xgb.Booster()
            booster.load_model(path)
            raw_facts["class_name"] = "Booster"
            raw_facts["n_features_in"] = int(booster.num_features())
            raw_facts["num_trees"] = len(booster.get_dump())
        elif fmt == "lightgbm_native":
            import lightgbm as lgb
            booster = lgb.Booster(model_file=path)
            raw_facts["class_name"] = "Booster"
            raw_facts["n_features_in"] = int(booster.num_feature())
            raw_facts["num_trees"] = int(booster.num_trees())
        elif fmt == "catboost_native":
            from catboost import CatBoost
            model = CatBoost()
            model.load_model(path)
            raw_facts["class_name"] = "CatBoost"
            names = list(getattr(model, "feature_names_", None) or [])
            if names:
                raw_facts["n_features_in"] = len(names)
        elif fmt == "keras":
            import tensorflow as tf
            model = tf.keras.models.load_model(path, compile=False)
            raw_facts["class_name"] = type(model).__name__
            shape = getattr(model, "input_shape", None)
            raw_facts["input_shape"] = [d for d in shape] if isinstance(shape, tuple) else None
            if isinstance(shape, tuple) and len(shape) == 2 and isinstance(shape[1], int):
                raw_facts["n_features_in"] = shape[1]
        return raw_facts
