"""Build a zoo of REAL model artifacts (trained on tiny data) plus ground truth for each.

Usage: python zoo.py <outdir>
Writes <outdir>/manifest.json: a list of entries
  {id, file, kind, sample, expect, mode, infer, note}
mode: ok        -> must deploy validated and serve the same answer as the original object
      scaffold  -> no deterministic way to serve it; a scaffold (not a crash) is the correct outcome
      refuse    -> hostile; must be refused / never executed
      error     -> garbage; must fail cleanly (no traceback dump, non-zero or scaffold)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "zoomod.py").write_text('''
import numpy as np

class Length:
    def __call__(self, s):
        return len(s)

class Scorer:
    def __init__(self):
        self.w = [0.5, -1.0, 2.0]
    def transform(self, rows):
        return [[sum(a * b for a, b in zip(self.w, r))] for r in rows]

class DictModel:
    def predict(self, rows):
        return [r["a"] + r["b"] for r in rows]

class TextTagger:
    def predict(self, text):
        return "long" if len(text) > 10 else "short"

class Encoder:
    def encode(self, s):
        return [float(ord(c)) for c in s[:3]]

class Weights:
    """A plain container with a method that is not an entry point."""
    def __init__(self):
        self.coef = np.array([1.0, 2.0, 3.0])
    def predict(self, X):
        return np.asarray(X) @ self.coef

def double(x):
    return [v * 2 for v in x]

from sklearn.base import BaseEstimator, TransformerMixin

class AddOne(BaseEstimator, TransformerMixin):
    """A user-written sklearn transformer: pickled by reference to this module."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return np.asarray(X) + 1.0

class ProbaOnly:
    def predict_proba(self, rows):
        return [[0.25, 0.75] for _ in rows]

class KwOnly:
    def predict(self, *, X):
        return [sum(r) for r in X]
''', encoding="utf-8")
sys.path.insert(0, str(OUT))

MANIFEST: list[dict] = []
rng = np.random.RandomState(0)


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    return x


def add(id, file, kind, sample, expect, mode="ok", infer=False, note="", env=None):
    MANIFEST.append(dict(id=id, file=str(Path(file).relative_to(OUT)) if Path(file).is_absolute() else str(file),
                         kind=kind, sample=sample, expect=plain(expect), mode=mode, infer=infer, note=note))


def guard(fn):
    def run(*a, **k):
        try:
            fn(*a, **k)
        except Exception:
            print("BUILD FAILED", fn.__name__, "->", traceback.format_exc().strip().splitlines()[-1])
    run.__wrapped_name__ = fn.__name__
    return run


# ── data ─────────────────────────────────────────────────────────────────────
from sklearn.datasets import load_iris, load_diabetes, make_classification
Xi, yi = load_iris(return_X_y=True)
Xd, yd = load_diabetes(return_X_y=True)
row_i = Xi[60].tolist()
row_d = Xd[3].tolist()
texts = ["great movie loved it", "terrible film hated it", "wonderful acting superb", "awful plot boring",
         "i loved this wonderful story", "boring terrible waste", "superb great fun", "hated the awful ending"] * 4
tl = [1, 0, 1, 0, 1, 0, 1, 0] * 4
TXT = "what a wonderful great film"


def dump_pickle(obj, name, protocol=None):
    p = OUT / name
    with open(p, "wb") as f:
        pickle.dump(obj, f, protocol=protocol)
    return p


def dump_joblib(obj, name, **kw):
    import joblib
    p = OUT / name
    joblib.dump(obj, p, **kw)
    return p


# ── sklearn: many estimator families, many save routes ───────────────────────────
@guard
def sklearn_family():
    from sklearn.linear_model import LogisticRegression, Ridge, SGDClassifier
    from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier,
                                  VotingClassifier, StackingClassifier, IsolationForest, ExtraTreesRegressor)
    from sklearn.svm import SVC, LinearSVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.naive_bayes import GaussianNB, MultinomialNB
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import Pipeline, make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.mixture import GaussianMixture

    def tab(id, model, kind, saver="pickle", fname=None, expect_fn=None, infer=True, **kw):
        model.fit(Xi, yi)
        ext = {"pickle": "pkl", "joblib": "joblib"}[saver]
        p = (dump_pickle if saver == "pickle" else dump_joblib)(model, fname or f"{id}.{ext}", **kw)
        add(id, p, kind, row_i, (expect_fn or (lambda m: m.predict(np.asarray([row_i]))[0]))(model), infer=infer)

    tab("sk_logreg_pkl", LogisticRegression(max_iter=300), "sklearn/linear/pickle")
    tab("sk_logreg_joblib", LogisticRegression(max_iter=300), "sklearn/linear/joblib", "joblib")
    tab("sk_logreg_joblib_z", LogisticRegression(max_iter=300), "sklearn/linear/joblib-compressed", "joblib", compress=3)
    for proto in (0, 2, 5):
        tab(f"sk_logreg_proto{proto}", LogisticRegression(max_iter=300), f"sklearn/pickle-protocol-{proto}", protocol=proto)
    tab("sk_rf", RandomForestClassifier(n_estimators=20, random_state=0), "sklearn/ensemble")
    tab("sk_gb", GradientBoostingClassifier(n_estimators=15, random_state=0), "sklearn/ensemble")
    tab("sk_hgb", HistGradientBoostingClassifier(max_iter=10, random_state=0), "sklearn/ensemble")
    tab("sk_svc_proba", SVC(probability=True, random_state=0), "sklearn/svm")
    tab("sk_linsvc", LinearSVC(max_iter=2000), "sklearn/svm")
    tab("sk_knn", KNeighborsClassifier(3), "sklearn/neighbors")
    tab("sk_tree", DecisionTreeClassifier(random_state=0), "sklearn/tree")
    tab("sk_mlp", MLPClassifier(hidden_layer_sizes=(8,), max_iter=300, random_state=0), "sklearn/neural")
    tab("sk_gnb", GaussianNB(), "sklearn/bayes")
    tab("sk_sgd", SGDClassifier(random_state=0), "sklearn/linear")
    tab("sk_ovr", OneVsRestClassifier(LogisticRegression(max_iter=300)), "sklearn/meta")
    tab("sk_calibrated", CalibratedClassifierCV(LogisticRegression(max_iter=300), cv=3), "sklearn/meta")
    tab("sk_voting", VotingClassifier([("a", LogisticRegression(max_iter=300)), ("b", DecisionTreeClassifier(random_state=0))]), "sklearn/meta")
    tab("sk_stacking", StackingClassifier([("a", DecisionTreeClassifier(random_state=0)), ("b", GaussianNB())], final_estimator=LogisticRegression(max_iter=300)), "sklearn/meta")
    tab("sk_scaler_lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)), "sklearn/pipeline")
    tab("sk_kmeans", KMeans(3, n_init=3, random_state=0), "sklearn/cluster-predict")
    tab("sk_gmm", GaussianMixture(3, random_state=0), "sklearn/mixture-predict")
    tab("sk_iforest", IsolationForest(n_estimators=20, random_state=0), "sklearn/anomaly")
    # transform-only (no predict): PCA
    pca = PCA(2).fit(Xi)
    p = dump_pickle(pca, "sk_pca.pkl")
    add("sk_pca_transform", p, "sklearn/transform-only", row_i, pca.transform(np.asarray([row_i]))[0], infer=True,
        note="no predict(): served through transform()")
    # regression incl. vector output
    r = Ridge().fit(Xd, yd)
    add("sk_ridge", dump_pickle(r, "sk_ridge.pkl"), "sklearn/regressor", row_d, r.predict(np.asarray([row_d]))[0], infer=True)
    mo = MultiOutputRegressor(Ridge()).fit(Xd, np.c_[yd, yd * 2])
    add("sk_multioutput", dump_pickle(mo, "sk_multioutput.pkl"), "sklearn/multi-output", row_d, mo.predict(np.asarray([row_d]))[0], infer=True)
    et = ExtraTreesRegressor(10, random_state=0).fit(Xd, yd)
    add("sk_extratrees_reg", dump_joblib(et, "sk_et.joblib"), "sklearn/regressor", row_d, et.predict(np.asarray([row_d]))[0], infer=True)

    # text
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, HashingVectorizer
    pt = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(texts, tl)
    add("sk_text_tfidf", dump_pickle(pt, "sk_text_tfidf.pkl"), "sklearn/text-pipeline", TXT, pt.predict([TXT])[0], infer=True)
    pn = make_pipeline(CountVectorizer(), MultinomialNB()).fit(texts, tl)
    add("sk_text_nb", dump_joblib(pn, "sk_text_nb.joblib"), "sklearn/text-pipeline", TXT, pn.predict([TXT])[0], infer=True)
    ph = make_pipeline(HashingVectorizer(n_features=64), SGDClassifier(random_state=0)).fit(texts, tl)
    add("sk_text_hash", dump_pickle(ph, "sk_text_hash.pkl"), "sklearn/text-pipeline", TXT, ph.predict([TXT])[0], infer=True)

    # DataFrame + ColumnTransformer: dict input
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    df = pd.DataFrame({"age": [20, 30, 40, 50, 60, 25, 35, 45], "city": ["a", "b", "a", "c", "b", "c", "a", "b"],
                       "inc": [1.0, 2.0, 3.0, 4.0, 5.0, 1.5, 2.5, 3.5]})
    y = [0, 1, 0, 1, 1, 0, 1, 0]
    ct = ColumnTransformer([("num", StandardScaler(), ["age", "inc"]), ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])])
    pdf = Pipeline([("prep", ct), ("clf", LogisticRegression())]).fit(df, y)
    s = {"age": 33, "city": "b", "inc": 2.2}
    add("sk_dataframe_pipeline", dump_pickle(pdf, "sk_df.pkl"), "sklearn/dataframe-columntransformer", s, pdf.predict(pd.DataFrame([s]))[0], infer=False)
    # model fit on DataFrame, queried with a list (feature_names_in_ set)
    lrdf = LogisticRegression(max_iter=300).fit(pd.DataFrame(Xi, columns=list("abcd")), yi)
    add("sk_fit_on_df_list_input", dump_pickle(lrdf, "sk_fitdf.pkl"), "sklearn/feature-names", row_i, lrdf.predict(pd.DataFrame([row_i], columns=list("abcd")))[0], infer=True)


@guard
def sklearn_sizes():
    from sklearn.ensemble import RandomForestClassifier
    X, y = make_classification(6000, 20, n_informative=10, random_state=0)
    rf = RandomForestClassifier(n_estimators=250, random_state=0).fit(X, y)
    row = X[0].tolist()
    p = dump_pickle(rf, "sk_rf_large.pkl")
    add("sk_rf_large", p, f"sklearn/large-{p.stat().st_size // 2**20}MB", row, rf.predict(np.asarray([row]))[0], infer=True)
    # over the 100 MB gate
    rf2 = RandomForestClassifier(n_estimators=1400, random_state=1).fit(X, y)
    p2 = dump_pickle(rf2, "sk_rf_huge.pkl")
    add("sk_rf_huge", p2, f"sklearn/huge-{p2.stat().st_size // 2**20}MB", row, rf2.predict(np.asarray([row]))[0], infer=True,
        note="over 100 MB: a known-library pickle is still loaded and validated")


# ── boosters ─────────────────────────────────────────────────────────────────
@guard
def boosters():
    import xgboost as xgb
    import lightgbm as lgb
    m = xgb.XGBClassifier(n_estimators=10).fit(Xi, yi)
    exp = m.predict(np.asarray([row_i]))[0]
    add("xgb_cls_pkl", dump_pickle(m, "xgb_cls.pkl"), "xgboost/sklearn-api/pickle", row_i, exp, infer=True)
    add("xgb_cls_joblib", dump_joblib(m, "xgb_cls.joblib"), "xgboost/sklearn-api/joblib", row_i, exp, infer=True)
    m.save_model(str(OUT / "xgb_native.json"))
    add("xgb_native_json", OUT / "xgb_native.json", "xgboost/native-json", row_i, None, infer=True, note="native booster: probabilities")
    m.save_model(str(OUT / "xgb_native.ubj"))
    add("xgb_native_ubj", OUT / "xgb_native.ubj", "xgboost/native-ubj", row_i, None, infer=True)
    reg = xgb.XGBRegressor(n_estimators=10).fit(Xd, yd)
    add("xgb_reg", dump_pickle(reg, "xgb_reg.pkl"), "xgboost/regressor", row_d, reg.predict(np.asarray([row_d]))[0], infer=True)
    bst = xgb.train({"objective": "multi:softprob", "num_class": 3}, xgb.DMatrix(Xi, yi), num_boost_round=5)
    add("xgb_booster_pkl", dump_pickle(bst, "xgb_booster.pkl"), "xgboost/booster/pickle", row_i, bst.predict(xgb.DMatrix(np.asarray([row_i])))[0], infer=True)
    big = xgb.XGBClassifier(n_estimators=300, max_depth=8).fit(*make_classification(4000, 30, n_informative=15, random_state=0))
    Xb = make_classification(4000, 30, n_informative=15, random_state=0)[0]
    p = dump_pickle(big, "xgb_big.pkl")
    add("xgb_big", p, f"xgboost/large-{p.stat().st_size // 2**20}MB", Xb[0].tolist(), big.predict(Xb[:1])[0], infer=True)

    l = lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(Xi, yi)
    add("lgb_cls_pkl", dump_pickle(l, "lgb_cls.pkl"), "lightgbm/sklearn-api", row_i, l.predict(np.asarray([row_i]))[0], infer=True)
    l.booster_.save_model(str(OUT / "lgb_native.txt"))
    add("lgb_native_txt", OUT / "lgb_native.txt", "lightgbm/native-txt", row_i, None, infer=True)
    add("lgb_booster_pkl", dump_pickle(l.booster_, "lgb_booster.pkl"), "lightgbm/booster/pickle", row_i, l.booster_.predict(np.asarray([row_i]))[0], infer=True)
    lr = lgb.LGBMRegressor(n_estimators=10, verbose=-1).fit(Xd, yd)
    add("lgb_reg", dump_joblib(lr, "lgb_reg.joblib"), "lightgbm/regressor", row_d, lr.predict(np.asarray([row_d]))[0], infer=True)

    try:
        import catboost as cb
        c = cb.CatBoostClassifier(iterations=10, verbose=0, allow_writing_files=False).fit(Xi, yi)
        add("cb_pkl", dump_pickle(c, "cb.pkl"), "catboost/pickle", row_i, np.asarray(c.predict(np.asarray([row_i]))).ravel()[0], infer=True)
        c.save_model(str(OUT / "cb_native.cbm"))
        add("cb_native_cbm", OUT / "cb_native.cbm", "catboost/native-cbm", row_i, None, infer=True)
    except ImportError:
        pass


# ── statsmodels (no template at all: pure understanding) ───────────────────────────
@guard
def statsmodels_family():
    import statsmodels.api as sm
    X = sm.add_constant(Xd[:, :3])
    res = sm.OLS(yd, X).fit()
    row = [1.0] + Xd[3, :3].tolist()
    add("sm_ols_pkl", dump_pickle(res, "sm_ols.pkl"), "statsmodels/OLSResults", row, res.predict(np.asarray([row]))[0], infer=False,
        note="results.predict(exog)")
    res.save(str(OUT / "sm_ols_saved.pickle"))
    add("sm_ols_save", OUT / "sm_ols_saved.pickle", "statsmodels/results.save", row, res.predict(np.asarray([row]))[0], infer=False)


# ── torch ────────────────────────────────────────────────────────────────────
@guard
def torch_family():
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    jtrace = getattr(torch.jit, 'trace', None) or __import__('torch.jit._trace', fromlist=['x']).trace
    jscript = getattr(torch.jit, 'script', None) or __import__('torch.jit._script', fromlist=['x']).script
    mlp = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 3)).eval()
    x4 = torch.tensor([row_i])
    with torch.no_grad():
        exp = mlp(x4)[0].tolist()
    jtrace(mlp, x4).save(str(OUT / "t_mlp_traced.pt"))
    add("torch_traced_mlp", OUT / "t_mlp_traced.pt", "torch/torchscript-traced", row_i, exp, infer=False)

    class Scripted(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 2)
        def forward(self, x):
            if x.sum() > 100:
                return self.fc(x) * 0
            return torch.softmax(self.fc(x), dim=-1)
    sc = jscript(Scripted().eval())
    with torch.no_grad():
        exp_sc = sc(x4)[0].tolist()
    sc.save(str(OUT / "t_scripted.pt"))
    add("torch_scripted_branching", OUT / "t_scripted.pt", "torch/torchscript-scripted", row_i, exp_sc, infer=False)

    conv = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 3)).eval()
    img = torch.rand(1, 1, 8, 8)
    with torch.no_grad():
        exp_c = conv(img)[0].tolist()
    # served input is one sample: the template adds the batch axis, so a sample is C x H x W
    jtrace(conv, img).save(str(OUT / "t_conv_traced.pt"))
    add("torch_traced_conv", OUT / "t_conv_traced.pt", "torch/torchscript-conv", img[0].tolist(), exp_c, infer=False)

    # not servable without the class: state_dict, checkpoint dict, full-model pickle
    torch.save(mlp.state_dict(), OUT / "t_state_dict.pt")
    add("torch_state_dict", OUT / "t_state_dict.pt", "torch/state_dict", row_i, None, mode="scaffold", note="needs the architecture")
    torch.save({"model": mlp.state_dict(), "epoch": 3, "optimizer": {"lr": 0.1}}, OUT / "t_checkpoint.pth")
    add("torch_checkpoint_dict", OUT / "t_checkpoint.pth", "torch/checkpoint-dict", row_i, None, mode="scaffold", note="training checkpoint")
    torch.save(mlp, OUT / "t_full_model.pt")
    add("torch_full_model_pickle", OUT / "t_full_model.pt", "torch/full-model-pickle", row_i, exp, infer=False,
        note="torch.save(model): a pickle of a known library class")

    # sizes
    big = nn.Sequential(nn.Linear(256, 2048), nn.ReLU(), nn.Linear(2048, 2048), nn.ReLU(), nn.Linear(2048, 10)).eval()
    xb = torch.randn(1, 256)
    with torch.no_grad():
        eb = big(xb)[0].tolist()
    jtrace(big, xb).save(str(OUT / "t_big_traced.pt"))
    sz = (OUT / "t_big_traced.pt").stat().st_size // 2**20
    add("torch_traced_big", OUT / "t_big_traced.pt", f"torch/torchscript-large-{sz}MB", xb[0].tolist(), eb, infer=False)

    # lstm
    class Lstm(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.LSTM(3, 5, batch_first=True)
            self.o = nn.Linear(5, 2)
        def forward(self, x):
            h, _ = self.l(x)
            return self.o(h[:, -1])
    ls = Lstm().eval()
    xs = torch.rand(1, 6, 3)
    with torch.no_grad():
        el = ls(xs)[0].tolist()
    jtrace(ls, xs).save(str(OUT / "t_lstm.pt"))
    add("torch_traced_lstm", OUT / "t_lstm.pt", "torch/torchscript-lstm", xs[0].tolist(), el, infer=False)

    # ONNX from torch
    torch.onnx.export(mlp, x4, str(OUT / "o_mlp.onnx"), input_names=["x"], output_names=["y"], dynamo=False)
    add("onnx_torch_mlp", OUT / "o_mlp.onnx", "onnx/from-torch-mlp", row_i, exp, infer=True)
    torch.onnx.export(conv, img, str(OUT / "o_conv.onnx"), input_names=["x"], output_names=["y"], dynamo=False)
    add("onnx_torch_conv", OUT / "o_conv.onnx", "onnx/from-torch-conv", img[0].tolist(), exp_c, infer=False,
        note="served input is one image; the batch axis is added")
    torch.onnx.export(mlp, x4, str(OUT / "o_mlp_dyn.onnx"), input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, dynamo=False)
    add("onnx_dynamic_batch", OUT / "o_mlp_dyn.onnx", "onnx/dynamic-batch", row_i, exp, infer=True)

    # safetensors weights only
    from safetensors.torch import save_file
    save_file({k: v.contiguous() for k, v in mlp.state_dict().items()}, str(OUT / "w.safetensors"))
    add("safetensors_weights", OUT / "w.safetensors", "safetensors/weights-only", row_i, None, mode="scaffold", note="weights without architecture")


# ── onnx from sklearn ──────────────────────────────────────────────────────
@guard
def onnx_sklearn():
    from skl2onnx import to_onnx
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = Xi.astype(np.float32)
    for id, m in (("onnx_sk_logreg", LogisticRegression(max_iter=300)), ("onnx_sk_rf", RandomForestClassifier(10, random_state=0)),
                  ("onnx_sk_pipeline", make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)))):
        m.fit(X, yi)
        onx = to_onnx(m, X[:1], target_opset=15, options={id_: {"zipmap": False} for id_ in [id(m)] } if False else None)
        p = OUT / f"{id}.onnx"
        p.write_bytes(onx.SerializeToString())
        add(id, p, "onnx/from-sklearn", row_i, m.predict(np.asarray([row_i], dtype=np.float32))[0], infer=True,
            note="multiple outputs: label then probabilities; the first output is the label")


# ── tensorflow / keras ────────────────────────────────────────────────────────
@guard
def keras_family():
    import tensorflow as tf
    import keras
    keras.utils.set_random_seed(0)
    m = keras.Sequential([keras.layers.Input((4,)), keras.layers.Dense(8, activation="relu"), keras.layers.Dense(3, activation="softmax")])
    m.compile("adam", "sparse_categorical_crossentropy")
    m.fit(Xi, yi, epochs=1, verbose=0)
    exp = m.predict(np.asarray([row_i], dtype="float32"), verbose=0)[0]
    m.save(str(OUT / "k_model.keras"))
    add("keras_native", OUT / "k_model.keras", "keras/.keras", row_i, exp, infer=True)
    try:
        m.save(str(OUT / "k_model.h5"))
        add("keras_h5", OUT / "k_model.h5", "keras/legacy-h5", row_i, exp, infer=True)
    except Exception as e:
        print("h5 save failed", e)
    try:
        m.export(str(OUT / "k_savedmodel"))
        add("tf_savedmodel_dir", OUT / "k_savedmodel", "tensorflow/savedmodel-dir", row_i, exp, infer=False, note="a directory with saved_model.pb")
    except Exception as e:
        print("savedmodel export failed", e)
    cnn = keras.Sequential([keras.layers.Input((8, 8, 1)), keras.layers.Conv2D(2, 3), keras.layers.GlobalAveragePooling2D(), keras.layers.Dense(2)])
    img = np.random.RandomState(1).rand(8, 8, 1).astype("float32")
    cnn.save(str(OUT / "k_cnn.keras"))
    add("keras_cnn", OUT / "k_cnn.keras", "keras/cnn", img.tolist(), cnn.predict(img[None], verbose=0)[0], infer=False)


# ── Hugging Face / sentence-transformers (tiny, random weights, no download) ────────
@guard
def hf_family():
    import torch
    from transformers import (BertConfig, BertForSequenceClassification, BertModel, BertTokenizerFast, GPT2Config, GPT2LMHeadModel,
                              pipeline)
    torch.manual_seed(0)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + "what a wonderful great film terrible boring movie the was i it loved hated".split()
    (OUT / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(str(OUT / "vocab.txt"))
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, num_labels=2,
                     max_position_embeddings=64)
    clf = BertForSequenceClassification(cfg).eval()
    d = OUT / "hf_bert_cls"
    clf.save_pretrained(d)
    tok.save_pretrained(d)
    pipe = pipeline("text-classification", model=str(d), tokenizer=str(d))
    add("hf_bert_seqcls", d, "transformers/dir/text-classification", TXT, pipe(TXT)[0], infer=True)
    enc = BertModel(cfg).eval()
    d2 = OUT / "hf_bert_features"
    enc.save_pretrained(d2)
    tok.save_pretrained(d2)
    fe = pipeline("feature-extraction", model=str(d2), tokenizer=str(d2))
    add("hf_bert_features", d2, "transformers/dir/feature-extraction", TXT, np.asarray(fe(TXT)[0]).mean(axis=0), infer=True)
    # sentence-transformers built on the same tiny bert
    try:
        from sentence_transformers import SentenceTransformer, models
        word = models.Transformer(str(d2))
        pool = models.Pooling(word.get_word_embedding_dimension())
        st = SentenceTransformer(modules=[word, pool], device="cpu")
        d3 = OUT / "st_tiny"
        st.save(str(d3))
        add("st_dir", d3, "sentence-transformers/dir", TXT, st.encode(TXT).tolist(), infer=True)
        dump_pickle(st, "st_pickle.pkl")
        add("st_pickle", OUT / "st_pickle.pkl", "sentence-transformers/pickle", TXT, st.encode(TXT).tolist(), infer=True)
    except Exception as e:
        print("sentence-transformers:", repr(e)[:150])
    # PEFT-like adapter folder is not servable on its own
    ad = OUT / "hf_adapter_only"
    ad.mkdir(exist_ok=True)
    (ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "base_model_name_or_path": "x"}), encoding="utf-8")
    (ad / "adapter_model.safetensors").write_bytes(b"\x00" * 16)
    add("hf_adapter_only", ad, "transformers/peft-adapter", TXT, None, mode="scaffold", note="adapter needs its base model")


# ── custom classes & odd containers ───────────────────────────────────────────
@guard
def custom_family():
    import zoomod
    add("c_callable_len", dump_pickle(zoomod.Length(), "c_len.pkl"), "custom/callable", "hello", 5)
    sc = zoomod.Scorer()
    add("c_transform_only", dump_pickle(sc, "c_scorer.pkl"), "custom/transform", [1, 2, 3], sc.transform([[1, 2, 3]])[0])
    add("c_dict_input", dump_pickle(zoomod.DictModel(), "c_dict.pkl"), "custom/dict-input", {"a": 2, "b": 5}, 7)
    add("c_text_tagger", dump_pickle(zoomod.TextTagger(), "c_tag.pkl"), "custom/predict-single-text", "tiny", "short",
        note="parameter is named `text`: a single item, not a batch")
    add("c_encoder", dump_pickle(zoomod.Encoder(), "c_enc.pkl"), "custom/encode", "abc", [97.0, 98.0, 99.0])
    w = zoomod.Weights()
    add("c_numpy_weights", dump_pickle(w, "c_w.pkl"), "custom/numpy-predict", [1.0, 1.0, 1.0], 6.0)
    add("c_module_function", dump_pickle(zoomod.double, "c_fn.pkl"), "custom/function", [1, 2, 3], [2, 4, 6])
    add("c_plain_dict_weights", dump_pickle({"w": [1.0, 2.0], "b": 0.5}, "c_dictw.pkl"), "container/dict-of-weights", [1, 1], None, mode="scaffold",
        note="data, not a model")
    np.save(OUT / "arr.npy", np.arange(12.0).reshape(3, 4))
    add("numpy_npy", OUT / "arr.npy", "container/npy", [1, 2, 3, 4], None, mode="scaffold")
    np.savez(OUT / "arr.npz", a=np.arange(4.0))
    add("numpy_npz", OUT / "arr.npz", "container/npz", [1, 2, 3, 4], None, mode="scaffold")
    (OUT / "cfg.json").write_text(json.dumps({"layers": [4, 3], "lr": 0.1}), encoding="utf-8")
    add("json_config_only", OUT / "cfg.json", "container/json", [1, 2, 3, 4], None, mode="scaffold")
    # same sklearn model, hidden behind odd names
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=300).fit(Xi, yi)
    dump_pickle(m, "model.bin")
    add("sk_ext_bin", OUT / "model.bin", "sklearn/odd-extension", row_i, m.predict(np.asarray([row_i]))[0], infer=True)
    dump_pickle(m, "model_noext")
    add("sk_no_extension", OUT / "model_noext", "sklearn/no-extension", row_i, m.predict(np.asarray([row_i]))[0], infer=True)
    dump_pickle(m, "weird name (v2) final.pkl")
    add("sk_spaces_in_name", OUT / "weird name (v2) final.pkl", "sklearn/spaces-parens-in-filename", row_i, m.predict(np.asarray([row_i]))[0], infer=True)
    dump_pickle(m, "модель.pkl")
    add("sk_unicode_name", OUT / "модель.pkl", "sklearn/unicode-filename", row_i, m.predict(np.asarray([row_i]))[0], infer=True)
    # model in a nested wrapper object
    dump_pickle({"model": m, "meta": {"trained": "today"}}, "sk_wrapped_dict.pkl")
    add("sk_wrapped_in_dict", OUT / "sk_wrapped_dict.pkl", "container/dict-wrapping-a-model", row_i, m.predict(np.asarray([row_i]))[0],
        infer=True, note="a dict holding a model")
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xi * 7 + 3)
    lr2 = LogisticRegression(max_iter=300).fit(sc.transform(Xi * 7 + 3), yi)
    dump_pickle({"scaler": sc, "model": lr2, "labels": ["a", "b", "c"]}, "bundle_scaler_model.pkl")
    add("bundle_dict_scaler_model", OUT / "bundle_scaler_model.pkl", "container/dict-scaler+model", row_i,
        lr2.predict(sc.transform(np.asarray([row_i])))[0], infer=True, note="the scaler must be applied, not dropped")
    dump_pickle((sc, lr2), "bundle_tuple.pkl")
    add("bundle_tuple_scaler_model", OUT / "bundle_tuple.pkl", "container/tuple-scaler+model", row_i,
        lr2.predict(sc.transform(np.asarray([row_i])))[0], infer=True)
    dump_pickle({"a": LogisticRegression(max_iter=300).fit(Xi, yi), "b": LogisticRegression(max_iter=300).fit(Xi, yi)}, "bundle_two_models.pkl")
    add("bundle_two_models_ambiguous", OUT / "bundle_two_models.pkl", "container/two-models", row_i, None, mode="scaffold",
        note="two predictors: which one is not for us to guess")


@guard
def hostile_and_broken():
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo PWNED > " + str(OUT / "PWNED.txt"),))
    dump_pickle(Evil(), "evil_os_system.pkl")
    add("evil_os_system", OUT / "evil_os_system.pkl", "hostile/os.system", [1], None, mode="refuse")

    class Evil2:
        def __reduce__(self):
            import builtins
            return (builtins.eval, ("__import__('pathlib').Path(r'" + str(OUT / "PWNED2.txt") + "').write_text('x')",))
    dump_pickle(Evil2(), "evil_eval.pkl")
    add("evil_eval", OUT / "evil_eval.pkl", "hostile/eval", [1], None, mode="refuse")
    # a real sklearn model with a payload bolted on after the STOP opcode is still a valid pickle of the model:
    # the hostile part is the reduce inside a container
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=300).fit(Xi, yi)
    dump_pickle({"model": m, "x": Evil()}, "evil_inside_container.pkl")
    add("evil_inside_container", OUT / "evil_inside_container.pkl", "hostile/inside-a-container", row_i, None, mode="refuse")
    (OUT / "empty.pkl").write_bytes(b"")
    add("empty_file", OUT / "empty.pkl", "broken/empty", [1], None, mode="error")
    full = (OUT / "sk_logreg_pkl.pkl").read_bytes() if (OUT / "sk_logreg_pkl.pkl").exists() else b"x" * 100
    (OUT / "truncated.pkl").write_bytes(full[: len(full) // 2])
    add("truncated_pickle", OUT / "truncated.pkl", "broken/truncated", row_i, None, mode="error")
    (OUT / "garbage.pkl").write_bytes(os.urandom(2048))
    add("random_bytes", OUT / "garbage.pkl", "broken/random-bytes", row_i, None, mode="error")
    (OUT / "notes.txt").write_text("hello this is not a model", encoding="utf-8")
    add("text_file", OUT / "notes.txt", "broken/text", row_i, None, mode="scaffold", note="readable but unrecognised: a scaffold, not a crash")
    (OUT / "bad.onnx").write_bytes(b"\x08\x00\x00\x00junk")
    add("corrupt_onnx", OUT / "bad.onnx", "broken/onnx", row_i, None, mode="error")
    (OUT / "bad.pt").write_bytes(b"PK\x03\x04junkjunk")
    add("corrupt_torch_zip", OUT / "bad.pt", "broken/torch-zip", row_i, None, mode="error")
    (OUT / "emptydir").mkdir(exist_ok=True)
    add("empty_directory", OUT / "emptydir", "broken/empty-dir", row_i, None, mode="error")



@guard
def extras():
    import zoomod
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    import pandas as pd
    p = make_pipeline(zoomod.AddOne(), LogisticRegression(max_iter=300)).fit(Xi, yi)
    add("sk_pipeline_custom_transformer", dump_pickle(p, "sk_custom_t.pkl"), "sklearn/pipeline-with-user-class", row_i,
        p.predict(np.asarray([row_i]))[0], infer=True, note="imports the user's own module: needs consent, then serves")
    # boosters trained on a DataFrame and queried by column name
    df = pd.DataFrame(Xi, columns=["sl", "sw", "pl", "pw"])
    sample = dict(zip(df.columns, row_i))
    import xgboost as xgb
    import lightgbm as lgb
    xm = xgb.XGBClassifier(n_estimators=8).fit(df, yi)
    add("xgb_dataframe_dict_input", dump_pickle(xm, "xgb_df.pkl"), "xgboost/trained-on-dataframe", sample, xm.predict(pd.DataFrame([sample]))[0], infer=False)
    lm = lgb.LGBMClassifier(n_estimators=8, verbose=-1).fit(df, yi)
    add("lgb_dataframe_dict_input", dump_pickle(lm, "lgb_df.pkl"), "lightgbm/trained-on-dataframe", sample, lm.predict(pd.DataFrame([sample]))[0], infer=False)
    # high dimensional
    from sklearn.datasets import make_classification
    Xh, yh = make_classification(300, 3000, n_informative=20, random_state=0)
    lh = LogisticRegression(max_iter=300).fit(Xh, yh)
    add("sk_highdim_3000", dump_pickle(lh, "sk_highdim.pkl"), "sklearn/3000-features", Xh[0].tolist(), lh.predict(Xh[:1])[0], infer=True)
    # custom entry points
    add("c_predict_proba_only", dump_pickle(zoomod.ProbaOnly(), "c_proba.pkl"), "custom/predict_proba-only", [1, 2], [0.25, 0.75],
        note="no predict(): predict_proba is the only entry point")
    add("c_keyword_only_predict", dump_pickle(zoomod.KwOnly(), "c_kw.pkl"), "custom/keyword-only-parameter", [1, 2, 3], 6,
        note="predict(self, *, X): cannot be called positionally", mode="ok")
    # torch: dict output
    import torch
    import torch.nn as nn
    jscript = getattr(torch.jit, "script", None) or __import__("torch.jit._script", fromlist=["x"]).script
    class TwoHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 2)
            self.b = nn.Linear(4, 1)
        def forward(self, x):
            return {"logits": self.a(x), "score": self.b(x)}
    th = jscript(TwoHeads().eval())
    xt = torch.tensor([row_i])
    with torch.no_grad():
        o = th(xt)
    th.save(str(OUT / "t_dict_out.pt"))
    add("torch_scripted_dict_output", OUT / "t_dict_out.pt", "torch/torchscript-dict-output", row_i,
        {"logits": o["logits"][0].tolist(), "score": o["score"][0].tolist()}, infer=False)
    # onnx: two named inputs, and an int64 input
    import onnx
    from onnx import helper, TensorProto
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 3])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    g = helper.make_graph([helper.make_node("Add", ["a", "b"], ["y"])], "two_in", [a, b], [y])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(OUT / "o_two_inputs.onnx"))
    add("onnx_two_named_inputs", OUT / "o_two_inputs.onnx", "onnx/two-inputs", {"a": [1, 2, 3], "b": [4, 5, 6]}, [5.0, 7.0, 9.0], infer=False,
        note="a dict of named inputs")
    xi = helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 3])
    yo = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3])
    g2 = helper.make_graph([helper.make_node("Cast", ["ids"], ["out"], to=TensorProto.FLOAT)], "cast", [xi], [yo])
    m2 = helper.make_model(g2, opset_imports=[helper.make_opsetid("", 13)])
    m2.ir_version = 8
    onnx.save(m2, str(OUT / "o_int64.onnx"))
    add("onnx_int64_input", OUT / "o_int64.onnx", "onnx/int64-ids", [3, 1, 2], [3.0, 1.0, 2.0], infer=False)
    # hf: generation and token classification
    try:
        from transformers import (BertConfig, BertForTokenClassification, BertTokenizerFast, GPT2Config, GPT2LMHeadModel, pipeline)
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + "what a wonderful great film terrible boring movie the was i it loved hated".split()
        tok = BertTokenizerFast(str(OUT / "vocab.txt"))
        cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, num_labels=3,
                         max_position_embeddings=64)
        tc = BertForTokenClassification(cfg).eval()
        d = OUT / "hf_bert_tokcls"
        tc.save_pretrained(d)
        tok.save_pretrained(d)
        pipe = pipeline("token-classification", model=str(d), tokenizer=str(d))
        add("hf_bert_tokencls", d, "transformers/dir/token-classification", TXT, pipe(TXT), infer=True)
        g = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_embd=32, n_layer=2, n_head=2, n_positions=64, bos_token_id=2, eos_token_id=3)).eval()
        d2 = OUT / "hf_gpt2_tiny"
        g.save_pretrained(d2)
        tok.save_pretrained(d2)
        gp = pipeline("text-generation", model=str(d2), tokenizer=str(d2))
        add("hf_gpt2_generate", d2, "transformers/dir/text-generation", "what a wonderful", gp("what a wonderful"), infer=True,
            note="greedy decoding is deterministic")
    except Exception as e:
        print("hf extras:", repr(e)[:160])

ONLY = [x for x in os.environ.get("ZOO_ONLY", "").split(",") if x]
for fn in (sklearn_family, sklearn_sizes, boosters, statsmodels_family, torch_family, onnx_sklearn, keras_family, hf_family, custom_family,
           hostile_and_broken, extras):
    if ONLY and fn.__wrapped_name__ not in ONLY:
        continue
    print("== building", fn.__wrapped_name__)
    fn()

if ONLY and (OUT / "manifest.json").exists():
    old = {e["id"]: e for e in json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))}
    for e in MANIFEST:
        old[e["id"]] = e
    MANIFEST = list(old.values())
(OUT / "manifest.json").write_text(json.dumps(MANIFEST, indent=1, default=str), encoding="utf-8")
print("artifacts:", len(MANIFEST))
