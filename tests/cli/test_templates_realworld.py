"""Template behaviour found by deploying real artifacts (ONNX with several inputs, TorchScript dict outputs, HF numpy scores)."""
from __future__ import annotations

import pytest

from serveasy.cli.core.inspector import ArtifactMetadata
from serveasy.cli.core.templates import _HF_PREDICT, _ONNX_LOAD, _ONNX_PREDICT, _TORCHSCRIPT_PREDICT, ladder


def _build(load: str, predict: str, ns: dict) -> object:
    src = "class M:\n" + "\n".join("    " + l for l in (load.format(path="p") if "{path" in load else load).splitlines()) + "\n" + \
          "\n".join("    " + l for l in predict.splitlines()) + "\n"
    exec(src, ns)
    return ns["M"]()


def test_onnx_template_feeds_every_named_input():
    np = pytest.importorskip("numpy")
    ort = pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    import tempfile, os
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 3])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    m = helper.make_model(helper.make_graph([helper.make_node("Add", ["a", "b"], ["y"])], "g", [a, b], [y]),
                          opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    path = os.path.join(tempfile.mkdtemp(), "two.onnx")
    onnx.save(m, path)
    obj = _build(_ONNX_LOAD.replace("{path!r}", repr(path)), _ONNX_PREDICT, {})
    obj.load()
    assert obj.predict({"a": [1, 2, 3], "b": [4, 5, 6]}) == [5.0, 7.0, 9.0]


def test_torchscript_template_returns_every_named_output():
    torch = pytest.importorskip("torch")
    class Out:
        def __call__(self, t):
            return {"logits": t * 2, "score": t.sum(dim=1, keepdim=True)}
    ns: dict = {}
    src = "class M:\n" + "\n".join("    " + l for l in _TORCHSCRIPT_PREDICT.splitlines()) + "\n"
    exec(src, ns)
    obj = ns["M"]()
    obj._model = Out()
    assert obj.predict([1.0, 2.0]) == {"logits": [2.0, 4.0], "score": [3.0]}


def test_hf_template_returns_plain_json_for_numpy_scores():
    np = pytest.importorskip("numpy")
    import json
    ns: dict = {}
    exec("class M:\n" + "\n".join("    " + l for l in _HF_PREDICT.splitlines()) + "\n", ns)
    obj = ns["M"]()
    obj._pipe = lambda x: [[{"entity": "LABEL_1", "score": np.float32(0.5), "index": np.int64(1)}]]
    out = obj.predict("hello")
    json.dumps(out)                                         # numpy scalars would raise here
    assert out == [{"entity": "LABEL_1", "score": 0.5, "index": 1}]


def test_predict_proba_is_an_entry_point_when_nothing_else_exists():
    meta = ArtifactMetadata(framework="generic", class_name="X", class_hierarchy=["X"], input_hint=None, output_hint=None,
                            feature_count=None, class_labels=None, artifact_path="a.pkl", artifact_size_mb=0.0,
                            raw_facts={"format": "pickle", "methods": ["predict_proba"]})
    first = ladder(meta, "a.pkl")[0].predict_body
    assert "predict_proba" in first


def test_predict_proba_does_not_outrank_predict():
    meta = ArtifactMetadata(framework="generic", class_name="X", class_hierarchy=["X"], input_hint=None, output_hint=None,
                            feature_count=None, class_labels=None, artifact_path="a.pkl", artifact_size_mb=0.0,
                            raw_facts={"format": "pickle", "methods": ["predict", "predict_proba"]})
    assert ".predict(" in ladder(meta, "a.pkl")[0].predict_body
