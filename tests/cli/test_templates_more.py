"""TorchScript, Hugging Face folders, sentence-transformers folders, directory artifacts."""
from __future__ import annotations

import ast
import json
import types

import pytest

from serveasy.cli.core.templates import deterministic_code, hf_task, suggest_sample_input


def _meta(framework, raw=None, load_format=None):
    from serveasy.cli.core.inspector import FieldValue
    return types.SimpleNamespace(
        framework=FieldValue(framework, "extractor", "high"),
        load_format=FieldValue(load_format, "extractor", "high") if load_format else None,
        class_hierarchy=[], feature_count=None, raw_facts=raw or {}, class_name="X",
        input_hint=None, output_hint=None, class_labels=None,
    )


def _compiles(code):
    ast.parse(code.load_body)
    ast.parse(code.predict_body)


@pytest.mark.parametrize("arch,task", [
    ("BertForSequenceClassification", "text-classification"),
    ("DistilBertForTokenClassification", "token-classification"),
    ("GPT2LMHeadModel", "text-generation"),
    ("LlamaForCausalLM", "text-generation"),
    ("RobertaForMaskedLM", "fill-mask"),
    ("T5ForConditionalGeneration", "text2text-generation"),
    ("ViTForImageClassification", "image-classification"),
    ("BertModel", "feature-extraction"),
])
def test_hf_architecture_maps_to_a_pipeline_task(arch, task):
    meta = _meta("transformers", {"is_directory": True, "hf_config": {"architectures": [arch]}})
    assert hf_task(meta) == task
    code = deterministic_code(meta, "/models/x")
    assert code is not None and task in code.load_body
    _compiles(code)


def test_hf_question_answering_has_no_template():
    meta = _meta("transformers", {"is_directory": True, "hf_config": {"architectures": ["BertForQuestionAnswering"]}})
    assert deterministic_code(meta, "/m") is None


def test_hf_peft_adapter_has_no_template():
    meta = _meta("transformers", {"is_directory": True, "is_peft_adapter": True,
                                  "hf_config": {"architectures": ["BertForSequenceClassification"]}})
    assert deterministic_code(meta, "/m") is None


def test_hf_text_models_get_a_sample_input():
    meta = _meta("transformers", {"is_directory": True, "hf_config": {"architectures": ["BertForSequenceClassification"]}})
    assert suggest_sample_input(meta) == '"this is a sample sentence"'


def test_sentence_transformers_folder_template():
    meta = _meta("sentence_transformers", {"is_directory": True})
    code = deterministic_code(meta, "/models/st")
    assert "SentenceTransformer('/models/st'" in code.load_body
    _compiles(code)


def test_torchscript_template_compiles_and_runs(tmp_path):
    torch = pytest.importorskip("torch")
    net = torch.nn.Sequential(torch.nn.Linear(3, 2))
    path = tmp_path / "net.pt"
    torch.jit.script(net).save(str(path))
    meta = _meta("pytorch", {}, load_format="torchscript")
    code = deterministic_code(meta, str(path))
    _compiles(code)
    ns: dict = {}
    exec("class M:\n" + "\n".join("    " + l for l in (code.load_body + "\n\n" + code.predict_body).splitlines()), ns)
    m = ns["M"]()
    m.load()
    out = m.predict([0.1, 0.2, 0.3])
    assert isinstance(out, list) and len(out) == 2


def test_state_dict_and_full_model_have_no_template():
    assert deterministic_code(_meta("pytorch", {}, load_format="state_dict"), "/m") is None
    assert deterministic_code(_meta("pytorch", {}, load_format="full_model"), "/m") is None


def test_torchscript_deploys_end_to_end_without_an_llm(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from serveasy.cli.commands.deploy import run_deploy
    net = torch.nn.Sequential(torch.nn.Linear(3, 2))
    path = tmp_path / "net.pt"
    torch.jit.script(net).save(str(path))
    models = tmp_path / "models"
    monkeypatch.setenv("MODELS_DIR", str(models))
    run_deploy(str(path), name="ts", version="v1", device="cpu", routing="static",
               sample_input="[0.1, 0.2, 0.3]", yes=True)
    record = json.loads((models / "ts" / "v1" / "metadata.json").read_text())
    assert record["generated_by"] == "template" and record["validated"] is True
    assert record["framework"] == "pytorch"


def test_directory_artifacts_are_copied_whole(tmp_path, monkeypatch):
    from serveasy.cli.core.writer import write_deployment
    from serveasy.cli.core.prompts import DeployAnswers
    src = tmp_path / "hf"
    (src / "sub").mkdir(parents=True)
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "sub" / "w.bin").write_bytes(b"123")
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    answers = DeployAnswers(name="d", version="v1", device="cpu", routing="static",
                            sample_input='"x"', allow_load=False)
    write_deployment(_meta("transformers", {"is_directory": True}), answers, str(src),
                     load_body="def load(self):\n    pass", predict_body="def predict(self, x):\n    return x",
                     generated_by="template")
    dest = tmp_path / "models" / "d" / "v1"
    assert (dest / "hf" / "sub" / "w.bin").read_bytes() == b"123"
    record = json.loads((dest / "metadata.json").read_text())
    assert record["artifact"]["directory"] is True and record["artifact"]["files"] == 2
