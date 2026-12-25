"""init / deploy.yaml, package, export, targets, snippets, benchmark, expose, recommend, --explain, fix --dry-run.

Nothing here reaches a platform: every runner and process launcher is a fake."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import types
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from conftest import FIXTURE  # one definition, in tests/conftest.py


@pytest.fixture(scope="module")
def deployed(tmp_path_factory):
    """sentiment deployed once (v1) into a throwaway models dir; env restored afterwards."""
    from serveasy.cli.commands.deploy import run_deploy
    models = tmp_path_factory.mktemp("models")
    mp = pytest.MonkeyPatch()
    mp.setenv("MODELS_DIR", str(models))
    mp.setattr("serveasy.cli.commands.deploy._is_interactive", lambda: False)
    run_deploy(str(FIXTURE), name="sent", version="v1", device="cpu", routing="static",
               sample_input='"this movie was great"', yes=True)
    yield models
    mp.undo()


@pytest.fixture
def env(deployed, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELS_DIR", str(deployed))
    monkeypatch.chdir(tmp_path)
    return deployed


# ---- the deployment record ---------------------------------------------------------------------------------

def test_deploy_writes_a_complete_record(deployed):
    rec = json.loads((deployed / "sent" / "v1" / "metadata.json").read_text())
    assert rec["framework"] == "sklearn" and rec["generated_by"] == "template" and rec["validated"] is True
    assert rec["artifact"]["sha256"] and rec["components"]["level"] == "embedded"
    assert rec["device"] == "cpu" and rec["sample_input"] == '"this movie was great"'


# ---- init + deploy.yaml --------------------------------------------------------------------------------------

def test_init_writes_a_yaml_that_deploy_can_read(env, tmp_path):
    from serveasy.cli.commands.init import run_init
    from serveasy.cli.core.deploy_config import load_config
    out = tmp_path / "deploy.yaml"
    run_init(str(FIXTURE), out=str(out), name="fromyaml")
    cfg = load_config(out)
    assert cfg["name"] == "fromyaml" and cfg["device"] == "cpu" and cfg["routing"] == "static"
    assert Path(cfg["artifact"]).name == "sentiment.pkl"
    assert json.loads(cfg["sample_input"]) == "this is a sample sentence"


def test_init_refuses_to_overwrite_without_force(env, tmp_path):
    from serveasy.cli.commands.init import run_init
    out = tmp_path / "deploy.yaml"
    out.write_text("name: keep", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_init(str(FIXTURE), out=str(out))
    assert out.read_text() == "name: keep"
    run_init(str(FIXTURE), out=str(out), force=True)
    assert "artifact" in out.read_text()


@pytest.mark.parametrize("text,msg", [
    ("nme: x", "unknown key"),
    ("device: tpu", "device must be one of"),
    ("allow_load: maybe", "wrong type"),
    ("- a\n- b", "mapping"),
])
def test_deploy_yaml_validation(tmp_path, text, msg):
    from serveasy.cli.core.deploy_config import load_config
    p = tmp_path / "deploy.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=msg):
        load_config(p)


def test_deploy_yaml_converts_structured_sample_input_to_json(tmp_path):
    from serveasy.cli.core.deploy_config import load_config
    p = tmp_path / "deploy.yaml"
    p.write_text("artifact: m.pkl\nsample_input: [1, 2, 3]\nversion: 4\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg["sample_input"] == "[1, 2, 3]" and cfg["version"] == "4"
    assert os.path.isabs(cfg["artifact"])


def test_cli_deploy_reads_deploy_yaml_and_flags_win(env, tmp_path, monkeypatch):
    from serveasy.cli import __main__ as cli
    (tmp_path / "deploy.yaml").write_text(
        f"artifact: {json.dumps(str(FIXTURE))}\nname: yamlname\nversion: v1\ndevice: cpu\nrouting: static\n"
        "sample_input: '\"great\"'\n", encoding="utf-8")
    seen = {}
    monkeypatch.setattr("serveasy.cli.commands.deploy.run_deploy", lambda **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", ["serveasy", "deploy", "--name", "flagname"])
    cli.main()
    assert seen["name"] == "flagname" and seen["version"] == "v1" and seen["artifact_path"].endswith("sentiment.pkl")


# ---- package -----------------------------------------------------------------------------------------------------

def test_package_is_complete_and_verifiable(env, tmp_path):
    from serveasy.targets import build_package
    from serveasy.targets.package import verify_package
    pkg = build_package("sent", "v1", out_dir=tmp_path / "dist")
    assert (pkg.model_dir / "definition.py").is_file() and (pkg.model_dir / "metadata.json").is_file()
    assert json.loads((pkg.root / "models" / "routes.json").read_text()) == {"sent": {"strategy": "static", "version": "v1"}}
    reqs = (pkg.root / "requirements.txt").read_text().splitlines()
    assert reqs[0] == "serveasy" and any(r.startswith("scikit-learn==") for r in reqs)
    assert verify_package(pkg.root) == []
    with zipfile.ZipFile(pkg.zip_path) as z:
        assert "sent-v1/manifest.json" in z.namelist()
    (pkg.model_dir / "definition.py").write_text("tampered", encoding="utf-8")
    assert verify_package(pkg.root) == ["changed: models/sent/v1/definition.py"]


def test_package_unknown_model_is_an_error(env, tmp_path):
    from serveasy.targets import build_package
    with pytest.raises(FileNotFoundError):
        build_package("ghost", "v1", out_dir=tmp_path)


def test_the_packaged_models_folder_serves_by_itself(env, tmp_path):
    from serveasy.domain.registry.registry import ModelRegistry
    from serveasy.targets import build_package
    pkg = build_package("sent", "v1", out_dir=tmp_path / "dist", make_zip=False)
    reg = ModelRegistry(models_dir=pkg.root / "models")
    assert reg.get("sent", "v1").run("this movie was great") in (0, 1)


# ---- targets --------------------------------------------------------------------------------------------------------

def _pkg(env, tmp_path):
    from serveasy.targets import build_package
    return build_package("sent", "v1", out_dir=tmp_path / "dist", make_zip=False)


@pytest.mark.parametrize("target,expected", [
    ("docker", ["Dockerfile", "docker-compose.yml", "requirements.docker.txt", ".dockerignore"]),
    ("modal", ["modal_app.py", "requirements.docker.txt"]),
    ("replicate", ["cog.yaml", "predict.py"]),
    ("bentoml", ["service.py", "bentofile.yaml"]),
    ("ray", ["serve_app.py"]),
    ("sagemaker", ["code/inference.py", "code/requirements.txt"]),
])
def test_every_target_writes_valid_files(env, tmp_path, target, expected):
    import ast
    from serveasy.targets import get_adapter
    pkg = _pkg(env, tmp_path)
    files = get_adapter(target).prepare(pkg, pkg.root)
    names = {str(f.relative_to(pkg.root)).replace("\\", "/") for f in files}
    assert set(expected) <= names
    for f in files:
        if f.suffix == ".py":
            ast.parse(f.read_text(encoding="utf-8"))
        if f.suffix in (".yaml", ".yml"):
            import yaml
            yaml.safe_load(f.read_text(encoding="utf-8"))


def test_dockerfile_does_not_depend_on_serveasy_being_on_pypi(env, tmp_path):
    from serveasy.targets import get_adapter
    pkg = _pkg(env, tmp_path)
    get_adapter("docker").prepare(pkg, pkg.root)
    text = (pkg.root / "Dockerfile").read_text()
    assert "ARG SERVEASY_SPEC=serveasy" in text and "--host\", \"0.0.0.0" in text
    assert not any(l.startswith("serveasy") for l in (pkg.root / "requirements.docker.txt").read_text().splitlines())


def test_automated_target_dry_run_runs_nothing(env, tmp_path):
    from serveasy.targets import get_adapter
    pkg = _pkg(env, tmp_path)
    calls = []
    res = get_adapter("docker").deploy(pkg, pkg.root, dry_run=True, runner=lambda *a, **k: calls.append(a))
    assert not calls and res.ok and not res.executed
    assert res.steps[0].startswith("docker build") and res.steps[1].startswith("docker run")


def test_automated_target_runs_commands_in_order_when_confirmed(env, tmp_path, monkeypatch):
    from serveasy.targets import get_adapter
    adapter = get_adapter("modal")
    monkeypatch.setattr(adapter, "missing_tools", lambda: [])
    pkg = _pkg(env, tmp_path)
    seen = []
    def fake(cmd, **kw):
        seen.append((cmd, kw["cwd"]))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    res = adapter.deploy(pkg, pkg.root, dry_run=False, runner=fake)
    assert res.ok and res.executed and seen == [(["modal", "deploy", "modal_app.py"], str(pkg.root))]


def test_automated_target_stops_at_first_failure_and_reports_it(env, tmp_path, monkeypatch):
    from serveasy.targets import get_adapter
    adapter = get_adapter("docker")
    monkeypatch.setattr(adapter, "missing_tools", lambda: [])
    pkg = _pkg(env, tmp_path)
    seen = []
    def fake(cmd, **kw):
        seen.append(cmd[1])
        return subprocess.CompletedProcess(cmd, 1, "", "boom: no daemon")
    res = adapter.deploy(pkg, pkg.root, dry_run=False, runner=fake)
    assert not res.ok and seen == ["build"] and "no daemon" in res.message


def test_missing_platform_tool_is_reported_not_attempted(env, tmp_path, monkeypatch):
    from serveasy.targets import get_adapter
    adapter = get_adapter("docker")
    monkeypatch.setattr("shutil.which", lambda _: None)
    pkg = _pkg(env, tmp_path)
    called = []
    res = adapter.deploy(pkg, pkg.root, dry_run=False, runner=lambda *a, **k: called.append(1))
    assert not res.ok and not called and "docker" in res.message


def test_guided_and_export_targets_never_run_anything(env, tmp_path):
    from serveasy.targets import get_adapter
    pkg = _pkg(env, tmp_path)
    for name in ("replicate", "bentoml", "ray", "sagemaker"):
        res = get_adapter(name).deploy(pkg, pkg.root, dry_run=False, runner=lambda *a, **k: pytest.fail("ran"))
        assert res.ok and not res.executed and res.steps


def test_local_adapter_starts_the_server_through_the_runner(env, tmp_path):
    from serveasy.targets import get_adapter
    pkg = _pkg(env, tmp_path)
    started = []
    proc = types.SimpleNamespace(pid=4242)
    res = get_adapter("local").deploy(pkg, pkg.root, dry_run=False, runner=lambda cmd, **kw: started.append(cmd) or proc)
    assert res.executed and res.url == "http://localhost:8000"
    assert "serve" in started[0] and (pkg.root / ".serveasy.pid").read_text() == "4242"


def test_unknown_target_lists_choices():
    from serveasy.targets import get_adapter
    with pytest.raises(ValueError, match="docker"):
        get_adapter("heroku")


def test_deploy_target_only_runs_after_yes(env, tmp_path, monkeypatch):
    from serveasy.cli.commands import deploy as d
    from serveasy.targets import get_adapter
    adapter = get_adapter("docker")
    monkeypatch.setattr(adapter, "missing_tools", lambda: [])
    runs = []
    monkeypatch.setattr("serveasy.targets.base.subprocess.run", lambda cmd, **kw: runs.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    answers = types.SimpleNamespace(name="sent", version="v1")
    d._handle_target("docker", answers, yes=False, is_tty=False)
    assert runs == []                                  # no confirmation, nothing ran
    d._handle_target("docker", answers, yes=True, is_tty=False)
    assert [c[1] for c in runs] == ["build", "run"]


# ---- snippets -------------------------------------------------------------------------------------------------------

def test_snippets_use_the_recorded_sample_and_compile(env):
    import ast
    from serveasy.cli.commands.snippets import render
    from serveasy.cli.core.refs import record_of
    s = render("sent", "v1", record_of("sent", "v1"), host="http://h:9", api_key="k")
    assert "this movie was great" in s["curl"] and "http://h:9/predict" in s["curl"] and "X-API-Key: k" in s["curl"]
    ast.parse(s["python"]); ast.parse(s["embed"])
    assert "fetch(" in s["javascript"]


def test_ref_resolution(env):
    from serveasy.cli.core.refs import resolve_ref
    assert resolve_ref("sent") == ("sent", "v1") and resolve_ref("sent:v1") == ("sent", "v1")
    with pytest.raises(ValueError, match="no version"):
        resolve_ref("sent:v9")
    with pytest.raises(ValueError, match="No deployed model"):
        resolve_ref("ghost")


# ---- benchmark -------------------------------------------------------------------------------------------------------

def test_benchmark_in_process(env, capsys):
    from serveasy.cli.commands.benchmark import run_benchmark
    run_benchmark("sent", n=8, warmup=1, as_json=True)
    stats = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert stats["requests"] == 8 and stats["errors"] == 0 and stats["p50_ms"] <= stats["p99_ms"] and stats["throughput_rps"] > 0


def test_benchmark_http_against_a_local_server(env, capsys):
    from serveasy.cli.commands.benchmark import run_benchmark

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(b'{"result": 1}')
        def log_message(self, *a): pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
    try:
        run_benchmark("sent", n=6, warmup=1, url=f"http://127.0.0.1:{srv.server_port}", concurrency=2, as_json=True)
    finally:
        srv.shutdown()
    stats = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert stats["requests"] == 6 and stats["errors"] == 0 and "HTTP" in stats["mode"]


def test_percentiles():
    from serveasy.cli.commands.benchmark import percentile, summarise
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([], 99) == 0.0
    s = summarise([0.001, 0.002, 0.003], 0.01, errors=1)
    assert s["requests"] == 4 and s["errors"] == 1 and s["max_ms"] == 3.0


# ---- expose ----------------------------------------------------------------------------------------------------------

class _Proc:
    def __init__(self, stderr_lines=()):
        self.terminated = False
        self.stderr = iter(())
        import io
        self.stderr = io.StringIO("".join(stderr_lines))
    def poll(self): return None
    def terminate(self): self.terminated = True
    def wait(self, timeout=None): return 0
    def kill(self): pass


def test_ngrok_provider_reads_the_url_from_its_local_api():
    from serveasy.exposure import get_provider
    proc = _Proc()
    t = get_provider("ngrok").start(
        8000, popen=lambda *a, **k: proc,
        http_get=lambda url: {"tunnels": [{"public_url": "http://x"}, {"public_url": "https://abc.ngrok.app"}]},
        timeout=2)
    assert t.url == "https://abc.ngrok.app"
    t.stop(); assert proc.terminated


def test_cloudflared_provider_reads_the_url_from_stderr():
    from serveasy.exposure import get_provider
    proc = _Proc(["INF starting\n", "INF |  https://quiet-river-1234.trycloudflare.com  |\n"])
    t = get_provider("cloudflared").start(8000, popen=lambda *a, **k: proc, timeout=3)
    assert t.url == "https://quiet-river-1234.trycloudflare.com"


def test_provider_that_never_reports_a_url_is_stopped_and_errors():
    from serveasy.exposure import ExposureError, get_provider
    proc = _Proc(["nothing useful\n"])
    with pytest.raises(ExposureError):
        get_provider("cloudflared").start(8000, popen=lambda *a, **k: proc, timeout=1)
    assert proc.terminated


def test_expose_needs_a_confirmation_non_interactively(monkeypatch, capsys):
    from serveasy.cli.commands.expose import run_expose
    monkeypatch.setattr("serveasy.exposure.base.ExposureProvider.available", lambda self: True)
    monkeypatch.setattr("serveasy.cli.commands.expose._is_interactive", lambda: False)
    started = []
    with pytest.raises(SystemExit):
        run_expose(provider="ngrok", popen=lambda *a, **k: started.append(1))
    assert not started


def test_expose_with_yes_prints_the_url_and_warns(monkeypatch, capsys):
    from serveasy.cli.commands.expose import run_expose
    monkeypatch.setattr("serveasy.exposure.base.ExposureProvider.available", lambda self: True)
    run_expose(provider="cloudflared", yes=True, hold=False,
               popen=lambda *a, **k: _Proc(["https://a-b.trycloudflare.com\n"]))
    out = capsys.readouterr().out
    assert "https://a-b.trycloudflare.com" in out and "public internet" in out


def test_expose_without_the_binary_says_how_to_install(monkeypatch, capsys):
    from serveasy.cli.commands.expose import run_expose
    monkeypatch.setattr("shutil.which", lambda _: None)
    with pytest.raises(SystemExit):
        run_expose(provider="ngrok", yes=True)
    assert "ngrok.com" in capsys.readouterr().out


def test_modes_describe_how_to_reach_the_server():
    from serveasy.cli.commands.expose import describe_modes
    m = describe_modes(8123)
    assert m["local"] == "http://localhost:8123" and "--host 0.0.0.0" in m["lan"] and "expose" in m["public"]


# ---- recommend ---------------------------------------------------------------------------------------------------------

def test_recommend_ranks_targets_for_a_small_cpu_model(env):
    from serveasy import recommend as rec
    from serveasy.cli.core.refs import record_of
    r = record_of("sent", "v1")
    caps = rec.capabilities(r)
    assert {"text", "small", "cpu_ok", "self_contained", "preprocessing_embedded"} <= set(caps)
    ranked = rec.recommend(r)
    assert ranked[0]["target"] == "docker" and ranked[-1]["target"] in ("replicate", "sagemaker", "ray")
    assert all(0 <= x["score"] <= 100 for x in ranked)


def test_recommend_prefers_gpu_platforms_for_a_big_generative_model():
    from serveasy import recommend as rec
    r = {"framework": "transformers", "hf_config": {"architectures": ["LlamaForCausalLM"]},
         "artifact": {"size_bytes": 8 * 1024 ** 3}, "generated_by": "template", "validated": True, "sample_input": "x"}
    caps = rec.capabilities(r)
    assert {"generative", "large", "gpu_required"} <= set(caps)
    top = [x["target"] for x in rec.recommend(r)[:3]]
    assert "modal" in top and "local" not in top


def test_readiness_scores_and_explains():
    from serveasy import recommend as rec
    assert rec.readiness({"framework": "sklearn", "validated": True, "sample_input": "x", "generated_by": "template"})["level"] == "ready"
    scaffold = rec.readiness({"framework": "sklearn", "generated_by": "scaffold", "sample_input": None})
    assert scaffold["level"] == "blocked" and any("scaffold" in f["why"] for f in scaffold["factors"])
    unvalidated = rec.readiness({"framework": "sklearn", "validated": False, "sample_input": "x"})
    assert unvalidated["score"] == 75 and unvalidated["level"] == "needs_work"


def test_recommend_command_for_a_deployed_model_and_an_artifact(env, capsys):
    from serveasy.cli.commands.recommend import run_recommend
    run_recommend("sent", as_json=True)
    out = json.loads(capsys.readouterr().out)
    assert out["model"] == "sent:v1" and out["readiness"]["score"] >= 80 and out["targets"]
    run_recommend(str(FIXTURE), as_json=True)
    assert json.loads(capsys.readouterr().out)["model"].endswith("sentiment.pkl")


# ---- deploy --explain / --mode --------------------------------------------------------------------------------------------

def test_explain_says_what_why_and_what_next(env, tmp_path, monkeypatch, capsys):
    from serveasy.cli.commands.deploy import run_deploy
    run_deploy(str(FIXTURE), name="exp", version="v1", device="cpu", routing="canary",
               sample_input='"great"', yes=True, dry_run=True, explain=True)
    out = capsys.readouterr().out
    assert "Explain" in out and "known ML libraries" in out and "built-in sklearn template" in out
    flat = " ".join(out.split())                         # the console wraps long lines
    assert "no earlier version to canary against" in flat and "Readiness" in flat
    assert not (env / "exp").exists()                   # --dry-run still writes nothing


def test_mode_lan_prints_the_serve_command(env, capsys):
    from serveasy.cli.commands.deploy import _print_endpoints
    _print_endpoints("lan")
    out = capsys.readouterr().out
    assert "--host 0.0.0.0" in out and "real API keys" in out
    _print_endpoints("public")
    assert "Nothing was exposed" in capsys.readouterr().out


# ---- fix ---------------------------------------------------------------------------------------------------------------------

_BROKEN = '''
from serveasy.domain.models.base import BaseModel
from serveasy.domain.processing.pre import IdentityPreprocessor
from serveasy.domain.processing.post import IdentityPostprocessor
from serveasy.domain.pipelines.base import InferencePipeline
MODEL_NAME = "m"
MODEL_VERSION = "v1"

class MyHandWrittenModel(BaseModel):
    def load(self) -> None:
        pass

    def predict(self, x):
        raise RuntimeError("bug")

def build_pipeline():
    m = MyHandWrittenModel(); m.load()
    return InferencePipeline(IdentityPreprocessor(), m, IdentityPostprocessor())
'''


def test_fix_finds_a_renamed_model_class():
    import ast
    from serveasy.cli.commands.fix import _find_model_class, _splice_methods
    assert _find_model_class(ast.parse(_BROKEN)).name == "MyHandWrittenModel"
    fixed = _splice_methods(_BROKEN, "def load(self) -> None:\n    pass", "def predict(self, x):\n    return x")
    assert "raise RuntimeError" not in fixed and "return x" in fixed


def test_fix_dry_run_shows_the_diff_and_writes_nothing(tmp_path, monkeypatch, capsys):
    from serveasy.cli.commands import fix as fixmod
    from serveasy.cli.core.agent import GeneratedCode
    d = tmp_path / "m" / "v1"; d.mkdir(parents=True)
    (d / "definition.py").write_text(_BROKEN, encoding="utf-8")
    monkeypatch.setattr(fixmod, "llm_fix", lambda *a, **k: GeneratedCode(
        load_body="def load(self) -> None:\n    pass", predict_body="def predict(self, x):\n    return x", raw="r"))
    fixmod.run_fix(str(d), sample_input="3", yes=True, dry_run=True)
    assert (d / "definition.py").read_text(encoding="utf-8") == _BROKEN
    out = capsys.readouterr().out
    assert "Dry run" in out and "+    return x" in out.replace("  ", " ") or "return x" in out
    fixmod.run_fix(str(d), sample_input="3", yes=True)
    assert "return x" in (d / "definition.py").read_text(encoding="utf-8")


# ---- the new subcommands exist ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cmd", ["init", "package", "export", "snippets", "benchmark", "recommend", "expose", "deploy", "fix"])
def test_subcommands_have_help(cmd):
    r = subprocess.run([sys.executable, "-m", "serveasy.cli", cmd, "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "usage" in r.stdout.lower()
