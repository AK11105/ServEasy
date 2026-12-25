"""Issue #95: production paths that had no test (expose, deploy.yaml, exposure helpers)."""
from __future__ import annotations

import pytest

from serveasy.cli.commands import expose as expose_cmd
from serveasy.cli.core.deploy_config import load_config, render_config
from serveasy.exposure import ExposureError, get_provider, list_providers
from serveasy.exposure.base import Tunnel, lan_ip


# ---- deploy.yaml -----------------------------------------------------------------
def test_render_then_load_round_trip(tmp_path):
    text = render_config(artifact="m.pkl", name="m", version="v2", device="cpu", routing="canary",
                         sample_input="[1, 2]", framework="sklearn")
    f = tmp_path / "deploy.yaml"
    f.write_text(text, encoding="utf-8")
    cfg = load_config(f)
    assert cfg["name"] == "m" and cfg["version"] == "v2" and cfg["routing"] == "canary"
    assert cfg["sample_input"] == "[1, 2]" and cfg["framework"] == "sklearn"
    assert cfg["artifact"] == str((tmp_path / "m.pkl").resolve())


@pytest.mark.parametrize("body,fragment", [
    ("device: tpu", "must be one of"),
    ("name: [1, 2]", "wrong type"),
    ("- a\n- b", "mapping"),
    ("name: [", "not valid YAML"),
    ("version: true", "wrong type"),
])
def test_bad_config_is_rejected_with_the_key_named(tmp_path, body, fragment):
    f = tmp_path / "deploy.yaml"
    f.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=fragment):
        load_config(f)


def test_missing_config_points_to_init(tmp_path):
    with pytest.raises(ValueError, match="serveasy init"):
        load_config(tmp_path / "nope.yaml")


def test_structured_sample_input_and_numeric_version_are_normalised(tmp_path):
    f = tmp_path / "deploy.yaml"
    f.write_text("version: 4\nsample_input: [1, 2, 3]\n", encoding="utf-8")
    cfg = load_config(f)
    assert cfg["version"] == "4" and cfg["sample_input"] == "[1, 2, 3]"


# ---- expose ----------------------------------------------------------------------
class _FakeProc:
    def __init__(self):
        self.terminated = False

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


def _fake_provider(monkeypatch, *, available=True, start=None):
    prov = get_provider("ngrok")
    monkeypatch.setattr(type(prov), "available", lambda self: available)
    if start:
        monkeypatch.setattr(type(prov), "start", start)
    return prov


def test_expose_refuses_unknown_provider():
    with pytest.raises(SystemExit):
        expose_cmd.run_expose(provider="nope", yes=True)


def test_expose_requires_the_binary(monkeypatch):
    _fake_provider(monkeypatch, available=False)
    with pytest.raises(SystemExit):
        expose_cmd.run_expose(provider="ngrok", yes=True)


def test_expose_without_terminal_or_yes_does_not_start(monkeypatch):
    started = []
    _fake_provider(monkeypatch, start=lambda self, port, **k: started.append(port))
    monkeypatch.setattr(expose_cmd, "_is_interactive", lambda: False)
    with pytest.raises(SystemExit):
        expose_cmd.run_expose(provider="ngrok")
    assert started == []


def test_expose_declined_prompt_does_not_start(monkeypatch):
    started = []
    _fake_provider(monkeypatch, start=lambda self, port, **k: started.append(port))
    monkeypatch.setattr(expose_cmd, "_is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    expose_cmd.run_expose(provider="ngrok")
    assert started == []


def test_expose_yes_starts_and_prints_url(monkeypatch, capsys):
    proc = _FakeProc()
    _fake_provider(monkeypatch, start=lambda self, port, **k: Tunnel("ngrok", "https://x.example", port, proc))
    expose_cmd.run_expose(provider="ngrok", port=9000, yes=True, hold=False)
    assert "https://x.example" in capsys.readouterr().out


def test_expose_provider_failure_exits(monkeypatch):
    def boom(self, port, **k):
        raise ExposureError("no url")
    _fake_provider(monkeypatch, start=boom)
    with pytest.raises(SystemExit):
        expose_cmd.run_expose(provider="ngrok", yes=True)


def test_expose_helpers():
    assert any("ngrok" in s for s in expose_cmd.list_available())
    modes = expose_cmd.describe_modes(1234)
    assert modes["local"].endswith(":1234") and "0.0.0.0" in modes["lan"]
    assert {p.name for p in list_providers()} >= {"ngrok", "cloudflared"}


def test_tunnel_stop_terminates_only_its_own_process_and_is_idempotent():
    proc = _FakeProc()
    t = Tunnel("ngrok", "https://x", 1, proc)
    t.stop()
    t.stop()
    assert proc.terminated and t.process is None


def test_lan_ip_is_an_address():
    assert lan_ip().count(".") == 3
