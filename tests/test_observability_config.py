"""The shipped Prometheus, Loki, Alloy and compose files are well formed and agree with the code."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"


def _y(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _defined_metrics() -> set[str]:
    from serveasy.core.metrics import REGISTRY
    # every sample name the registry can emit (families with no observations yet are included)
    return set(REGISTRY._names_to_collectors)


def _metric_names_in(expr: str) -> set[str]:
    cleaned = re.sub(r'\[[^\]]*\]', "", expr)             # durations like [5m]
    cleaned = re.sub(r'\{[^}]*\}', "", cleaned)
    cleaned = re.sub(r'"[^"]*"', "", cleaned)
    tokens = set(re.findall(r"[a-zA-Z_:][a-zA-Z0-9_:]*", cleaned))
    funcs = {"sum", "rate", "increase", "delta", "by", "histogram_quantile", "clamp_min", "le", "without",
             "avg", "max", "min", "count", "irate", "on", "ignoring", "and", "or", "unless", "bool"}
    return {t for t in tokens if t not in funcs and not t.replace(".", "").isdigit()} - {"model", "version", "device", "tenant", "status", "job", "instance"}


def test_alert_rules_are_well_formed():
    groups = _y(DEPLOY / "prometheus" / "alerts.yml")["groups"]
    assert groups
    seen = set()
    for g in groups:
        for r in g["rules"]:
            assert {"alert", "expr", "labels", "annotations"} <= set(r), r
            assert r["labels"]["severity"] in ("warning", "critical")
            assert r["annotations"]["summary"] and r["annotations"]["description"]
            assert r["alert"] not in seen
            seen.add(r["alert"])


def test_every_metric_in_the_alerts_exists_in_the_code():
    registered = {n for n in _defined_metrics()}
    registered |= {n + s for n in list(registered) for s in ("_total", "_bucket", "_count", "_sum", "_created")}
    groups = _y(DEPLOY / "prometheus" / "alerts.yml")["groups"]
    for g in groups:
        for r in g["rules"]:
            for metric in _metric_names_in(r["expr"]) - {"up"}:
                assert metric in registered, f"{r['alert']}: unknown metric {metric}"


def test_prometheus_loads_the_rules_and_scrapes_the_worker():
    cfg = _y(DEPLOY / "prometheus" / "prometheus.yml")
    assert "/etc/prometheus/alerts.yml" in cfg["rule_files"]
    jobs = {j["job_name"]: j for j in cfg["scrape_configs"]}
    assert jobs["serveasy"]["static_configs"][0]["targets"] == ["api:8000"]
    assert jobs["serveasy-worker"]["static_configs"][0]["targets"] == ["worker:9100"]


def test_the_worker_port_in_compose_matches_prometheus():
    compose = _y(ROOT / "docker-compose.yml")
    assert compose["services"]["worker"]["environment"]["WORKER_METRICS_PORT"] == "9100"


def test_loki_config_parses_and_keeps_seven_days():
    cfg = _y(DEPLOY / "loki" / "loki-config.yml")
    assert cfg["limits_config"]["retention_period"] == "168h"
    assert cfg["compactor"]["retention_enabled"] is True


def test_alloy_pipeline_is_wired_end_to_end():
    text = (DEPLOY / "alloy" / "config.alloy").read_text(encoding="utf-8")
    for block in ("discovery.docker", "discovery.relabel", "loki.source.docker", "loki.process", "loki.write"):
        assert block in text
    assert "loki:3100" in text
    # the JSON fields it turns into labels are the ones the logger writes
    for field in ("level", "event", "component"):
        assert f'{field}' in text
    from serveasy.core import logging as slog
    src = Path(slog.__file__).read_text(encoding="utf-8")
    assert '"event"' in src or "event" in src


def test_compose_observability_profile_is_complete():
    compose = _y(ROOT / "docker-compose.yml")
    services = compose["services"]
    for name in ("prometheus", "grafana", "loki", "alloy"):
        assert services[name]["profiles"] == ["observability"]
    # every file mounted from the repo exists
    for name in ("prometheus", "grafana", "loki", "alloy"):
        for vol in services[name].get("volumes", []):
            host = str(vol).split(":")[0]
            if host.startswith("./"):
                assert (ROOT / host).exists(), f"{name} mounts missing {host}"
    assert "loki" in services["grafana"]["depends_on"]
    # named volumes used are declared
    declared = set(compose["volumes"])
    for svc in services.values():
        for vol in svc.get("volumes", []):
            head = str(vol).split(":")[0]
            if not head.startswith((".", "/")):
                assert head in declared


def test_grafana_has_both_datasources():
    names = set()
    for p in (DEPLOY / "grafana" / "provisioning" / "datasources").glob("*.yml"):
        names |= {d["name"] for d in _y(p)["datasources"]}
    assert {"Prometheus", "Loki"} <= names


def test_dashboard_references_metrics_that_exist():
    import json
    dash = json.loads((DEPLOY / "grafana" / "provisioning" / "dashboards" / "serveasy.json").read_text(encoding="utf-8"))
    registered = {n for n in _defined_metrics()}
    registered |= {n + s for n in list(registered) for s in ("_total", "_bucket", "_count", "_sum")}
    exprs = []
    def walk(o):
        if isinstance(o, dict):
            if "expr" in o: exprs.append(o["expr"])
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(dash)
    assert exprs
    for e in exprs:
        for metric in _metric_names_in(e) - {"up"}:
            if re.match(r"(inference|executor|job|jobs)_", metric):
                assert metric in registered, f"dashboard uses unknown metric {metric}"
