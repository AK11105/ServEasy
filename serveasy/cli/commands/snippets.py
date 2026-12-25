"""serveasy snippets: ready-to-paste code for calling a deployed model."""
from __future__ import annotations

import json
import sys

from rich.console import Console

from serveasy.cli.core.refs import record_of, resolve_ref

console = Console()


def _sample(record: dict):
    raw = record.get("sample_input")
    if raw is None:
        return "REPLACE_WITH_YOUR_INPUT"
    try:
        from serveasy.cli.core.sample_input import parse_sample_input
        return parse_sample_input(raw)
    except Exception:
        return raw


def render(name: str, version: str, record: dict, *, host: str, api_key: str) -> dict[str, str]:
    body = {"model": name, "version": version, "data": _sample(record)}
    js = json.dumps(body)
    return {
        "curl": (
            f"curl -X POST {host}/predict \\\n"
            f"  -H 'X-API-Key: {api_key}' -H 'Content-Type: application/json' \\\n"
            f"  -d '{js}'"
        ),
        "python": (
            "import requests\n\n"
            f"r = requests.post(\n    \"{host}/predict\",\n"
            f"    headers={{\"X-API-Key\": \"{api_key}\"}},\n"
            f"    json={body!r},\n)\nr.raise_for_status()\nprint(r.json()[\"result\"])"
        ),
        "javascript": (
            f"const r = await fetch(\"{host}/predict\", {{\n  method: \"POST\",\n"
            f"  headers: {{ \"X-API-Key\": \"{api_key}\", \"Content-Type\": \"application/json\" }},\n"
            f"  body: JSON.stringify({js}),\n}});\nconsole.log((await r.json()).result);"
        ),
        "embed": (
            "from fastapi import FastAPI\nfrom serveasy.embed import mount_models\n\n"
            f"app = FastAPI()\nmount_models(app, models_dir=\"models\", prefix=\"/ml\")\n"
            f"# POST /ml/{name}/predict   {json.dumps({'data': body['data']})}"
        ),
    }


def run_snippets(ref: str, *, lang: str = "all", host: str = "http://localhost:8000", api_key: str = "dev-key") -> None:
    try:
        name, version = resolve_ref(ref)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    snippets = render(name, version, record_of(name, version), host=host.rstrip("/"), api_key=api_key)
    wanted = snippets if lang == "all" else {lang: snippets[lang]}
    for key, code in wanted.items():
        console.print(f"[bold]{key}[/bold]")
        console.print(code, markup=False, highlight=False)
        console.print()
