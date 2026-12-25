"""serveasy recommend: where should this model go, and is it ready?"""
from __future__ import annotations

import json
import sys

from rich.console import Console
from rich.table import Table

from serveasy import recommend as rec
from serveasy.cli.core.refs import looks_like_ref, record_of, resolve_ref

console = Console()


def run_recommend(target: str, *, as_json: bool = False) -> None:
    if looks_like_ref(target):
        try:
            name, version = resolve_ref(target)
        except ValueError as e:
            console.print(f"[red]Error:[/red] {e}")
            sys.exit(1)
        record = record_of(name, version)
        label = f"{name}:{version}"
    else:
        from serveasy.cli.core.inspector import inspect_artifact
        meta = inspect_artifact(target, allow_load=False)
        if meta.raw_facts.get("blocked") == "dangerous":
            console.print("[red]Refusing:[/red] this pickle imports system calls.")
            sys.exit(1)
        record = rec.record_from_metadata(meta)
        label = target

    caps = rec.capabilities(record)
    ready = rec.readiness(record)
    ranked = rec.recommend(record)

    if as_json:
        print(json.dumps({"model": label, "capabilities": caps, "readiness": ready, "targets": ranked}))
        return

    console.print(f"[bold]{label}[/bold]  capabilities: {', '.join(caps)}")
    console.print(f"readiness: [bold]{ready['score']}/100[/bold] ({ready['level']})")
    for f in ready["factors"]:
        console.print(f"  -{f['cost']:<3} {f['why']}", markup=False)
    table = Table(title="Targets", box=None, padding=(0, 2))
    for col in ("target", "score", "why"):
        table.add_column(col)
    for r in ranked:
        table.add_row(r["target"], str(r["score"]), "; ".join(r["reasons"][:3]) or "-")
    console.print(table)
    for w in ranked[0]["warnings"]:
        console.print(f"[yellow]Note:[/yellow] {w}")
