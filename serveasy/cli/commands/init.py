"""serveasy init: look at an artifact and write a deploy.yaml for it."""
from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console

from serveasy.cli.core.deploy_config import DEFAULT_FILE, render_config
from serveasy.cli.core.inspector import inspect_artifact
from serveasy.cli.core.prompts import _derive_name, _next_version
from serveasy.cli.core.templates import suggest_sample_input
from serveasy import recommend as rec

console = Console()


def run_init(artifact: str, *, out: str = DEFAULT_FILE, name: str | None = None, version: str | None = None,
             device: str | None = None, routing: str | None = None, sample_input: str | None = None,
             framework: str | None = None, force: bool = False) -> None:
    target = Path(out)
    if target.exists() and not force:
        console.print(f"[red]Error:[/red] {target} already exists. Use --force to overwrite it.")
        sys.exit(1)
    if not Path(artifact).exists():
        console.print(f"[red]Error:[/red] Artifact not found: {artifact}")
        sys.exit(1)

    # Static look only: pickles from known libraries are read, anything else is not loaded.
    meta = inspect_artifact(artifact, framework_hint=framework, allow_load=False)
    if meta.raw_facts.get("blocked") == "dangerous":
        console.print("[red]Refusing:[/red] this pickle imports system calls. Inspect it yourself before deploying it.")
        sys.exit(1)

    name = name or _derive_name(artifact)
    version = version or _next_version(name)
    caps = rec.capabilities(rec.record_from_metadata(meta))
    device = device or ("gpu" if "gpu_required" in caps else "cpu")
    sample = sample_input if sample_input is not None else suggest_sample_input(meta)
    fw = framework or (str(meta.framework) if str(meta.framework) not in ("None", "unknown", "generic") else None)

    text = render_config(
        artifact=str(Path(artifact).resolve()), name=name, version=version, device=device,
        routing=routing or "static", sample_input=sample, framework=fw,
    )
    target.write_text(text, encoding="utf-8")
    console.print(f"[green]Wrote[/green] {target}")
    console.print(f"  {meta.framework} / {meta.class_name}; device {device}; capabilities: {', '.join(caps)}")
    if sample is None:
        console.print("  [yellow]No sample input could be inferred.[/yellow] Add `sample_input:` before deploying.")
    console.print(f"  Edit it if you like, then run: [bold]serveasy deploy[/bold]")
