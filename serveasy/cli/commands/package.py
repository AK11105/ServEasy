"""serveasy package / export: portable package of a deployed model, and platform files from it."""
from __future__ import annotations

import sys

from rich.console import Console

from serveasy.cli.core.refs import resolve_ref
from serveasy.targets import build_package, get_adapter, list_adapters
from serveasy.targets.package import verify_package

console = Console()


def run_package(ref: str, *, out: str = "dist", no_zip: bool = False) -> None:
    try:
        name, version = resolve_ref(ref)
        pkg = build_package(name, version, out_dir=out, make_zip=not no_zip)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    problems = verify_package(pkg.root)
    console.print(f"[green]Packaged[/green] {name}:{version}")
    console.print(f"  folder: {pkg.root}")
    if pkg.zip_path:
        console.print(f"  zip:    {pkg.zip_path}")
    console.print(f"  files:  {len(pkg.manifest['files'])}   verified: {'yes' if not problems else 'NO ' + '; '.join(problems)}")
    console.print(f"  run it: [bold]pip install -r requirements.txt && {pkg.manifest['entrypoint']}[/bold]")


def run_export(ref: str | None, *, target: str | None, out: str = "dist", list_targets: bool = False) -> None:
    if list_targets or ref is None:
        console.print("[bold]Targets[/bold]")
        from serveasy.targets.base import LEVEL_NAMES
        for a in list_adapters():
            console.print(f"  {a.name:<10} {LEVEL_NAMES[a.level]:<10} {a.description}")
        if ref is None and not list_targets:
            sys.exit(1)
        return
    if target is None:
        console.print("[red]Error:[/red] --target is required (see --list).")
        sys.exit(1)
    try:
        adapter = get_adapter(target)
        name, version = resolve_ref(ref)
        pkg = build_package(name, version, out_dir=out, make_zip=False)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    files = adapter.prepare(pkg, pkg.root)
    console.print(f"[green]Exported[/green] {name}:{version} for [bold]{adapter.name}[/bold] into {pkg.root}")
    for f in files:
        console.print(f"  {f.relative_to(pkg.root)}")
    steps = adapter.guide(pkg, pkg.root)
    if steps:
        console.print("\n[bold]Next[/bold] (nothing was run):")
        for s in steps:
            console.print(f"  {s}", markup=False)
