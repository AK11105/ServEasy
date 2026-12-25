"""Fix command — Phase 7: Rich output."""
from __future__ import annotations

import difflib
import os
import sys
import tempfile
from pathlib import Path

from rich.console import Console
from rich.syntax import Syntax

from serveasy.cli.core.agent import fix as llm_fix
from serveasy.cli.core import repair
from serveasy.cli.core.prompts import _is_interactive
from serveasy.cli.core.validator import validate_pipeline

console = Console()
_MAX_RETRIES = 3


def _parse_sample_input(raw: str):
    from serveasy.cli.core.sample_input import parse_sample_input
    return parse_sample_input(raw)


def run_fix(model_dir: str, sample_input: str | None = None, yes: bool = False, dry_run: bool = False) -> None:
    definition_path = Path(model_dir) / "definition.py"
    if not definition_path.exists():
        console.print(f"[red]Error:[/red] {definition_path} not found.")
        sys.exit(1)

    original_source = definition_path.read_text(encoding="utf-8")

    if sample_input is None:
        if not yes and _is_interactive():
            try:
                sample_input = input("Sample input for validation: ").strip()
            except EOFError:
                console.print("[red]Error:[/red] --sample-input required in non-interactive mode.")
                sys.exit(1)
        else:
            console.print("[red]Error:[/red] --sample-input required in non-interactive mode.")
            sys.exit(1)

    with console.status("[cyan]Validating existing pipeline...[/cyan]"):
        result = validate_pipeline(original_source, _parse_sample_input(sample_input), Path(tempfile.mkdtemp()))

    if result.success:
        console.print(f"  [green]Pipeline is valid.[/green] Output: {result.output}")
        console.print("Nothing to fix.")
        return

    console.print(f"  [red]Validation failed.[/red]")
    console.print(f"  [dim]{result.error}[/dim]")

    for hint in repair.diagnose(result.error):
        console.print(f"  [yellow]Hint:[/yellow] {hint}")

    current_source = original_source
    fixed_source: str | None = None

    # Stage 1, no LLM: rebuild the code from what the artifact is, and keep the first candidate that passes.
    try:
        candidates, note = repair.candidates_for(model_dir)
    except Exception as e:
        candidates, note = [], f"could not inspect the artifact ({e})"
    console.print(f"  [dim]{note}[/dim]")
    with tempfile.TemporaryDirectory() as tmp_dir:
        for number, cand in enumerate(candidates, 1):
            try:
                trial = _splice_methods(current_source, cand.load_body, cand.predict_body)
            except Exception:
                continue
            sub = Path(tmp_dir) / f"c{number}"
            sub.mkdir()
            with console.status(f"[cyan]Validating candidate {number}/{len(candidates)}...[/cyan]"):
                tried = validate_pipeline(trial, _parse_sample_input(sample_input), sub)
            if tried.success:
                console.print(f"  [green]Candidate {number} validated (no LLM).[/green] Output: {tried.output}")
                fixed_source = trial
                break

    llm_ready = bool(os.environ.get("GROQ_API_KEY"))
    if fixed_source is None and not llm_ready:
        console.print("  [dim]No candidate fits, and no GROQ_API_KEY is set for an LLM to try. Edit definition.py by hand using the hints above.[/dim]")

    with tempfile.TemporaryDirectory() as tmp_dir:
        for attempt in (range(1, _MAX_RETRIES + 1) if fixed_source is None and llm_ready else ()):
            try:
                with console.status(f"[cyan]Fix attempt {attempt}/{_MAX_RETRIES} — calling LLM...[/cyan]"):
                    code = llm_fix(current_source, result.error, sample_input=sample_input)
            except Exception as e:
                console.print(f"  [red]LLM call failed:[/red] {e}")
                break

            new_source = _splice_methods(current_source, code.load_body, code.predict_body)

            with console.status(f"[cyan]Validating fix {attempt}/{_MAX_RETRIES}...[/cyan]"):
                result = validate_pipeline(new_source, _parse_sample_input(sample_input), Path(tmp_dir))

            if result.success:
                console.print(f"  [green]Fix validated.[/green] Output: {result.output}")
                fixed_source = new_source
                break

            console.print(f"  [red]Still failing (attempt {attempt}/{_MAX_RETRIES}).[/red]")
            console.print(f"  [dim]{result.error}[/dim]")
            current_source = new_source

    if fixed_source is None:
        console.print(f"\n[red]Fix failed after {_MAX_RETRIES} attempts. No files written.[/red]")
        sys.exit(1)

    diff = "".join(difflib.unified_diff(
        original_source.splitlines(keepends=True),
        fixed_source.splitlines(keepends=True),
        fromfile=f"{definition_path} (original)",
        tofile=f"{definition_path} (fixed)",
    ))
    console.print("\n[bold]Diff:[/bold]")
    if diff:
        console.print(Syntax(diff, "diff", theme="ansi_dark"))
    else:
        console.print("  (no changes)")

    if dry_run:
        console.print("\n[yellow]Dry run: nothing written.[/yellow]")
        return

    if not yes and _is_interactive():
        try:
            confirm = input("\n? Write fixed file? (Y/n) > ").strip().lower()
        except EOFError:
            confirm = ""
        if confirm not in ("", "y", "yes"):
            console.print("Aborted. No files written.")
            return

    definition_path.write_text(fixed_source, encoding="utf-8")
    console.print(f"\n[green]Done.[/green] Written: {definition_path}")


def _find_model_class(tree):
    """The class that holds load() and predict(): the one extending BaseModel, whatever its name
    (a hand-edited definition may have renamed `_GeneratedModel`)."""
    import ast
    classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]

    def extends_base_model(c) -> bool:
        for b in c.bases:
            if (isinstance(b, ast.Name) and b.id == "BaseModel") or (isinstance(b, ast.Attribute) and b.attr == "BaseModel"):
                return True
        return False

    def has_both(c) -> bool:
        names = {n.name for n in c.body if isinstance(n, ast.FunctionDef)}
        return {"load", "predict"} <= names

    for pick in (lambda c: extends_base_model(c) and has_both(c), has_both, lambda c: c.name == "_GeneratedModel"):
        for c in classes:
            if pick(c):
                return c
    raise ValueError("no class with load() and predict() found in definition.py")


def _splice_methods(source: str, load_body: str, predict_body: str) -> str:
    import ast
    import textwrap

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    cls = _find_model_class(tree)
    replacements: dict[str, tuple[int, int, str]] = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "load":
                replacements["load"] = (node.lineno - 1, node.end_lineno, load_body)
            elif node.name == "predict":
                replacements["predict"] = (node.lineno - 1, node.end_lineno, predict_body)

    # Replace in reverse order so earlier line numbers stay valid
    for _, (start, end, body) in sorted(replacements.items(), key=lambda x: -x[1][0]):
        lines[start:end] = [textwrap.indent(body, "    ") + "\n"]

    result = "".join(lines)
    ast.parse(result)  # verify before returning
    return result
