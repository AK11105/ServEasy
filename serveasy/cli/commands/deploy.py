"""serveasy deploy command — Phase 7: Rich output + --dry-run."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

from rich.console import Console
from rich.table import Table

from serveasy.cli.core import repair
from serveasy.cli.core.agent import GeneratedCode, fix, generate
from serveasy.cli.core.inspector import ArtifactMetadata, inspect_artifact
from serveasy.cli.core.interpreter import _DEFAULT_MODEL as _INTERPRETER_DEFAULT_MODEL
from serveasy.cli.core.interpreter import apply_interpretation, interpret
from serveasy.cli.core.prompts import DeployAnswers, _is_interactive, collect_answers
from serveasy.cli.core.spec_builder import build_deployment_spec
from serveasy.cli.core.templates import deterministic_code, ladder as _ladder, suggest_sample_input
from serveasy.cli.core.validator import ValidationResult, build_definition_source, validate_pipeline
from serveasy.config.paths import models_dir
from serveasy.core import context
from serveasy.core.logging import get_logger

console = Console()
logger = get_logger(__name__)
_COMPONENT = "DeploymentCLI"

_PICKLE_WARNING = (
    "[yellow]Warning:[/yellow] loading a pickle file executes arbitrary Python code.\n"
    "  Only load artifacts from sources you trust."
)
_KNOWN_NOTE = (
    "  [dim]The file imports only known ML libraries ({libs}); loading it.[/dim]"
)

_MAX_RETRIES = 3


def _parse_sample_input(raw: str):
    from serveasy.cli.core.sample_input import parse_sample_input
    return parse_sample_input(raw)


def _print_metadata(meta: ArtifactMetadata) -> None:
    table = Table(title="[bold]Inspector[/bold]", show_header=False, box=None, padding=(0, 2))
    table.add_column(style="dim")
    table.add_column()
    table.add_row("Framework", f"{meta.framework} / {meta.class_name}")
    if meta.class_hierarchy:
        table.add_row("Pipeline", " -> ".join(meta.class_hierarchy))
    table.add_row("Input", str(meta.input_hint))
    table.add_row("Output", str(meta.output_hint))
    if meta.feature_count is not None:
        table.add_row("Features", str(meta.feature_count))
    if meta.class_labels is not None:
        table.add_row("Classes", str(meta.class_labels))
    table.add_row("Size", f"{meta.artifact_size_mb} MB")
    comp = meta.raw_facts.get("components") or {}
    if comp.get("level") and comp["level"] != "unknown":
        names = ", ".join(c["class"] for c in comp.get("components", [])) or "none"
        table.add_row("Preprocessing", f"{comp['level']} ({names})")
    scan = meta.raw_facts.get("scan")
    if scan and scan.get("verdict") not in (None, "unreadable"):
        table.add_row("Imports", scan["verdict"])
    console.print(table)
    for w in comp.get("warnings", []):
        console.print(f"  [yellow]Note:[/yellow] {w}")


def print_preview(answers: DeployAnswers, artifact_path: str, dry_run: bool = False) -> None:
    artifact_filename = Path(artifact_path).name
    dest_dir = f"{models_dir().as_posix()}/{answers.name}/{answers.version}"
    tag = "[dim](dry run — not written)[/dim]" if dry_run else "[green][new][/green]"

    table = Table(title="[bold]Preview[/bold]", show_header=False, box=None, padding=(0, 2))
    table.add_column()
    table.add_column()
    table.add_row(f"{dest_dir}/definition.py", tag)
    table.add_row(f"{dest_dir}/{artifact_filename}", tag)
    table.add_row("routing rule", "[dim](dry run — not written)[/dim]" if dry_run else "[green][updated][/green]")
    table.add_row("Model", f"{answers.name}:{answers.version}")
    table.add_row("Device", answers.device)
    table.add_row("Routing", answers.routing)
    console.print(table)


def _print_endpoints(mode: str) -> None:
    from serveasy.cli.commands.expose import describe_modes
    where = describe_modes()
    if mode in (None, "local"):
        console.print(f"[green]✓ Endpoint:[/green]    http://localhost:8000/predict")
        console.print(f"[green]✓ Playground:[/green]  http://localhost:8000/playground")
        console.print(f"[green]✓ OpenAPI:[/green]     http://localhost:8000/docs")
        return
    console.print(f"[green]✓ Mode {mode}:[/green]    {where[mode]}")
    if mode == "lan":
        console.print("  Anyone on your network can reach it. Set real API keys first (the defaults are public).")
    else:
        console.print("  [yellow]Nothing was exposed.[/yellow] The command above opens a tunnel after you confirm it.")


def _handle_target(target: str, answers, *, yes: bool, is_tty: bool) -> None:
    """Prepare the deployed model for another platform. Automated targets only run after a confirmation."""
    from serveasy.targets import build_package, get_adapter
    from serveasy.targets.base import AUTOMATED
    try:
        adapter = get_adapter(target)
        pkg = build_package(answers.name, answers.version, out_dir="dist", make_zip=False)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]Target error:[/red] {e}")
        sys.exit(1)

    run_it = False
    if adapter.level == AUTOMATED:
        preview = adapter.deploy(pkg, pkg.root, dry_run=True)
        console.print(f"\n[bold]{adapter.name}[/bold] would run:")
        for s in preview.steps:
            console.print(f"  {s}", markup=False)
        if yes:
            run_it = True
        elif is_tty:
            run_it = input(f"? Run these now? (y/N) > ").strip().lower() in ("y", "yes")
        else:
            console.print("  (Not run: pass --yes to run it non-interactively.)")
    result = adapter.deploy(pkg, pkg.root, dry_run=not run_it)
    console.print(f"\n{result.message}")
    for f in result.files:
        console.print(f"  wrote {f}", markup=False)
    if not (adapter.level == AUTOMATED and run_it):
        for s in result.steps:
            console.print(f"  {s}", markup=False)
    if result.url:
        console.print(f"  url: {result.url}")
    if not result.ok:
        sys.exit(1)


def _explain(meta, answers, *, ai: bool, artifact_abs: str) -> None:
    """Say what was found and what is about to happen, and why. Prints only; changes nothing."""
    from serveasy import recommend as rec
    from serveasy.cli.core import routing_note
    raw = meta.raw_facts
    lines: list[str] = []
    lines.append(f"What it is: a {meta.framework} artifact ({meta.class_name}), {meta.artifact_size_mb} MB.")
    scan = raw.get("scan")
    if scan:
        lines.append(f"What it imports: {scan.get('verdict')} ({len(scan.get('globals', []))} names read without running anything).")
    if raw.get("auto_allowed"):
        lines.append("Loading: allowed without asking, because it imports only known ML libraries.")
    elif raw.get("deserialization_skipped"):
        lines.append("Loading: skipped. Facts come from the static scan, so the result will not be validated.")
    else:
        lines.append("Loading: you allowed it (--allow-load or --yes).")
    comp = raw.get("components") or {}
    if comp.get("level"):
        lines.append(f"Preprocessing: {comp['level']}" + (f" ({', '.join(c['class'] for c in comp['components'])})" if comp.get("components") else "") + ".")
    for w in comp.get("warnings", []):
        lines.append(f"  note: {w}")

    from serveasy.cli.core.templates import deterministic_code
    if ai:
        how = "an LLM writes load() and predict() (--ai), then the result is validated"
    elif deterministic_code(meta, artifact_abs) is not None:
        how = f"the built-in {meta.framework} template writes load() and predict(); no LLM, no network"
    else:
        how = f"there is no template for {meta.framework}, so a scaffold is written for you to finish (or re-run with --ai)"
    lines.append(f"Code: {how}.")
    lines.append(f"Device: {answers.device}.  Routing: {routing_note.describe(answers.name, answers.version, answers.routing)}")
    record = rec.record_from_metadata(meta)
    ready = rec.readiness(record)
    lines.append(f"Readiness before validation: {ready['score']}/100 ({ready['level']}).")
    console.print("\n[bold]Explain[/bold]")
    for l in lines:
        console.print(f"  {l}", markup=False)
    console.print()


def _run_validation_loop(
    meta: ArtifactMetadata,
    answers: DeployAnswers,
    artifact_dest: str,
    code: GeneratedCode,
    deployment_id: str | None = None,
    allow_llm_fix: bool = True,
    alternates: list[GeneratedCode] | None = None,
) -> GeneratedCode | None:
    logger.info(event="ValidationStarted", component=_COMPONENT, deployment_id=deployment_id)
    alternates = list(alternates or [])
    attempts = _MAX_RETRIES + len(alternates)
    with tempfile.TemporaryDirectory() as tmp_root:
        for attempt in range(1, attempts + 1):
            tmp_dir = Path(tmp_root) / str(attempt)
            tmp_dir.mkdir()

            source = build_definition_source(
                meta,
                name=answers.name,
                version=answers.version,
                load_body=code.load_body,
                predict_body=code.predict_body,
            )

            with console.status(f"[cyan]Validating (attempt {attempt}/{_MAX_RETRIES})...[/cyan]"):
                result: ValidationResult = validate_pipeline(
                    source, _parse_sample_input(answers.sample_input), tmp_dir
                )

            if result.success:
                console.print(f"  [green]Validation passed.[/green] Output: {result.output}")
                logger.info(
                    event="ValidationPassed", component=_COMPONENT, deployment_id=deployment_id,
                    sample_output_preview=str(result.output)[:200],
                )
                return code

            console.print(f"  [red]Candidate {attempt}/{attempts} failed:[/red] {repair.brief(result.error)}")
            if os.environ.get("SERVEASY_DEBUG"):
                console.print(f"  [dim]{result.error}[/dim]")
            logger.warning(
                event="ValidationFailed", component=_COMPONENT, deployment_id=deployment_id,
                error=result.error, error_type=result.error_type,
            )

            if alternates and repair.failed_in_load(result.error):
                # Every candidate shares this load(): another predict() body cannot help.
                console.print("  [dim]The artifact itself did not load, so the other candidates are skipped.[/dim]")
                alternates = []
            if alternates:
                code = alternates.pop(0)
                continue
            for hint in repair.diagnose(result.error):
                console.print(f"  [yellow]Hint:[/yellow] {hint}")
            if not allow_llm_fix:
                return None                     # the same code would fail the same way

            if allow_llm_fix and attempt < _MAX_RETRIES:
                try:
                    with console.status("[cyan]Sending error to LLM for fix...[/cyan]"):
                        code = fix(code.raw, result.error, sample_input=answers.sample_input, meta=meta)
                except Exception as e:
                    console.print(f"  [red]LLM fix failed:[/red] {e}")
                    return None

    return None


def run_deploy(
    artifact_path: str,
    *,
    name: str | None = None,
    version: str | None = None,
    device: str | None = None,
    routing: str | None = None,
    sample_input: str | None = None,
    dry_run: bool = False,
    framework: str | None = None,
    allow_load: bool = False,
    yes: bool = False,
    ai: bool = False,
    allow_dangerous: bool = False,
    explain: bool = False,
    target: str | None = None,
    mode: str = "local",
) -> None:
    # Single one-shot CLI invocation per process — no reset needed.
    deployment_id = str(uuid.uuid4())
    context.set_correlation_context(deployment_id=deployment_id)
    deploy_start = time.time()
    logger.info(
        event="DeploymentStarted", component=_COMPONENT, deployment_id=deployment_id,
        artifact_path=artifact_path, device=device, routing=routing,
    )

    is_tty = _is_interactive()
    if yes:
        # --yes implies allow_load. A pickle that imports system calls is still refused.
        allow_load = True

    def _inspect(load: bool) -> ArtifactMetadata:
        with console.status("[cyan]Inspecting artifact...[/cyan]"):
            try:
                return inspect_artifact(
                    artifact_path, framework_hint=framework, allow_load=load, allow_dangerous=allow_dangerous,
                )
            except FileNotFoundError as e:
                console.print(f"[red]Error:[/red] Artifact not found: {artifact_path}")
                logger.error(
                    event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
                    stage="inspection", error=str(e), error_type=type(e).__name__,
                )
                sys.exit(1)
            except ValueError as e:
                console.print(f"[red]Error:[/red] Inspection failed: {e}")
                logger.error(
                    event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
                    stage="inspection", error=str(e), error_type=type(e).__name__,
                )
                sys.exit(1)

    meta = _inspect(allow_load)
    scan = meta.raw_facts.get("scan") or {}

    if meta.raw_facts.get("blocked") == "dangerous":
        console.print(
            "[red]Refusing to load this file.[/red] It imports calls that act on the machine, "
            "which a model file never needs:"
        )
        for g in scan.get("dangerous", [])[:8]:
            console.print(f"    {g}")
        console.print("  If you wrote this file and know why, re-run with [bold]--allow-dangerous[/bold].")
        logger.error(
            event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
            stage="inspection", error="dangerous imports", error_type="DangerousPickle",
        )
        sys.exit(1)

    if meta.raw_facts.get("auto_allowed"):
        libs = sorted({g.split(".")[0] for g in scan.get("globals", []) if not g.startswith(("builtins", "copyreg", "collections", "_codecs"))})
        console.print(_KNOWN_NOTE.format(libs=", ".join(libs[:6]) or "known libraries"))
    elif scan.get("verdict") == "unknown" or (scan.get("verdict") == "unreadable" and meta.raw_facts.get("format") in ("pickle", "joblib", "unknown")):
        console.print(_PICKLE_WARNING)
        if scan.get("unknown"):
            console.print("  It imports, besides the known libraries:")
            for g in scan["unknown"][:6]:
                console.print(f"    {g}")

    if meta.raw_facts.get("deserialization_skipped") and not allow_load:
        if is_tty:
            try:
                answer = input("   Load it to inspect and validate? (y/N) > ").strip().lower()
            except EOFError:
                answer = ""
            if answer in ("y", "yes"):
                allow_load = True
                meta = _inspect(True)
            else:
                console.print("  [dim](Not loading it. Using what the static scan could read.)[/dim]")
        else:
            console.print("  (Non-interactive mode without --allow-load: not loading it. Using what the static scan could read.)")

    logger.info(
        event="ArtifactInspectionCompleted", component=_COMPONENT, deployment_id=deployment_id,
        artifact_type=meta.raw_facts.get("format"), file_size_bytes=os.path.getsize(artifact_path),
    )

    if not framework:
        broken = repair.why_unreadable(meta, artifact_path)
        if broken:
            console.print(f"\n[red]Cannot deploy this:[/red] {broken}.")
            for hint in repair.diagnose(broken):
                console.print(f"  [yellow]Hint:[/yellow] {hint}")
            console.print("  [dim]Nothing was written. Pass --framework to write a scaffold for it anyway.[/dim]")
            logger.error(
                event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
                stage="inspection", error=broken, error_type="UnreadableArtifact",
            )
            sys.exit(1)

    _print_metadata(meta)

    try:
        answers: DeployAnswers = collect_answers(
            artifact_path,
            name=name,
            version=version,
            device=device,
            routing=routing,
            sample_input=sample_input,
            allow_load=allow_load,
            yes=yes,
        )
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        logger.error(
            event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
            stage="answers", error=str(e), error_type=type(e).__name__,
        )
        sys.exit(1)
    logger.info(
        event="DeploymentConfigurationLoaded", component=_COMPONENT, deployment_id=deployment_id,
        model_name=answers.name, version=answers.version,
    )

    if explain:
        _explain(meta, answers, ai=ai, artifact_abs=str(Path(artifact_path).resolve()))

    print_preview(answers, artifact_path, dry_run=dry_run)

    if dry_run:
        console.print("\n[yellow]Dry run — no files written.[/yellow]")
        return

    artifact_abs = str(Path(artifact_path).resolve())

    from serveasy.cli.core.writer import write_scaffold

    # Without deserialization the artifact is never loaded, so nothing can be generated
    # from facts or validated. Write the scaffold instead of loading it behind the user's back.
    if meta.raw_facts.get("deserialization_skipped"):
        static_code = None if ai else deterministic_code(meta, artifact_abs)
        if static_code is None:
            console.print(
                "\n[yellow]The artifact was not loaded, and the static scan could not tell enough to write "
                "its code.[/yellow]\n  Re-run with [bold]--allow-load[/bold] to deploy it. Writing a scaffold instead."
            )
            write_scaffold(meta, answers, artifact_path)
            return
        console.print(
            f"\n[yellow]Not loaded, so not validated.[/yellow] The code comes from the {meta.framework} template "
            "and what the static scan read; the server loads the file on its first request."
        )
        console.print("\n[bold]Generated code:[/bold]")
        console.print(static_code.raw, markup=False, highlight=False)
        from serveasy.cli.core.writer import write_deployment as _write_unvalidated
        _write_unvalidated(
            meta, answers, artifact_path,
            load_body=static_code.load_body, predict_body=static_code.predict_body,
            generated_by="template", validated=False,
        )
        return

    # --- Stage 2: code generation ---
    # Default: deterministic templates built from what the inspector found (no LLM, no network).
    # --ai asks the LLM instead (it is also the way to handle frameworks without a template).
    codegen_start = time.time()
    code: GeneratedCode | None = None if ai else deterministic_code(meta, artifact_abs)
    used_llm = False
    # Candidates tried, in order, if the first one fails validation. Still no LLM.
    alternates: list[GeneratedCode] = [] if ai else _ladder(meta, artifact_abs, exclude=code)
    searched = False
    if code is None and alternates:
        code, alternates, searched = alternates[0], alternates[1:], True

    if answers.sample_input is None:
        suggestion = suggest_sample_input(meta)
        if suggestion is not None:
            answers = DeployAnswers(
                name=answers.name, version=answers.version, device=answers.device,
                routing=answers.routing, sample_input=suggestion, allow_load=answers.allow_load,
            )
            console.print(f"  [dim]No --sample-input given; validating with {suggestion[:80]}[/dim]")

    if code is None and not ai:
        console.print(
            f"\n[yellow]No built-in template for {meta.framework}.[/yellow] "
            "Writing a scaffold. Complete it by hand, or re-run with [bold]--ai[/bold] "
            "to have an LLM write the code (needs GROQ_API_KEY)."
        )
        write_scaffold(meta, answers, artifact_path)
        return

    if code is None:
        used_llm = True
        spec = build_deployment_spec(meta.raw_facts)
        if spec.deployment_readiness != "ready":
            interp_start = time.time()
            with console.status("[cyan]Interpreting artifact metadata via LLM...[/cyan]"):
                interp_result = interpret(
                    meta, spec,
                    sample_input=answers.sample_input,
                    interactive=is_tty and not yes,
                )
            if interp_result is not None:
                logger.info(
                    event="LLMInterpretationCompleted", component=_COMPONENT, deployment_id=deployment_id,
                    llm_model=os.environ.get("SERVEASY_LLM_MODEL", _INTERPRETER_DEFAULT_MODEL),
                    latency_ms=(time.time() - interp_start) * 1000,
                )
                if answers.sample_input is None and interp_result.suggested_sample_input:
                    answers = DeployAnswers(
                        name=answers.name,
                        version=answers.version,
                        device=answers.device,
                        routing=answers.routing,
                        sample_input=interp_result.suggested_sample_input,
                        allow_load=answers.allow_load,
                    )
                meta = apply_interpretation(meta, interp_result)
                console.print(
                    f"  [green]Interpretation complete[/green] "
                    f"(confidence: {interp_result.confidence})"
                )
        else:
            console.print("  [dim]Metadata complete — skipping interpretation.[/dim]")

    if answers.sample_input is None:
        console.print(
            "[red]Error:[/red] no sample input to validate with, and none could be inferred for this model.\n"
            "  Pass --sample-input (inline JSON/text, @file, or - for stdin)."
        )
        logger.error(
            event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
            stage="answers", error="no sample input", error_type="MissingSampleInput",
        )
        sys.exit(1)

    if used_llm:
        try:
            with console.status(f"[cyan]Generating load() and predict() via LLM...[/cyan]"):
                code = generate(meta, artifact_abs, sample_input=answers.sample_input)
        except SystemExit:
            raise
        except Exception as e:
            console.print(f"[red]Error during code generation:[/red] {e}")
            logger.error(
                event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
                stage="codegen", error=str(e), error_type=type(e).__name__,
            )
            sys.exit(1)
    elif searched:
        console.print(
            f"  [green]No built-in template for {meta.class_name}.[/green] Trying a short list of candidate "
            "predict() bodies against your sample input (no LLM); the first that passes is kept."
        )
    else:
        console.print(f"  [green]Generated from a built-in {meta.framework} template (no LLM).[/green]")
    logger.info(
        event="CodeGenerationCompleted", component=_COMPONENT, deployment_id=deployment_id,
        latency_ms=(time.time() - codegen_start) * 1000, llm=used_llm,
    )

    console.print("\n[bold]Generated code:[/bold]")
    console.print(code.raw, markup=False, highlight=False)

    passing_code = _run_validation_loop(
        meta, answers, artifact_abs, code, deployment_id, allow_llm_fix=used_llm, alternates=alternates,
    )

    if passing_code is None:
        console.print(
            f"\n[yellow]Validation failed after {_MAX_RETRIES} attempts.[/yellow] "
            "Writing scaffold instead."
        )
        logger.warning(
            event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
            stage="validation", error="validation failed after max retries", error_type="ValidationExhausted",
        )
        write_scaffold(meta, answers, artifact_path)
        return

    if not yes and is_tty:
        try:
            confirm = input("\n? Write these files? (Y/n) > ").strip().lower()
        except EOFError:
            confirm = ""
        if confirm not in ("", "y", "yes"):
            console.print("Aborted. No files written.")
            sys.exit(0)

    from serveasy.cli.core.writer import write_deployment
    try:
        write_deployment(
            meta,
            answers,
            artifact_path,
            load_body=passing_code.load_body,
            predict_body=passing_code.predict_body,
            generated_by="llm" if used_llm else "template",
            validated=True,
        )
    except Exception as e:
        console.print(f"[red]Error writing files:[/red] {e}")
        logger.error(
            event="DeploymentFailed", component=_COMPONENT, deployment_id=deployment_id,
            stage="write", error=str(e), error_type=type(e).__name__,
        )
        sys.exit(1)

    definition_path = f"{models_dir().as_posix()}/{answers.name}/{answers.version}/definition.py"
    logger.info(
        event="DeploymentCompleted", component=_COMPONENT, deployment_id=deployment_id,
        model=answers.name, version=answers.version, definition_path=definition_path,
        total_latency_ms=(time.time() - deploy_start) * 1000,
    )

    console.print()
    console.print(f"[green]✓ Model deployed:[/green] {answers.name} {answers.version}")
    _print_endpoints(mode)
    if target:
        _handle_target(target, answers, yes=yes, is_tty=is_tty)
