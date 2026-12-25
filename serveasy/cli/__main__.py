"""CLI entry point for serveasy."""
from __future__ import annotations

import argparse
import atexit
import sys

from dotenv import load_dotenv
load_dotenv()


def _use_utf8_output() -> None:
    """Windows consoles default to a legacy code page that cannot print the check marks
    and dashes in our output. Switch the standard streams to UTF-8 before anything prints."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main() -> None:
    _use_utf8_output()
    from serveasy.core.logging import setup_logging
    listener = setup_logging()
    if listener is not None:
        atexit.register(listener.stop)

    parser = argparse.ArgumentParser(
        prog="serveasy",
        description="ServEasy CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # deploy subcommand
    deploy_parser = subparsers.add_parser(
        "deploy",
        help="Deploy a trained model artifact to ServEasy.",
    )
    deploy_parser.add_argument("artifact", nargs="?", default=None,
                               help="Path to the model artifact (.pkl, .joblib, a model folder, ...). "
                                    "Omit it to read it from deploy.yaml")
    deploy_parser.add_argument("--config", "-c", dest="config", default=None,
                               help="Read answers from this YAML file (default: ./deploy.yaml when no artifact is given). "
                                    "Command-line flags win.")
    deploy_parser.add_argument("--explain", dest="explain", action="store_true",
                               help="Say what was found, how the code will be written and why, before doing it")
    deploy_parser.add_argument("--target", dest="target", default=None,
                               help="After deploying, prepare it for another platform "
                                    "(docker, modal, replicate, bentoml, ray, sagemaker, local). Run `serveasy export` with no arguments to list them.")
    deploy_parser.add_argument("--mode", dest="mode", choices=["local", "lan", "public"], default=None,
                               help="Where the endpoint should be reachable (default: local). "
                                    "lan and public print the exact commands; nothing is exposed automatically.")
    deploy_parser.add_argument("--name", help="Model name (default: derived from filename)")
    deploy_parser.add_argument("--version", help="Version string (default: auto-incremented)")
    deploy_parser.add_argument("--device", choices=["cpu", "gpu"], help="Execution target")
    deploy_parser.add_argument(
        "--framework",
        choices=["sklearn", "pytorch", "transformers", "xgboost", "lightgbm",
                 "catboost", "onnx", "sentence_transformers"],
        help="Override/assert the model framework when auto-detection is unreliable "
             "(e.g. the framework's package isn't installed in this environment)",
    )
    deploy_parser.add_argument("--routing", choices=["static", "canary", "ab"], help="Routing strategy")
    deploy_parser.add_argument("--sample-input", dest="sample_input", help="Sample input for validation (@file for file, - for stdin)")
    deploy_parser.add_argument("--dry-run", dest="dry_run", action="store_true",
                               help="Run full flow including validation but write nothing")
    deploy_parser.add_argument("--allow-load", dest="allow_load", action="store_true",
                               help="Permit pickle/joblib deserialization during inspection "
                                    "(required for full metadata extraction from pickle artifacts)")
    deploy_parser.add_argument("--yes", "-y", dest="yes", action="store_true",
                               help="Skip all confirmation prompts (CI mode). "
                                    "Implies --allow-load.")

    deploy_parser.add_argument("--allow-dangerous", dest="allow_dangerous", action="store_true",
                               help="Load a pickle even though it imports system or process calls "
                                    "(os, subprocess, eval...). --allow-load/--yes do not imply this.")
    deploy_parser.add_argument("--ai", dest="ai", action="store_true",
                               help="Have an LLM write load()/predict() instead of the built-in templates "
                                    "(needs GROQ_API_KEY). Use it for frameworks without a template.")

    # serve subcommand
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the API server (models are read from ./models or --models-dir).",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: 127.0.0.1; use 0.0.0.0 to expose it)")
    serve_parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    serve_parser.add_argument("--models-dir", dest="models_dir", default=None,
                              help="Folder holding models/<name>/<version>/definition.py (default: MODELS_DIR or ./models)")
    serve_parser.add_argument("--reload", dest="reload", action="store_true",
                              help="Restart the server when source files change (development)")


    # init
    init_parser = subparsers.add_parser("init", help="Inspect an artifact and write a deploy.yaml for it.")
    init_parser.add_argument("artifact", help="Path to the model artifact")
    init_parser.add_argument("--out", default="deploy.yaml", help="File to write (default: deploy.yaml)")
    init_parser.add_argument("--name"); init_parser.add_argument("--version")
    init_parser.add_argument("--device", choices=["cpu", "gpu"]); init_parser.add_argument("--routing", choices=["static", "canary", "ab"])
    init_parser.add_argument("--sample-input", dest="sample_input"); init_parser.add_argument("--framework")
    init_parser.add_argument("--force", action="store_true", help="Overwrite an existing file")

    # package / export
    package_parser = subparsers.add_parser("package", help="Build a portable package (folder + zip) from a deployed model.")
    package_parser.add_argument("model", help="name or name:version")
    package_parser.add_argument("--out", default="dist", help="Output folder (default: dist)")
    package_parser.add_argument("--no-zip", dest="no_zip", action="store_true")

    export_parser = subparsers.add_parser("export", help="Write the files another platform needs (docker, modal, bentoml, ...).")
    export_parser.add_argument("model", nargs="?", help="name or name:version")
    export_parser.add_argument("--target", help="docker | modal | replicate | bentoml | ray | sagemaker | local")
    export_parser.add_argument("--out", default="dist", help="Output folder (default: dist)")
    export_parser.add_argument("--list", dest="list_targets", action="store_true", help="List the targets")

    # snippets / benchmark / recommend / expose
    snippets_parser = subparsers.add_parser("snippets", help="Print curl, Python, JavaScript and embed code for a deployed model.")
    snippets_parser.add_argument("model", help="name or name:version")
    snippets_parser.add_argument("--lang", choices=["all", "curl", "python", "javascript", "embed"], default="all")
    snippets_parser.add_argument("--host", default="http://localhost:8000")
    snippets_parser.add_argument("--api-key", dest="api_key", default="dev-key")

    bench_parser = subparsers.add_parser("benchmark", help="Measure latency and throughput of a deployed model.")
    bench_parser.add_argument("model", help="name or name:version")
    bench_parser.add_argument("-n", type=int, default=100, help="Requests (default: 100)")
    bench_parser.add_argument("--warmup", type=int, default=5)
    bench_parser.add_argument("--input", dest="input_json", help="Input as JSON (default: the recorded sample input)")
    bench_parser.add_argument("--url", help="Benchmark a running server instead of the model in-process")
    bench_parser.add_argument("--api-key", dest="api_key", default="dev-key")
    bench_parser.add_argument("--concurrency", type=int, default=1)
    bench_parser.add_argument("--json", dest="as_json", action="store_true")

    rec_parser = subparsers.add_parser("recommend", help="Rank deployment targets for a model and score its readiness.")
    rec_parser.add_argument("target", help="A deployed model (name or name:version) or an artifact path")
    rec_parser.add_argument("--json", dest="as_json", action="store_true")

    expose_parser = subparsers.add_parser("expose", help="Open a public tunnel to the local server (asks first).")
    expose_parser.add_argument("--provider", choices=["cloudflared", "ngrok"], default="cloudflared")
    expose_parser.add_argument("--port", type=int, default=8000)
    expose_parser.add_argument("--yes", "-y", action="store_true", help="Do not ask for confirmation")

    # fix subcommand
    fix_parser = subparsers.add_parser(
        "fix",
        help="Fix a broken existing pipeline definition.",
    )
    fix_parser.add_argument("model_dir", help="Path to the model version directory (e.g. models/sentiment/v1/)")
    fix_parser.add_argument("--sample-input", dest="sample_input", default=None, help="Sample input for validation (@file for file, - for stdin)")
    fix_parser.add_argument("--yes", "-y", dest="yes", action="store_true",
                            help="Skip all confirmation prompts (CI mode).")
    fix_parser.add_argument("--dry-run", dest="dry_run", action="store_true",
                            help="Show the diff of the fix but write nothing")

    # logs subcommand
    logs_parser = subparsers.add_parser(
        "logs",
        help="Query the persistent structured event log.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  serveasy logs --deployment-id abc123
  serveasy logs --event PredictionFailed --since 1h
  serveasy logs --request-id xyz-456
  serveasy logs --level ERROR --since 24h
  serveasy logs --component PredictionService --since 30m
  serveasy logs --follow
  serveasy logs --deployment-id abc123 --format json
  serveasy logs --event DeploymentFailed --limit 10
  serveasy logs --stats
  serveasy logs --purge --older-than 7d""",
    )
    logs_parser.add_argument("--event", dest="event", help="Filter by event name, prefix match (e.g. PredictionCompleted)")
    logs_parser.add_argument("--component", dest="component", help="Filter by component (e.g. PredictionService)")
    logs_parser.add_argument("--model", dest="model_id", help="Filter by model name")
    logs_parser.add_argument("--request-id", dest="request_id", help="Filter by request ID")
    logs_parser.add_argument("--job-id", dest="job_id", help="Filter by job ID")
    logs_parser.add_argument("--deployment-id", dest="deployment_id", help="Filter by deployment ID")
    logs_parser.add_argument("--level", dest="level", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                             help="Minimum level")
    logs_parser.add_argument("--since", dest="since", help="Time window, e.g. 5m, 1h, 24h, 7d")
    logs_parser.add_argument("--limit", dest="limit", type=int, default=50, help="Max rows (default: 50)")
    logs_parser.add_argument("--format", dest="format", choices=["table", "json"], default="table",
                             help="Output format (default: table)")
    logs_parser.add_argument("--follow", dest="follow", action="store_true", help="Live tail (poll every 1s)")
    logs_parser.add_argument("--stats", dest="stats", action="store_true", help="Show log store stats")
    logs_parser.add_argument("--purge", dest="purge", action="store_true", help="Purge old events")
    logs_parser.add_argument("--older-than", dest="older_than", help="Age threshold for --purge (default: 7d)")
    logs_parser.add_argument("--yes", "-y", dest="yes", action="store_true",
                             help="Skip confirmation prompt for --purge")

    args = parser.parse_args()

    if args.command == "deploy":
        from serveasy.cli.commands.deploy import run_deploy
        from serveasy.cli.core.deploy_config import DEFAULT_FILE, load_config
        cfg: dict = {}
        cfg_path = args.config or (DEFAULT_FILE if args.artifact is None else None)
        if cfg_path:
            try:
                cfg = load_config(cfg_path)
            except ValueError as e:
                print(f"Error: {e}")
                sys.exit(1)

        def pick(flag, key, default=None):
            return flag if flag not in (None, False) else cfg.get(key, default)

        artifact = args.artifact or cfg.get("artifact")
        if not artifact:
            print("Error: give an artifact path, or put `artifact:` in deploy.yaml (see `serveasy init`).")
            sys.exit(1)
        run_deploy(
            artifact_path=artifact,
            name=pick(args.name, "name"),
            version=pick(args.version, "version"),
            device=pick(args.device, "device"),
            routing=pick(args.routing, "routing"),
            sample_input=pick(args.sample_input, "sample_input"),
            dry_run=args.dry_run,
            framework=pick(args.framework, "framework"),
            allow_load=bool(pick(args.allow_load, "allow_load", False)),
            yes=args.yes,
            ai=bool(pick(args.ai, "ai", False)),
            allow_dangerous=bool(pick(args.allow_dangerous, "allow_dangerous", False)),
            explain=args.explain,
            target=pick(args.target, "target"),
            mode=pick(args.mode, "mode", "local"),
        )
    elif args.command == "serve":
        from serveasy.cli.commands.serve import run_serve
        run_serve(host=args.host, port=args.port, models_dir=args.models_dir, reload=args.reload)
    elif args.command == "fix":
        from serveasy.cli.commands.fix import run_fix
        run_fix(
            model_dir=args.model_dir,
            sample_input=args.sample_input,
            yes=args.yes,
            dry_run=args.dry_run,
        )
    elif args.command == "init":
        from serveasy.cli.commands.init import run_init
        run_init(args.artifact, out=args.out, name=args.name, version=args.version, device=args.device,
                 routing=args.routing, sample_input=args.sample_input, framework=args.framework, force=args.force)
    elif args.command == "package":
        from serveasy.cli.commands.package import run_package
        run_package(args.model, out=args.out, no_zip=args.no_zip)
    elif args.command == "export":
        from serveasy.cli.commands.package import run_export
        run_export(args.model, target=args.target, out=args.out, list_targets=args.list_targets)
    elif args.command == "snippets":
        from serveasy.cli.commands.snippets import run_snippets
        run_snippets(args.model, lang=args.lang, host=args.host, api_key=args.api_key)
    elif args.command == "benchmark":
        from serveasy.cli.commands.benchmark import run_benchmark
        run_benchmark(args.model, n=args.n, warmup=args.warmup, input_json=args.input_json, url=args.url,
                      api_key=args.api_key, concurrency=args.concurrency, as_json=args.as_json)
    elif args.command == "recommend":
        from serveasy.cli.commands.recommend import run_recommend
        run_recommend(args.target, as_json=args.as_json)
    elif args.command == "expose":
        from serveasy.cli.commands.expose import run_expose
        run_expose(provider=args.provider, port=args.port, yes=args.yes)
    elif args.command == "logs":
        from serveasy.cli.commands.logs import run_logs
        run_logs(
            event=args.event,
            component=args.component,
            model_id=args.model_id,
            request_id=args.request_id,
            job_id=args.job_id,
            deployment_id=args.deployment_id,
            level=args.level,
            since=args.since,
            limit=args.limit,
            format=args.format,
            follow=args.follow,
            stats=args.stats,
            purge=args.purge,
            older_than=args.older_than,
            yes=args.yes,
        )
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
