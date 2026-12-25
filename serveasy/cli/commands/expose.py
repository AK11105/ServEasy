"""serveasy expose: put a local server on a public URL through a tunnel provider."""
from __future__ import annotations

import sys
import time

from rich.console import Console

from serveasy.cli.core.prompts import _is_interactive
from serveasy.exposure import ExposureError, get_provider, lan_ip, list_providers

console = Console()

_WARNING = (
    "[yellow]This puts your server on the public internet.[/yellow] Anyone with the URL can call it.\n"
    "  The default API keys (dev-key, admin-key) are public knowledge: set real ones in .env first."
)


def run_expose(*, provider: str = "cloudflared", port: int = 8000, yes: bool = False, hold: bool = True,
               popen=None, http_get=None) -> None:
    try:
        p = get_provider(provider)
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    if not p.available():
        console.print(f"[red]Error:[/red] {p.binary} is not installed or not on PATH.\n  {p.install_hint}")
        sys.exit(1)

    console.print(_WARNING)
    if not yes:
        if not _is_interactive():
            console.print("[red]Error:[/red] confirm with --yes (non-interactive session).")
            sys.exit(1)
        if input(f"  Open a {p.name} tunnel to port {port}? (y/N) > ").strip().lower() not in ("y", "yes"):
            console.print("Not exposed.")
            return

    kwargs = {}
    if popen is not None:
        kwargs["popen"] = popen
    if http_get is not None:
        kwargs["http_get"] = http_get
    try:
        tunnel = p.start(port, **kwargs)
    except ExposureError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)

    console.print(f"\n[green]Public URL:[/green] {tunnel.url}")
    console.print(f"  Local:      http://localhost:{port}")
    console.print(f"  Try it:     curl {tunnel.url}/health")
    if not hold:
        return
    console.print("  Press Ctrl-C to close the tunnel.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        tunnel.stop()
        console.print("\nTunnel closed.")


def describe_modes(port: int = 8000) -> dict[str, str]:
    """How to reach the server in each --mode."""
    ip = lan_ip()
    return {
        "local": f"http://localhost:{port}",
        "lan": f"http://{ip}:{port}   (start the server with: serveasy serve --host 0.0.0.0)",
        "public": "serveasy serve, then: serveasy expose --provider cloudflared   (opens a public tunnel after you confirm)",
    }


def list_available() -> list[str]:
    return [f"{p.name} ({'installed' if p.available() else 'not installed'})" for p in list_providers()]
