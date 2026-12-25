"""One sentence on what a routing choice will do, given what is already deployed."""
from __future__ import annotations

from serveasy.config.routing import ROUTES
from serveasy.services import routing_store


def describe(name: str, version: str, strategy: str) -> str:
    previous = routing_store.load().get(name) or ROUTES.get(name)
    entry, note = routing_store.build_entry(version, strategy, previous)
    if note:
        return f"{strategy} requested, but {note}"
    if entry.get("strategy") == "static":
        return f"all traffic goes to {version}."
    if entry.get("strategy") == "canary":
        return f"{entry.get('canary_percent', 10)}% of traffic goes to {version}, the rest to {entry.get('primary')}."
    return "traffic is split between " + ", ".join(f"{v} ({w}%)" for v, w in entry.get("variants", {}).items()) + "."
