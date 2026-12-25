"""Exposure providers: start a tunnel to a local port and report its public URL.

A public tunnel puts your server on the internet. The CLI therefore asks first, and the server's
default API keys (dev-key, admin-key) are well known: set real ones before exposing anything.
Providers take `popen` and `http_get` so tests never start a real process or open a real tunnel.
"""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable


class ExposureError(RuntimeError):
    pass


@dataclass
class Tunnel:
    provider: str
    url: str
    port: int
    process: Any = field(default=None, repr=False)

    def stop(self) -> None:
        """Stop the tunnel process this object started (and only that)."""
        proc = self.process
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        except Exception:
            pass
        self.process = None


def _http_get_json(url: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310  (fixed local URL)
        return json.loads(r.read().decode("utf-8"))


def lan_ip() -> str:
    """This machine's address on the local network (no packets are sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


class ExposureProvider(ABC):
    name: str = ""
    binary: str = ""
    install_hint: str = ""

    def available(self) -> bool:
        return shutil.which(self.binary) is not None

    @abstractmethod
    def start(
        self,
        port: int,
        *,
        popen: Callable[..., Any] = subprocess.Popen,
        http_get: Callable[[str], dict] = _http_get_json,
        timeout: float = 20.0,
    ) -> Tunnel:
        """Start the tunnel and return it once its public URL is known. Raises ExposureError."""


_PROVIDERS: dict[str, ExposureProvider] = {}


def register(provider: ExposureProvider) -> ExposureProvider:
    _PROVIDERS[provider.name] = provider
    return provider


def get_provider(name: str) -> ExposureProvider:
    from serveasy.exposure import providers  # noqa: F401  (registers the built-ins)
    try:
        return _PROVIDERS[name]
    except KeyError:
        raise ValueError(f"Unknown provider {name!r}. Choose from: {', '.join(sorted(_PROVIDERS))}") from None


def list_providers() -> list[ExposureProvider]:
    from serveasy.exposure import providers  # noqa: F401
    return [_PROVIDERS[k] for k in sorted(_PROVIDERS)]
