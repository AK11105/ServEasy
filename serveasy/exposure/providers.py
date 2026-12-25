"""ngrok and cloudflared (Cloudflare quick tunnels)."""
from __future__ import annotations

import queue
import re
import subprocess
import threading
import time
from typing import Any, Callable

from serveasy.exposure.base import ExposureError, ExposureProvider, Tunnel, _http_get_json, register


class NgrokProvider(ExposureProvider):
    name = "ngrok"
    binary = "ngrok"
    install_hint = "Install ngrok (https://ngrok.com/download) and run `ngrok config add-authtoken <token>` once."
    api = "http://127.0.0.1:4040/api/tunnels"

    def start(self, port, *, popen=subprocess.Popen, http_get=_http_get_json, timeout=20.0, sleep=time.sleep):
        proc = popen(["ngrok", "http", str(port), "--log", "stdout"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                tunnels = http_get(self.api).get("tunnels", [])
            except Exception:
                tunnels = []
            for t in tunnels:
                url = t.get("public_url", "")
                if url.startswith("https://"):
                    return Tunnel(self.name, url, port, proc)
            if proc.poll() is not None:
                raise ExposureError("ngrok exited before opening a tunnel. Is your authtoken set?")
            sleep(0.5)
        Tunnel(self.name, "", port, proc).stop()
        raise ExposureError("ngrok did not report a public URL in time.")


_TRYCLOUDFLARE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


class CloudflaredProvider(ExposureProvider):
    name = "cloudflared"
    binary = "cloudflared"
    install_hint = "Install cloudflared (https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/). Quick tunnels need no account."

    def start(self, port, *, popen=subprocess.Popen, http_get=_http_get_json, timeout=20.0):
        proc = popen(
            ["cloudflared", "tunnel", "--url", f"http://localhost:{port}", "--no-autoupdate"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )
        lines: "queue.Queue[str | None]" = queue.Queue()

        def pump() -> None:
            for line in iter(proc.stderr.readline, ""):
                lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                continue
            if line is None:
                break
            m = _TRYCLOUDFLARE.search(line)
            if m:
                return Tunnel(self.name, m.group(0), port, proc)
        Tunnel(self.name, "", port, proc).stop()
        raise ExposureError("cloudflared did not report a public URL in time.")


register(NgrokProvider())
register(CloudflaredProvider())
