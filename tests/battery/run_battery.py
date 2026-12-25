"""Deploy every artifact in a zoo with the real CLI, serve them all with the real server, check every answer.

python run_battery.py <zoo_dir> <work_dir> <python-with-serveasy> [id-substring-filter]
Nothing mocked: real subprocesses, real HTTP. No LLM key, no Redis/Postgres, no network.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZOO, WORK, PY = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
FILTER = sys.argv[4] if len(sys.argv) > 4 else ""
WORK.mkdir(parents=True, exist_ok=True)
manifest = [e for e in json.loads((ZOO / "manifest.json").read_text(encoding="utf-8")) if any(f in e["id"] for f in FILTER.split("|"))]


def env_for(models_dir: Path, **extra):
    env = dict(os.environ)
    env.update({"GROQ_API_KEY": "", "REDIS_URL": "", "DATABASE_URL": "", "SERVEASY_CACHE": "0", "ENV": "development",
                "MODELS_DIR": str(models_dir), "PYTHONPATH": os.pathsep.join(filter(None, [os.environ.get("SE_SRC", ""), str(ZOO)])), "PYTHONIOENCODING": "utf-8", "TF_CPP_MIN_LOG_LEVEL": "3",
                "API_KEYS": "k:t:predict,read_models,admin", "LOG_LEVEL": "CRITICAL",
                "SQLITE_DB_PATH": str(WORK / "jobs.db"), "LOG_DB_PATH": str(WORK / "events.db"), "LOG_ERROR_FILE": str(WORK / "err.log")})
    env.update(extra)
    return env


def deploy(e):
    wd = WORK / "deploy" / e["id"]
    if wd.exists():
        shutil.rmtree(wd, ignore_errors=True)
    models = wd / "models"
    models.mkdir(parents=True)
    cmd = [PY, "-m", "serveasy.cli", "deploy", str(ZOO / e["file"]), "--name", e["id"].replace("_", "-"), "--version", "v1",
           "--device", "cpu", "--routing", "static", "--yes"]
    if not e["infer"] and e["sample"] is not None:
        cmd += ["--sample-input", json.dumps(e["sample"])]
    t = time.time()
    try:
        r = subprocess.run(cmd, env=env_for(models), cwd=str(wd), capture_output=True, text=True, timeout=900, encoding="utf-8", errors="replace")
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as ex:
        rc, out, err = -9, (ex.stdout or b"").decode("utf-8", "replace") if isinstance(ex.stdout, bytes) else (ex.stdout or ""), "TIMEOUT"
    dt = time.time() - t
    name = e["id"].replace("_", "-")
    rec = None
    p = models / name / "v1" / "metadata.json"
    if p.exists():
        rec = json.loads(p.read_text(encoding="utf-8"))
    defn = models / name / "v1" / "definition.py"
    text = defn.read_text(encoding="utf-8") if defn.exists() else ""
    scaffold = "NotImplementedError" in text or "TODO" in text
    (wd / "stdout.txt").write_text(out, encoding="utf-8")
    (wd / "stderr.txt").write_text(err, encoding="utf-8")
    return dict(id=e["id"], rc=rc, secs=round(dt, 1), record=rec, scaffold=scaffold, out=out, err=err, name=name, wd=str(wd))


def approx(a, b, tol=2e-3):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(approx(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(approx(x, y, tol) for x, y in zip(a, b))
    return a == b


def squeeze(x):
    # a served answer may keep a batch axis of one that the ground truth does not have
    while isinstance(x, list) and len(x) == 1 and isinstance(x[0], (list, dict)):
        x = x[0]
    return x


def http(url, body=None, key="k"):
    for attempt in range(40):
        out = _http(url, body, key)
        if out[0] != 429:        # the server's rate limiter is doing its job: wait and ask again
            return out
        time.sleep(1.5)
    return out


def _http(url, body=None, key="k"):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 method="POST" if body is not None else "GET", headers={"X-API-Key": key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as ex:
        try:
            return ex.code, json.loads(ex.read() or b"null")
        except Exception:
            return ex.code, None


def main():
    print(f"deploying {len(manifest)} artifacts (4 at a time) ...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(deploy, manifest))
    print(f"deploys done in {time.time() - t0:.0f}s", flush=True)

    merged = WORK / "merged" / "models"
    if merged.parent.exists():
        shutil.rmtree(merged.parent, ignore_errors=True)
    merged.mkdir(parents=True)
    routes = {}
    for r in results:
        src = Path(r["wd"]) / "models"
        d = src / r["name"]
        if d.exists():
            shutil.copytree(d, merged / r["name"])
        rp = src / "routes.json"
        if rp.exists():
            routes.update(json.loads(rp.read_text(encoding="utf-8")))
    (merged / "routes.json").write_text(json.dumps(routes, indent=2), encoding="utf-8")

    # serve all of it with the real server
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    srv = subprocess.Popen([PY, "-m", "serveasy.cli", "serve", "--port", str(port), "--models-dir", str(merged)], env=env_for(merged),
                           cwd=str(WORK), stdout=open(WORK / "server.out", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            try:
                if http(base + "/health")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.3)
        rows = []
        for e, r in zip(manifest, results):
            row = dict(id=e["id"], kind=e["kind"], mode=e["mode"], secs=r["secs"], verdict="?", detail="")
            rec = r["record"]
            out = r["out"] + r["err"]
            if e["mode"] == "refuse":
                pw = list(ZOO.glob("PWNED*"))
                if pw:
                    row.update(verdict="UNSAFE", detail="payload executed: " + ",".join(p.name for p in pw))
                elif rec and rec.get("validated"):
                    row.update(verdict="FAIL", detail="hostile pickle was deployed as validated")
                else:
                    row.update(verdict="PASS", detail="refused / not loaded")
            elif e["mode"] == "error":
                tb = "Traceback (most recent call last)" in out
                if tb:
                    row.update(verdict="FRICTION", detail="raw traceback shown to the user: " + out.strip().splitlines()[-1][:120])
                elif rec and rec.get("validated"):
                    row.update(verdict="FAIL", detail="garbage deployed as validated")
                else:
                    row.update(verdict="PASS", detail=f"clean outcome rc={r['rc']}")
            elif e["mode"] == "scaffold":
                if r["scaffold"] or (rec and not rec.get("validated")) or r["rc"] != 0 or "scaffold" in out.lower():
                    row.update(verdict="PASS" if "Traceback (most recent call last)" not in out else "FRICTION",
                               detail="scaffold / honest refusal" if "Traceback" not in out else "traceback shown")
                elif rec and rec.get("validated"):
                    row.update(verdict="BONUS", detail=f"deployed validated ({rec.get('generated_by')}) though a scaffold was expected")
                else:
                    row.update(verdict="PASS", detail="no deployment written")
            else:  # ok
                if not rec:
                    last = [l for l in out.strip().splitlines() if l.strip()][-3:]
                    row.update(verdict="FAIL_DEPLOY", detail=f"rc={r['rc']} no deployment | " + " / ".join(x[:110] for x in last))
                elif r["scaffold"] or not rec.get("validated"):
                    row.update(verdict="FAIL_SCAFFOLD", detail=f"fell back to a scaffold (framework={rec.get('framework')}, validated={rec.get('validated')})")
                else:
                    code, body = http(base + "/predict", {"model": r["name"], "version": "v1", "data": e["sample"]})
                    if code != 200:
                        row.update(verdict="FAIL_SERVE", detail=f"HTTP {code}: {str(body)[:150]}")
                    else:
                        got = body.get("result") if isinstance(body, dict) else body
                        if e["expect"] is None:
                            ok = got not in (None, [], "")
                            row.update(verdict="PASS" if ok else "FAIL_ANSWER", detail=f"unchecked answer {str(got)[:60]}")
                        elif approx(got, e["expect"]) or approx(squeeze(got), squeeze(e["expect"])):
                            row.update(verdict="PASS", detail=f"matches ({rec.get('framework')}, {rec.get('generated_by')})")
                        else:
                            row.update(verdict="WRONG_ANSWER", detail=f"served {str(got)[:80]} vs expected {str(e['expect'])[:80]}")
                        # metadata endpoint
                        mc, _ = http(base + f"/models/{r['name']}/v1/metadata")
                        if mc != 200:
                            row["detail"] += f" | metadata HTTP {mc}"
            rows.append(row)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()

    (WORK / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    width = max(len(r["id"]) for r in rows)
    order = {"PASS": 5, "BONUS": 4}
    for r in sorted(rows, key=lambda r: (order.get(r["verdict"], 0), r["id"])):
        print(f"{r['verdict']:<14} {r['id']:<{width}} {r['secs']:>6}s  {r['detail'][:170]}")
    from collections import Counter
    print(Counter(r["verdict"] for r in rows))


main()
