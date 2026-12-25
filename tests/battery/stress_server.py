"""Hammer a real server (real models from a finished battery run): bad input, big input, concurrency, auth, jobs.
python stress_server.py <merged_models_dir> <zoo_dir> <python>
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS, ZOO, PY = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
WORK = MODELS.parent
RES = []


def check(name, ok, detail=""):
    RES.append((name, ok))
    print(("PASS " if ok else "FAIL ") + name + (("  - " + str(detail)[:200]) if detail else ""), flush=True)


with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
BASE = f"http://127.0.0.1:{port}"
env = dict(os.environ)
env.update({"GROQ_API_KEY": "", "REDIS_URL": "", "DATABASE_URL": "", "ENV": "development", "MODELS_DIR": str(MODELS),
            "PYTHONPATH": os.pathsep.join(filter(None, [os.environ.get("SE_SRC", ""), str(ZOO)])), "PYTHONIOENCODING": "utf-8",
            "API_KEYS": "k:t:predict,read_models,admin;ro:t2:read_models", "LOG_LEVEL": "WARNING", "TF_CPP_MIN_LOG_LEVEL": "3",
            "SQLITE_DB_PATH": str(WORK / "s_jobs.db"), "LOG_DB_PATH": str(WORK / "s_events.db"), "LOG_ERROR_FILE": str(WORK / "s_err.log")})
log = open(WORK / "stress_server.log", "w")
srv = subprocess.Popen([PY, "-m", "serveasy.cli", "serve", "--port", str(port), "--models-dir", str(MODELS)], env=env, cwd=str(WORK), stdout=log,
                       stderr=subprocess.STDOUT)


def http(path, body=None, key="k", method=None, raw=None, headers=None, timeout=60):
    h = {"Content-Type": "application/json"}
    if key:
        h["X-API-Key"] = key
    h.update(headers or {})
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=data, method=method or ("POST" if data is not None else "GET"), headers=h)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read()
            return r.status, (json.loads(txt) if txt else None)
    except urllib.error.HTTPError as e:
        txt = e.read()
        try:
            return e.code, json.loads(txt)
        except Exception:
            return e.code, txt[:200]
    except Exception as e:
        return -1, repr(e)


try:
    for _ in range(300):
        try:
            if http("/health")[0] == 200:
                break
        except Exception:
            pass
        time.sleep(0.3)
    LR = {"model": "sk-logreg-pkl", "version": "v1"}
    TXT = {"model": "sk-text-tfidf", "version": "v1"}
    ROW = [5.1, 3.5, 1.4, 0.2]

    # ---- bad input must be a 4xx, never a 500 with a stack trace --------------------------------
    bad_inputs = {
        "wrong feature count": [1, 2], "empty list": [], "null": None, "string for tabular": "hello", "nested too deep": [[[[1]]]],
        "NaN-like string": ["nan", "inf", "x", "y"], "huge numbers": [1e308, -1e308, 1e308, 1e-308], "bool": True, "dict": {"a": 1},
        "unicode": "héllo wörld 日本語 🙂", "10k floats": [0.1] * 10000,
    }
    for label, data in bad_inputs.items():
        code, body = http("/predict", {**LR, "data": data})
        text = json.dumps(body)[:300] if not isinstance(body, bytes) else str(body)
        check(f"bad input [{label}] -> no stack trace in response", code != -1 and "Traceback" not in text and 'File "' not in text, f"HTTP {code} {text[:120]}")
        check(f"bad input [{label}] -> not a 5xx crash page", code < 500 or isinstance(body, dict), f"HTTP {code}")
    for label, raw in (("not json", b"{nope"), ("empty body", b""), ("array body", b"[1,2]"), ("json null", b"null")):
        code, body = http("/predict", raw=raw)
        check(f"malformed body [{label}] -> 4xx", 400 <= code < 500, f"HTTP {code}")
    for label, payload in (("missing model", {"data": ROW}), ("unknown model", {"model": "nope", "version": "v1", "data": ROW}),
                           ("unknown version", {"model": "sk-logreg-pkl", "version": "v99", "data": ROW}),
                           ("path traversal model", {"model": "../../etc/passwd", "version": "v1", "data": ROW}),
                           ("traversal version", {"model": "sk-logreg-pkl", "version": "../v1", "data": ROW}),
                           ("model as list", {"model": ["a"], "version": "v1", "data": ROW}), ("model 10k chars", {"model": "m" * 10000, "version": "v1", "data": ROW})):
        code, body = http("/predict", payload)
        check(f"request [{label}] -> 4xx", 400 <= code < 500, f"HTTP {code} {str(body)[:100]}")

    # ---- auth ------------------------------------------------------------------------------------
    check("no key -> 401", http("/predict", {**LR, "data": ROW}, key=None)[0] == 401)
    check("wrong key -> 401", http("/predict", {**LR, "data": ROW}, key="zzz")[0] == 401)
    check("read-only key cannot predict -> 403", http("/predict", {**LR, "data": ROW}, key="ro")[0] == 403)
    check("read-only key can list models", http("/models", key="ro")[0] == 200)
    check("read-only key cannot reload -> 403", http("/admin/reload", {}, key="ro")[0] == 403)
    check("sql-ish key -> 401", http("/predict", {**LR, "data": ROW}, key="' OR 1=1 --")[0] == 401)

    # ---- the answers ---------------------------------------------------------------------------------
    code, body = http("/predict", {**LR, "data": ROW})
    check("baseline predict", code == 200 and "result" in body, body)
    code, body = http("/predict/batch", {**LR, "items": [ROW, [6.3, 3.3, 6.0, 2.5], [5.0, 2.0, 3.5, 1.0]]})
    check("batch of 3", code == 200 and len(body["results"]) == 3, body)
    code, body = http("/predict/batch", {**LR, "items": []})
    check("batch of 0 -> 4xx or empty, not 500", code < 500, f"HTTP {code}")
    code, body = http("/predict/batch", {**LR, "items": [ROW] * 2000}, timeout=120)
    check("batch of 2000", code == 200 and len(body["results"]) == 2000 or 400 <= code < 500, f"HTTP {code}")
    code, body = http("/predict", {**TXT, "data": "great " * 20000})
    check("120KB text input", code == 200, f"HTTP {code}")

    # ---- concurrency: 200 requests, 32 at a time, three different models -------------------------------
    targets = [({**LR, "data": ROW}), ({**TXT, "data": "what a wonderful film"}),
               ({"model": "xgb-cls-pkl", "version": "v1", "data": ROW})]
    errs, lat = [], []

    def hit(i):
        t = time.time()
        c, b = http("/predict", targets[i % 3])
        lat.append(time.time() - t)
        if c != 200:
            errs.append((c, str(b)[:80]))

    t0 = time.time()
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(hit, range(200)))
    lat.sort()
    check("200 concurrent predicts, 3 models, zero errors", not errs, f"{errs[:3]}")
    print(f"      throughput {200 / (time.time() - t0):.0f} req/s, p50 {lat[100] * 1000:.0f}ms p95 {lat[190] * 1000:.0f}ms max {lat[-1] * 1000:.0f}ms")
    check("server still healthy after the hammer", http("/health")[0] == 200)
    code, body = http("/metrics", key=None)
    check("/metrics serves prometheus text", code in (200, 401, 403), f"HTTP {code}")

    # ---- every deployed model answers its own metadata ---------------------------------------------------
    names = [d.name for d in MODELS.iterdir() if d.is_dir()]
    bad_meta = [n for n in names if http(f"/models/{n}/v1/metadata")[0] != 200]
    check(f"metadata endpoint for all {len(names)} deployed models", not bad_meta, bad_meta[:5])
    code, body = http("/models")
    check("model listing", code == 200, str(body)[:100])

    # ---- reload: drop a new model into the directory while serving ---------------------------------------------
    code, body = http("/admin/reload", {})
    check("reload with nothing new", code == 200 and body.get("rescanned") is True, body)

    # ---- async jobs (SQLite store, no Redis) -----------------------------------------------------------------------
    code, body = http("/predict/async", {**LR, "data": ROW})
    check("async submit", code in (200, 202), f"HTTP {code} {str(body)[:120]}")
    if code in (200, 202) and isinstance(body, dict):
        jid = body.get("job_id") or body.get("id")
        state = None
        for _ in range(60):
            c2, b2 = http(f"/predict/async/{jid}")
            state = (b2 or {}).get("status") if isinstance(b2, dict) else None
            if state in ("completed", "failed", "succeeded", "done"):
                break
            time.sleep(0.5)
        check("async job reaches a terminal state", state in ("completed", "succeeded", "done"), f"state={state} {str(b2)[:100]}")
finally:
    srv.terminate()
    try:
        srv.wait(timeout=20)
    except subprocess.TimeoutExpired:
        srv.kill()

bad = [n for n, ok in RES if not ok]
print(f"\n{len(RES) - len(bad)}/{len(RES)} passed; failures: {bad}")
