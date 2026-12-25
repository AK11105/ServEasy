"""CLI edge cases with real artifacts: names, races, redeploys, sample-input forms.
python edge_cli.py <zoo_dir> <work_dir> <python>
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZOO, WORK, PY = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir(parents=True)
LR = ZOO / "sk_logreg_pkl.pkl"
ROW = json.dumps([5.1, 3.5, 1.4, 0.2])
RESULTS = []


def env(models: Path):
    e = dict(os.environ)
    e.update({"GROQ_API_KEY": "", "REDIS_URL": "", "DATABASE_URL": "", "SERVEASY_CACHE": "0", "MODELS_DIR": str(models),
              "PYTHONPATH": os.pathsep.join(filter(None, [os.environ.get("SE_SRC", ""), str(ZOO)])), "PYTHONIOENCODING": "utf-8"})
    return e


def deploy(models: Path, art: Path, name: str, version="v1", sample=ROW, extra=(), cwd=None, stdin=None):
    cmd = [PY, "-m", "serveasy.cli", "deploy", str(art), "--name", name, "--version", version, "--device", "cpu", "--routing", "static", "--yes"]
    if sample is not None:
        cmd += ["--sample-input", sample]
    cmd += list(extra)
    return subprocess.run(cmd, env=env(models), cwd=str(cwd or WORK), capture_output=True, text=True, timeout=300, encoding="utf-8",
                          errors="replace", input=stdin)


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (("  - " + detail) if detail else ""), flush=True)


# 1. path traversal and odd names ------------------------------------------------------------------
models = WORK / "m1"
models.mkdir()
sentinel_parent = WORK
for bad in ("../escape", "..\\escape2", "a/b", "/abs/path", "C:\\win\\path", "con", "", " ", "x" * 300, "na me", "a;b", "ü-model", "-flag", "."):
    before = {p for p in WORK.rglob("*") if p.is_dir()}
    r = deploy(models, LR, bad)
    after = {p for p in WORK.rglob("*") if p.is_dir()}
    escaped = [p for p in after - before if models not in p.parents and p != models and "m1" not in str(p) and p.name != "logs"]
    wrote = (models / bad).exists() if bad.strip("./\\ ") else False
    check(f"name {bad[:20]!r}: nothing written outside models/", not escaped and not any("escape" in p.name for p in WORK.iterdir()),
          f"rc={r.returncode} {(r.stdout + r.stderr).strip().splitlines()[-1][:100] if (r.stdout + r.stderr).strip() else ''}")

# 2. redeploy same name/version, new version, routes keep both ------------------------------------------
models = WORK / "m2"
models.mkdir()
for v in ("v1", "v1", "v2"):
    r = deploy(models, LR, "iris", version=v)
    check(f"deploy iris {v} rc=0", r.returncode == 0, (r.stdout + r.stderr)[-150:].replace("\n", " "))
routes = json.loads((models / "routes.json").read_text(encoding="utf-8")) if (models / "routes.json").exists() else {}
check("routes.json valid and iris present", "iris" in routes, str(routes)[:100])
check("both versions on disk", (models / "iris/v1/definition.py").exists() and (models / "iris/v2/definition.py").exists())

# 3. N parallel deploys into ONE models dir: routes.json must keep every rule ----------------------------
models = WORK / "m3"
models.mkdir()
N = 8


def one(i):
    return deploy(models, LR, f"par{i}", cwd=WORK)


t = time.time()
with ThreadPoolExecutor(N) as pool:
    rs = list(pool.map(one, range(N)))
routes = {}
try:
    routes = json.loads((models / "routes.json").read_text(encoding="utf-8"))
except Exception as e:
    print("routes.json unreadable:", e)
missing = [f"par{i}" for i in range(N) if f"par{i}" not in routes]
check(f"{N} parallel deploys: all succeed", all(r.returncode == 0 for r in rs), f"{[r.returncode for r in rs]} in {time.time() - t:.0f}s")
check(f"{N} parallel deploys: routes.json keeps every rule", not missing, f"missing: {missing}")

# 4. sample input forms ----------------------------------------------------------------------------
models = WORK / "m4"
models.mkdir()
(WORK / "sample.json").write_text(ROW, encoding="utf-8")
for label, kw in (("inline json", dict(sample=ROW)), ("@file", dict(sample="@" + str(WORK / "sample.json"))),
                  ("stdin", dict(sample="-", stdin=ROW)), ("inferred (none given)", dict(sample=None)),
                  ("space-separated numbers", dict(sample="5.1 3.5 1.4 0.2")), ("python-ish list quotes", dict(sample="[5.1, 3.5, 1.4, 0.2]"))):
    r = deploy(models, LR, "s-" + label.split()[0].strip("@-()"), **kw)
    check(f"sample input {label}", r.returncode == 0, (r.stdout + r.stderr)[-140:].replace("\n", " "))

# 5. a file path with spaces, relative path, and a directory given as a file --------------------------------
models = WORK / "m5"
models.mkdir()
shutil.copy(LR, WORK / "my model (1).pkl")
r = deploy(models, WORK / "my model (1).pkl", "spaced")
check("artifact path with spaces and parens", r.returncode == 0, (r.stdout + r.stderr)[-120:].replace("\n", " "))
rel = subprocess.run([PY, "-m", "serveasy.cli", "deploy", "my model (1).pkl", "--name", "rel", "--version", "v1", "--device", "cpu", "--routing", "static",
                      "--sample-input", ROW, "--yes"], env=env(models), cwd=str(WORK), capture_output=True, text=True, timeout=300, encoding="utf-8", errors="replace")
check("relative artifact path", rel.returncode == 0, (rel.stdout + rel.stderr)[-120:].replace("\n", " "))
r = deploy(models, WORK / "does-not-exist.pkl", "ghost")
check("missing artifact: clean message, exit 1, no traceback", r.returncode == 1 and "Traceback" not in r.stdout + r.stderr, (r.stdout + r.stderr)[-120:].replace("\n", " "))

# 6. read-only / missing models dir -----------------------------------------------------------------
r = deploy(WORK / "nope" / "deeper" / "models", LR, "mk")
check("models dir that does not exist yet is created", r.returncode == 0, (r.stdout + r.stderr)[-120:].replace("\n", " "))

bad = [n for n, ok, _ in RESULTS if not ok]
print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed; failures: {bad}")
