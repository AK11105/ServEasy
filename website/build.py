"""
Build the ServEasy docs site. This is the entry point for local builds and CI.

    python website/build.py             verify every claim, build the site, check it
    python website/build.py --no-verify reuse website/claims.json (local iteration only)

Steps
  1. verify.py runs every documented claim against the real code (HTTP API through the test
     client, config and Compose files, the CLI itself). Any failure stops the build.
  2. Astro builds the pages (website/content/pages) and the animated scenes (website/src/scenes).
  3. Every claim id used in a page or a scene must exist, and every claim must be used somewhere.
  4. Claim markers are stripped from the published HTML, so readers never see them.
  5. Every relative link and in-page anchor in the output must resolve.
  6. website/PROOF.md records what was proven and where it is used (for maintainers, not published).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DIST = HERE / "dist"


def fail(msg: str):
    print("BUILD FAILED: " + msg, file=sys.stderr)
    sys.exit(1)


def commit_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def run_astro():
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        fail("npm was not found. Install Node 20+ to build the docs site.")
    if not (HERE / "node_modules").exists():
        print("installing node dependencies...")
        r = subprocess.run([npm, "ci"] if (HERE / "package-lock.json").exists() else [npm, "install"], cwd=HERE)
        if r.returncode:
            fail("npm install failed")
    r = subprocess.run([npm, "run", "build"], cwd=HERE)
    if r.returncode:
        fail("astro build failed")


def claim_uses() -> dict[str, set[str]]:
    """claim id -> where it is used (page ids and scene files)"""
    uses: dict[str, set[str]] = {}
    for f in sorted((HERE / "content" / "pages").glob("*.html")):
        for m in re.finditer(r"""data-claim=(["'])([^"']+)\1""", f.read_text(encoding="utf-8")):
            for cid in m.group(2).split():
                uses.setdefault(cid, set()).add(f.stem)
    for f in sorted((HERE / "src" / "scenes").glob("*.ts")):
        if f.name in ("util.ts", "types.ts", "icons.ts", "index.ts"):
            continue
        txt = f.read_text(encoding="utf-8")
        for m in re.finditer(r"""\bc\(\s*'([^']+)'""", txt):
            for cid in m.group(1).split():
                uses.setdefault(cid, set()).add("diagram:" + f.stem)
    return uses


def main():
    no_verify = "--no-verify" in sys.argv
    sys.path.insert(0, str(HERE))
    if no_verify:
        claims = json.loads((HERE / "claims.json").read_text(encoding="utf-8"))
    else:
        import verify
        claims = verify.run_all()
        (HERE / "claims.json").write_text(json.dumps(claims, indent=1), encoding="utf-8")
    bad = {k: v for k, v in claims.items() if not v["ok"]}
    if bad:
        for k, v in bad.items():
            print(f"  FAIL {k}: {v['error']}", file=sys.stderr)
        fail(f"{len(bad)} claim(s) no longer match the code. Fix the docs (or the code), then rebuild.")

    uses = claim_uses()
    unknown = sorted(set(uses) - set(claims))
    if unknown:
        fail("claim ids used in pages or diagrams but not defined in verify.py: " + ", ".join(unknown))
    unused = sorted(set(claims) - set(uses))
    if unused:
        fail("claims defined in verify.py but never used (remove or use them): " + ", ".join(unused))

    run_astro()
    if not DIST.exists():
        fail("astro produced no dist folder")

    # strip claim markers from everything published
    for f in DIST.glob("*.html"):
        t = f.read_text(encoding="utf-8")
        f.write_text(re.sub(r"""\sdata-claim=(["'])[^"']+\1""", "", t), encoding="utf-8")
    if any("data-claim" in f.read_text(encoding="utf-8") for f in DIST.glob("*.html")):
        fail("claim markers leaked into the published HTML")
    (DIST / ".nojekyll").write_text("")

    # links and anchors
    pages = {f.stem: f.read_text(encoding="utf-8") for f in DIST.glob("*.html")}
    anchors = {p: set(re.findall(r'\bid="([^"]+)"', t)) for p, t in pages.items()}
    errors = []
    for p, t in pages.items():
        for m in re.finditer(r"""href=\\?["']([^"'\\]+)\\?["']""", t):
            href = m.group(1)
            if href.startswith(("http", "mailto:", "/", "data:", "javascript:")):
                continue
            target, _, frag = href.partition("#")
            if target:
                if target.endswith(".html"):
                    tp = target[:-5]
                    if tp not in pages:
                        errors.append(f"{p}: link to unknown page {target}")
                        continue
                    if frag and frag not in anchors[tp]:
                        errors.append(f"{p}: {target}#{frag} anchor not found")
                elif not (DIST / target).exists():
                    errors.append(f"{p}: missing file {target}")
            elif frag and frag not in anchors[p]:
                errors.append(f"{p}: #{frag} anchor not found")
    if errors:
        for e in sorted(set(errors)):
            print("  " + e, file=sys.stderr)
        fail(f"{len(set(errors))} broken link(s)")

    sha = commit_sha()
    lines = ["# Documentation proof report", "",
             f"Generated by `website/build.py` at commit `{sha}`. Every check below was executed against the code on this build and passed.", "",
             f"**{len(claims)} checks, all passing.** This file is for maintainers and is not published.", "",
             "| Check | What it proves | Used in |", "|---|---|---|"]
    for cid in sorted(claims):
        lines.append(f"| `{cid}` | {claims[cid]['text'].replace('|', '/')} | {', '.join(sorted(uses[cid]))} |")
    (HERE / "PROOF.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"built {len(pages)} pages, {len(claims)} claims verified -> {DIST}")


if __name__ == "__main__":
    main()
