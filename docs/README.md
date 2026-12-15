# ServEasy: internal guides

These documents are for the people building ServEasy. The public, user-facing documentation is the website (`website/`, published at https://ak11105.github.io/ServEasy/). Every claim on the website is verified against the code on each build; the guides here are not, so when a guide and the website disagree, trust the website and fix the guide.

Status (2026-12-11): active development, resumed after the July 2026 freeze. See `planning/history.md`.

## Read in this order

1. `product/overview.md`: what the product is, who it is for, what is solid and what is not.
2. `product/strategy.md`: positioning and personas.
3. `planning/current-priorities.md`: what to work on, in order, and the open LLM decision.
4. `reference/known-issues.md`: defects in the current code, each checked by the docs build.
5. `planning/roadmap.md` and `planning/issue-planner.md`: committed scope and issue tracking.

## Map

| Folder | What is in it |
|---|---|
| `product/` | `overview.md`, `strategy.md` |
| `planning/` | `current-priorities.md`, `roadmap.md`, `issue-planner.md`, `implementation-plan.md`, `new-features.md`, `future-architecture.md`, `history.md` |
| `design/` | `inspector-fix-design.md` (inspector v2), `cli-fixes.md` (CLI bugs and fixes) |
| `ops/` | `docker-compose.md`, `codeql-reference.md` |
| `reference/` | `known-issues.md` |
| `archive/` | Superseded inspector designs, kept for their reasoning |

## Keeping this honest

* A behaviour change that touches a statement in `website/verify.py` fails the docs build until the statement is updated. That is the signal to update the matching guide here.
* When a known issue is fixed: update its check in `website/verify.py`, the Help page, `reference/known-issues.md`, and the status in `planning/issue-planner.md`.
* Decisions made in conversation belong in `planning/current-priorities.md` or `planning/history.md`.
