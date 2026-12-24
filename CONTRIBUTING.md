# Contributing to ServEasy

Thanks for taking the time to contribute.

## Getting Started

```bash
git clone https://github.com/AK11105/ServEasy.git
cd ServEasy
uv sync --extra dev --extra cli --extra torch --extra onnx --extra safetensors --extra frameworks
```

## Workflow

1. Fork the repo and create a branch from `main`
2. Make your changes
3. Run the test suite: `uv run pytest`
4. Ensure coverage stays ≥ 70% (reported by the same command)
5. Open a pull request against `main`

## What to Work On

Check the [issue tracker](https://github.com/AK11105/ServEasy/issues) for open issues. Issues labeled `good first issue` are a good starting point.

## Architecture Rules

These invariants must be preserved:

- No upward imports — dependency direction is `domain → services → adapters`
- No HTTP imports outside `serveasy/adapters/`
- No storage SDK imports outside `serveasy/infra/`
- Every new inference path must create a `Job` record

See [How it works](https://ak11105.github.io/ServEasy/how-it-works.html) for full details.

## Adding a Model

See [Serve a model](https://ak11105.github.io/ServEasy/serve-a-model.html).

## Adding an Execution Backend

1. Subclass `BaseExecutor` in `serveasy/execution/`
2. Implement `submit()` and `submit_background()`
3. Register in `serveasy/adapters/http/deps.py`
4. Add the policy value to `serveasy/config/execution.py`

## Documentation

The docs site lives in `website/` (Astro and GSAP; page content in `website/content/pages/`, animated diagrams in `website/src/scenes/`). It needs Node 20+. Build and check it with:

```bash
uv sync --extra cli --extra frameworks --extra docs
uv run python website/build.py
```

The build runs `website/verify.py`, which checks each documented behaviour against the code, and fails if one no longer holds. It writes a report to `website/PROOF.md`. For a live preview run `npm install && npm run dev` inside `website/`, then open the address it prints under `/ServEasy/`.

## Commit Style

Use conventional commits: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`.

## Code of Conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md). Please read it before contributing.
