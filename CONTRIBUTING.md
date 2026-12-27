# Contributing

Thanks for helping improve agent-launcher.

## Workflow

1. **Branch from `main`** using Conventional Branch naming:
   - `feature/<change>` for new functionality
   - `bugfix/<change>` for fixes
   - `chore/<change>` for maintenance
2. **One logical change per pull request.** Do not bundle unrelated fixes.
3. **Never commit directly to `main`** (blocked by `.githooks/pre-commit`; set
   up with `git config core.hooksPath .githooks` if hooks are not firing).
4. Commit messages follow **Conventional Commits**
   (`feat:`, `fix:`, `docs:`, `refactor:`, `chore:`, ...).

## Required checks before every commit / PR

```bash
uv run pytest        # test suite
uv run ruff check    # lint, zero errors
uv run mypy src/     # type check, zero issues
```

Or run all three at once: `mise run check`.

CI runs the same gates on every pull request.

## Design rules

- Keep CLI and HTTP API in feature parity; shared mechanics belong in
  `proxy.py` / `opencode_config.py`, presentation in the callers.
- Never weaken the NVIDIA proxy rate limit or expose the HTTP API beyond
  loopback.
- Keep `PARAMETER num_ctx` in Modelfiles in sync with `context_limit` in
  `config.json`.
- Never commit `mise.local.toml`, `.env`, or real `NVIDIA_API_KEY` values.
