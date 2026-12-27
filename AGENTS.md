# AGENTS.md — guidance for AI coding agents (OpenCode, Copilot, Claude Code, etc.)

Read this file before running commands, editing code, or making changes in this repository.

## 1. Project purpose

**agent-launcher** — a standalone OpenCode agent launcher, extracted from the
Ren'Py photoreal VN converter so other projects (any language) can reuse it.
It provides model profiles (Ollama + NVIDIA), a rate-limiting NVIDIA proxy, a
conversation-context monitor, and a language-agnostic interface: the `agent`
CLI and a local HTTP API (`agent serve`).

## 2. Environment & package management

- **Python 3.14+** (see `.python-version`)
- Dependency/version management: **mise** + **uv**
- Install dependencies: `uv sync`
- Add new packages: prefer `uv add <package>` over editing `pyproject.toml` by hand, then regenerate `uv.lock` with `uv lock`
- The import package is `agent` under `src/agent/`; the distribution is `agent-launcher`; the console script is `agent`
- Run the CLI: `python -m agent <profile>` or `uv run agent <profile>`
- mise task shortcuts: `mise run agent <profile>`, `mise run serve`, `mise run stop-proxy`, `mise run test`, `mise run check`
- Prefer running project tasks through `mise run <task>` rather than invoking the underlying commands directly

Do **not** hardcode Python versions or paths; respect `.python-version` and mise tool definitions.

## 3. Before running any command

| Check | Details |
|-------|---------|
| Ollama | Ollama profiles need Ollama running locally (`ollama list` to verify). Build/pull models from `src/agent/Modelfiles/` if needed. |
| NVIDIA API key | NVIDIA profiles require `NVIDIA_API_KEY`. Set it via `mise.local.toml` (gitignored) or environment variable. **Never commit real keys.** |
| `opencode.json` | Written/updated by the CLI and the HTTP API in whatever project directory is targeted. It is project config for OpenCode — do not treat it as static source. |
| Working directory | Run package commands from the repo root so `src/agent` resolves as a top-level package. |
| Port 8000 / 8100 | The NVIDIA proxy listens on 8000; the HTTP API on 8100. Both are loopback-only by design. |

## 4. Repository layout (key paths)

```
.
├── AGENTS.md              # this file
├── README.md              # full usage + HTTP API + cross-language integration docs
├── CONTRIBUTING.md
├── pyproject.toml         # distribution agent-launcher; module: agent; script: agent
├── uv.lock
├── mise.toml              # mise tools + tasks (agent, serve, stop-proxy, test, check)
├── .python-version        # Python 3.14
├── .githooks/pre-commit   # blocks commits on main/master/develop (core.hooksPath set)
├── .github/workflows/ci.yml
├── src/
│   └── agent/             # the package
│       ├── __init__.py    # exports load_profile/load_profiles, __version__
│       ├── __main__.py    # python -m agent
│       ├── cli.py         # `agent` command
│       ├── server.py      # FastAPI HTTP API (`agent serve`)
│       ├── proxy.py       # NVIDIA proxy lifecycle primitives
│       ├── opencode_config.py  # opencode.json writer
│       ├── config.py      # profile loading/validation
│       ├── config.json    # model profiles
│       ├── constants.py   # ports, paths, timeouts
│       ├── monitor.py     # conversation-context backup monitor
│       ├── nvidia_proxy.py     # the rate-limiting reverse proxy itself
│       ├── ui.py          # console presentation helpers
│       └── Modelfiles/    # Ollama Modelfiles (num_ctx must match config.json)
└── tests/                 # pytest suite (pythonpath = src)
```

## 5. Coding conventions & rules

### Authorization (read first)

- **Every git operation requires separate explicit approval.** Commit, push, branch creation, merge, pull request opening, and file deletion each need their own explicit request. No git operation is assumed approved from a prior conversation or command.
- **Session-scoped authorization only.** Permission to commit or push for one specific command applies only to that command.
- **Present-before-acting.** For any version control operation, the agent states exactly what it will do and waits for a yes/no before running any git command.

### What agents must NOT do

- Do not commit, push, create branches, delete files, open pull requests, or merge without being explicitly asked for that specific operation.
- Do not perform cleanup (removing, renaming, or deleting files) without explicit user approval.
- Do not commit directly to `main`. All changes must be made on a dedicated feature branch (e.g. `feature/your-change-name`). The pre-commit hook at `.githooks/pre-commit` blocks `main`/`master`/`develop` (active via `git config core.hooksPath .githooks`).
- **No force-push on shared branches.**
- **Never commit secrets.** `mise.local.toml` / `.env` are gitignored and may hold `NVIDIA_API_KEY` — never add real keys to tracked files.
- **Respect the NVIDIA proxy rate limit.** The proxy (`nvidia_proxy.py`) enforces ~36 RPM to stay under NVIDIA's 40 RPM quota. Do not bypass or raise the rate limit without a reason.
- **Keep the HTTP API loopback-only.** `server.py` can write files and spawn processes; never change the default bind address away from `127.0.0.1` or add auth-free remote exposure.
- **Clean up temporary files.** Remove test artifacts and debug output before finishing.
- **Show full console output.** Do not truncate command or tool output unless the user specifically asks for it.
- **One logical change per commit.**
- **Run ruff + mypy before every commit.** `uv run ruff` and `uv run mypy src/` must pass with zero issues before any commit is created.
- Match `PARAMETER num_ctx` in Ollama Modelfiles to the `context_limit` in the corresponding `config.json` profile entry.
- **Keep the CLI and HTTP API in feature parity.** New agent features should be reachable from both `cli.py` and `server.py`, with shared mechanics in `proxy.py` / `opencode_config.py` (presentation stays in the callers).

## 6. Safety / legal

- The launcher itself processes no game assets; downstream consumers of the
  original converter must only process Ren'Py games they own or have rights to
  modify, and keep converted outputs local.

## 7. When in doubt

- Check `README.md` for the CLI, HTTP API reference, and cross-language examples.
- Conventional Branch naming for feature branches; Conventional Commits for messages.

## Done means

- `uv run pytest` passes, `uv run ruff check` passes with zero errors, and `uv run mypy src/` passes with zero issues — the required checks before any pull request.
