"""Command-line launcher for OpenCode model profiles (typer + rich).

Actions:
- ``agent <profile>``            launch OpenCode (interactive picker if omitted)
- ``agent list-profiles``        list the configured model profiles
- ``agent speak --tts P ...``    synthesize text/transcript to a WAV with a TTS profile
- ``agent stop-proxy``           stop the running NVIDIA rate-limit proxy
- ``agent serve``                start the local HTTP API for other projects

The profile-to-``opencode.json`` logic (``opencode_config``) and the proxy
lifecycle (``proxy``) live in dedicated modules so the HTTP API shares them.
"""

from __future__ import annotations

import ctypes
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import typer

from .config import ConfigError, Profile, load_profile, load_profiles
from .constants import (
    PROXY_HOST,
    PROXY_PORT,
    PROXY_START_TIMEOUT_SECONDS,
    SERVER_DEFAULT_HOST,
    SERVER_DEFAULT_PORT,
)
from .monitor import ConversationMonitor
from .opencode_config import model_selector, write_project_config
from .proxy import (
    port_in_use,
    proxy_is_healthy,
    proxy_log_path,
    request_proxy_stop,
    start_proxy,
    wait_for_proxy,
)
from .tts import TTSError, synthesize
from .ui import (
    Choice,
    Separator,
    create_app,
    error,
    info,
    kv,
    note,
    print_table,
    rule,
    select,
    step,
    success,
    warning,
)

logger = logging.getLogger(__name__)

# How often (seconds) the launcher checks on OpenCode. Waiting in short slices
# keeps Ctrl+C responsive while a full-screen TUI is running.
CHILD_POLL_INTERVAL_SECONDS = 0.25
# How long OpenCode gets to exit on its own after Ctrl+C before it is stopped.
CHILD_SHUTDOWN_GRACE_SECONDS = 5.0
CHILD_KILL_TIMEOUT_SECONDS = 5.0
# (DWORD) -10, the STD_INPUT_HANDLE pseudo-handle.
STD_INPUT_HANDLE = 0xFFFFFFF6

app = create_app(
    "Launch OpenCode with a configured model profile and back up its conversation."
)


# --------------------------------------------------------------------------- #
# Proxy lifecycle (presentation around agent.proxy)                           #
# --------------------------------------------------------------------------- #


def _stop_proxy() -> int:
    """Stop a running NVIDIA proxy by PID."""
    rule("Stop Proxy")
    outcome = request_proxy_stop()
    match outcome.status:
        case "stopped":
            success(f"Stopped the NVIDIA proxy (pid {outcome.pid}).")
            return 0
        case "not-running":
            info("No NVIDIA proxy is running.")
            return 0
        case "port-blocked":
            warning(
                f"Port {PROXY_PORT} is in use, but no NVIDIA proxy answered the "
                f"health check. Close the process using it (an old proxy from an "
                f"earlier version may still be running)."
            )
            return 1
        case "invalid-pid":
            error("The running NVIDIA proxy did not report a valid PID.")
            return 1
        case "stop-failed":
            assert outcome.pid is not None
            error(
                f"Could not stop the NVIDIA proxy (pid {outcome.pid}): "
                "the stop signal failed."
            )
            return 1
        case "stop-timeout":
            assert outcome.pid is not None
            warning(
                f"Sent a stop signal to pid {outcome.pid}, but the proxy is "
                "still responding."
            )
            return 1
        case _:  # pragma: no cover - exhaustive match keeps mypy happy
            error(f"Unexpected proxy stop result: {outcome.status}")
            return 1


def _run_with_nvidia_proxy(profile: Profile) -> int:
    """Start or reuse the rate-limit proxy, then launch OpenCode through it."""
    proxy_process: subprocess.Popen[bytes] | None = None

    if proxy_is_healthy():
        info(f"Reusing existing NVIDIA proxy on http://{PROXY_HOST}:{PROXY_PORT}...")
    else:
        if port_in_use():
            error(
                f"Port {PROXY_PORT} is already in use, but it is not a healthy "
                f"NVIDIA proxy. Close the process using it, then retry."
            )
            return 1

        info(
            f"Starting local NVIDIA rate-limit proxy on http://{PROXY_HOST}:{PROXY_PORT}..."
        )
        try:
            proxy_process = start_proxy()
        except OSError as exc:
            error(f"Could not start the NVIDIA proxy: {exc}")
            return 1

        if not wait_for_proxy() and not proxy_is_healthy():
            if proxy_process.poll() is None:
                proxy_process.terminate()
            error(
                f"Local NVIDIA proxy failed to become healthy within "
                f"{PROXY_START_TIMEOUT_SECONDS:.0f} seconds. See "
                f"{proxy_log_path()} for details."
            )
            return 1
        # Another launcher won the race to bind the port; reuse its proxy.

        if proxy_process.poll() is None:
            # The proxy intentionally outlives this launcher. Clearing the
            # return code detaches it from this Popen handle so Python does not
            # warn about a subprocess that is still running at shutdown.
            proxy_process.returncode = 0

    try:
        info(f"Launching OpenCode [{profile.key}] -> {model_selector(profile)}...")
        return _run_command(["opencode"])
    finally:
        note(
            f"NVIDIA proxy left running at http://{PROXY_HOST}:{PROXY_PORT} for reuse "
            f"(stop it with `agent stop-proxy` or `python -m agent stop-proxy`)."
        )


def _run_with_ollama(profile: Profile) -> int:
    """Launch OpenCode with the Ollama-backed profile."""
    info(
        f"Launching OpenCode via Ollama [{profile.key}] -> {model_selector(profile)}..."
    )
    return _run_command(["opencode"])


def _print_profiles() -> int:
    try:
        profiles = load_profiles()
    except ConfigError as exc:
        error(str(exc))
        return 1

    rows: list[list[str]] = []
    for key in sorted(profiles):
        profile = profiles[key]
        if profile.kind == "tts":
            voice_detail = profile.voice or ""
            if profile.lang:
                voice_detail = (
                    f"{voice_detail} ({profile.lang})" if voice_detail else profile.lang
                )
            rows.append(
                [
                    key,
                    profile.kind,
                    profile.provider,
                    profile.model_name,
                    "-",
                    voice_detail,
                ]
            )
        else:
            rows.append(
                [
                    key,
                    profile.kind,
                    profile.provider,
                    profile.model_name,
                    f"{profile.context_limit:,}",
                    "",
                ]
            )
    print_table(
        "Available model profiles",
        ["Key", "Kind", "Provider", "Model", "Context limit", "Voice (lang)"],
        rows,
    )
    return 0


def _speak(
    tts_profile: str | None,
    text: str | None,
    input_path: str | None,
    output_path: str | None,
    voice: str | None,
    speed: float | None,
    lang: str | None,
) -> int:
    """Synthesize text or a transcript file to a WAV using a TTS profile."""
    if not tts_profile:
        error("--tts <profile> is required for the 'speak' action.")
        return 1
    if not output_path:
        error("--out <path> is required for the 'speak' action.")
        return 1
    if text is not None and input_path is not None:
        error("Pass only one of --text or --in.")
        return 1

    if text is None:
        if input_path is not None:
            try:
                text = Path(input_path).expanduser().read_text(encoding="utf-8-sig")
            except (OSError, UnicodeError) as exc:
                error(f"Could not read {input_path!r}: {exc}")
                return 1
        else:
            if sys.stdin.isatty():
                error("Provide text with --text, --in FILE, or pipe it on stdin.")
                return 1
            text = sys.stdin.read()

    if not text.strip():
        error("No text to speak.")
        return 1

    try:
        profile = load_profile(tts_profile)
    except ConfigError as exc:
        error(str(exc))
        return 1
    if profile.kind != "tts":
        error(
            f"Profile {tts_profile!r} is not a TTS profile "
            f"(its kind is {profile.kind!r})."
        )
        return 1

    try:
        written = synthesize(
            profile, text, output_path, voice=voice, speed=speed, lang=lang
        )
    except (TTSError, OSError) as exc:
        error(str(exc))
        return 1

    success(
        f"Wrote speech to {written} ({written.stat().st_size:,} bytes) "
        f"using [{profile.key}]."
    )
    return 0


# --------------------------------------------------------------------------- #
# Console restoration around the OpenCode TUI                                 #
# --------------------------------------------------------------------------- #


def _console_api() -> tuple[Any, Any] | None:
    """Return ``(kernel32, ctypes.wintypes)`` for console calls on Windows."""
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes
    except ImportError:  # pragma: no cover - wintypes ships with CPython
        return None

    windll = getattr(ctypes, "windll", None)
    if windll is None:  # pragma: no cover - only reachable off Windows
        return None

    kernel32 = windll.kernel32
    kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetConsoleMode.restype = wintypes.BOOL
    kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetConsoleMode.restype = wintypes.BOOL
    return kernel32, wintypes


def _console_input_mode() -> int | None:
    """Return the console input mode, or ``None`` when stdin is not a console."""
    api = _console_api()
    if api is None:
        return None
    kernel32, wintypes = api
    handle = kernel32.GetStdHandle(wintypes.DWORD(STD_INPUT_HANDLE))
    mode = wintypes.DWORD()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return None
    return int(mode.value)


def _restore_console_input_mode(mode: int | None) -> None:
    """Restore a console input mode captured before OpenCode was launched.

    OpenCode's TUI switches the console to raw input, which also turns off
    ``ENABLE_PROCESSED_INPUT``: Ctrl+C stops producing a console control event
    and becomes a plain byte. If the TUI dies without undoing that (crash,
    forced kill), the shell left behind looks frozen -- no echo, and Ctrl+C is
    ignored. Restoring the saved mode makes the terminal usable again.
    """
    if mode is None:
        return
    api = _console_api()
    if api is None:
        return
    kernel32, wintypes = api
    handle = kernel32.GetStdHandle(wintypes.DWORD(STD_INPUT_HANDLE))
    kernel32.SetConsoleMode(handle, wintypes.DWORD(mode))


def _poll_child(process: subprocess.Popen[bytes], timeout: float) -> int | None:
    """Wait up to ``timeout`` seconds for the child, polling in short slices."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = max(deadline - time.monotonic(), 0.0)
        try:
            return process.wait(timeout=min(CHILD_POLL_INTERVAL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                return None


def _terminate_process_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop the child and every process it spawned.

    ``opencode`` on Windows is a small launcher shim that starts the real TUI as
    a child, so killing only ``process`` can orphan the TUI in raw console mode.
    """
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except OSError:
            process.kill()
    else:
        process.terminate()
    try:
        process.wait(timeout=CHILD_KILL_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _wait_for_child(process: subprocess.Popen[bytes]) -> int:
    """Wait for the child while keeping Ctrl+C responsive.

    ``subprocess.run`` waits through ``Popen.wait()``, which blocks in
    ``WaitForSingleObject(INFINITE)`` on Windows. A pending Ctrl+C is then only
    delivered once the child exits, so a full-screen TUI that ignores Ctrl+C
    leaves the launcher stuck and the terminal in raw mode. Polling in short
    slices lets ``KeyboardInterrupt`` be raised while the child still runs.
    """
    try:
        while True:
            code = _poll_child(process, CHILD_POLL_INTERVAL_SECONDS)
            if code is not None:
                return code
    except KeyboardInterrupt:
        pass

    if process.poll() is not None:
        raise KeyboardInterrupt

    warning(
        "Ctrl+C received; waiting for OpenCode to exit "
        "(press Ctrl+C again to force quit)..."
    )
    try:
        code = _poll_child(process, CHILD_SHUTDOWN_GRACE_SECONDS)
    except KeyboardInterrupt:
        code = None

    if code is None:
        warning("OpenCode did not exit; stopping it.")
        _terminate_process_tree(process)
    raise KeyboardInterrupt


def _install_interrupt_handlers() -> None:
    """Make Ctrl+Break abort the launcher even while a TUI owns the console.

    OpenCode turns off ``ENABLE_PROCESSED_INPUT``, so Ctrl+C reaches the TUI as
    a byte and never becomes a console control event for the launcher.
    Ctrl+Break is always delivered, which gives the launcher a way out of a
    wedged TUI.
    """
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is None:  # pragma: no cover - SIGBREAK is Windows-only
        return
    signal.signal(sigbreak, signal.default_int_handler)


def _run_command(command: Sequence[str]) -> int:
    """Run OpenCode in the foreground, restoring the console on the way out."""
    console_mode = _console_input_mode()
    try:
        process = subprocess.Popen(list(command))
    except OSError as exc:
        error(f"Could not run {command[0]!r}: {exc}")
        return 1

    try:
        return _wait_for_child(process)
    finally:
        _restore_console_input_mode(console_mode)


# --------------------------------------------------------------------------- #
# Typer command                                                               #
# --------------------------------------------------------------------------- #


@app.command()
def run(
    profile: str | None = typer.Argument(
        None,
        help=(
            "Model profile key from config.json (for example nvidia-glm or "
            "qwen-3-vl-32k), or an action: speak / stop-proxy / "
            "list-profiles / serve."
        ),
    ),
    list_profiles: bool = typer.Option(
        False, "--list-profiles", help="List the available profiles and exit."
    ),
    stop_proxy: bool = typer.Option(
        False, "--stop-proxy", help="Stop the running NVIDIA proxy and exit."
    ),
    serve_host: str = typer.Option(
        SERVER_DEFAULT_HOST,
        "--host",
        help="HTTP API bind address (used with the 'serve' action).",
    ),
    serve_port: int = typer.Option(
        SERVER_DEFAULT_PORT,
        "--port",
        help="HTTP API port (used with the 'serve' action).",
    ),
    tts_profile: str | None = typer.Option(
        None,
        "--tts",
        help="TTS profile key from config.json (used with the 'speak' action).",
    ),
    text: str | None = typer.Option(
        None, "--text", help="Text to speak (used with the 'speak' action)."
    ),
    input_path: str | None = typer.Option(
        None,
        "--in",
        "--input",
        help="Read the text/transcript to speak from a UTF-8 file ('speak' action).",
    ),
    output_path: str | None = typer.Option(
        None,
        "--out",
        help="Write the generated WAV audio to this path ('speak' action).",
    ),
    voice: str | None = typer.Option(
        None,
        "--voice",
        help="Override the TTS profile's voice (works for any language).",
    ),
    speed: float | None = typer.Option(
        None, "--speed", help="Override the TTS speaking speed (default 1.0)."
    ),
    lang: str | None = typer.Option(
        None,
        "--lang",
        help=(
            "Override the TTS language tag, e.g. en-us, fr, ja "
            "(for newer languages/voices the prefix can't infer)."
        ),
    ),
) -> None:
    """Launch OpenCode with a model profile, or run an action.

    With no profile, an interactive picker is shown. The ``speak``,
    ``stop-proxy``, ``list-profiles``, and ``serve`` actions are positional,
    and ``stop-proxy`` / ``list-profiles`` also work as flags, so
    ``mise run agent stop-proxy`` and ``python -m agent --stop-proxy`` both
    work.
    """
    if list_profiles or profile == "list-profiles":
        raise typer.Exit(_print_profiles())
    if stop_proxy or profile == "stop-proxy":
        raise typer.Exit(_stop_proxy())
    if profile == "speak":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        raise typer.Exit(
            _speak(
                tts_profile=tts_profile,
                text=text,
                input_path=input_path,
                output_path=output_path,
                voice=voice,
                speed=speed,
                lang=lang,
            )
        )
    if profile == "serve":
        from .server import run as run_server

        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        rule("Agent launcher HTTP API")
        info(f"Serving on http://{serve_host}:{serve_port} (Ctrl+C to stop).")
        info(
            "The API can write project configs and launch processes; keep it "
            "bound to loopback and do not expose it to other machines."
        )
        try:
            run_server(host=serve_host, port=serve_port)
        except KeyboardInterrupt:
            info("HTTP API stopped.")
        raise typer.Exit(0)

    rule("Agent launcher")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    if not profile:
        # No profile given: interactively pick one from the available list.
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            error(
                "No model profile was provided, and this terminal does not support "
                "interactive prompts. Pass a profile key, for example: "
                "`python -m agent qwen-3-vl-32k`."
            )
            raise typer.Exit(1)

        try:
            all_profiles = load_profiles()
        except ConfigError as exc:
            error(str(exc))
            raise typer.Exit(1)

        # TTS profiles are used with ``agent speak``, not OpenCode launches.
        profiles = {
            key: prof for key, prof in all_profiles.items() if prof.kind == "chat"
        }
        if not profiles:
            error("No chat model profiles are defined in config.json.")
            raise typer.Exit(1)

        # Build grouped, metadata-rich choices for the profile picker.
        provider_order = {"ollama": 0, "nvidia": 1}
        sorted_keys = sorted(
            profiles,
            key=lambda k: (provider_order.get(profiles[k].provider, 99), k),
        )
        choices: list[str | Choice] = []
        current_provider = None
        for key in sorted_keys:
            prof = profiles[key]
            if prof.provider != current_provider:
                current_provider = prof.provider
                choices.append(Separator(f"--- {current_provider.upper()} ---"))
            # Format context limit (e.g. 131072 -> 128k, 1048576 -> 1M)
            ctx_limit = prof.context_limit
            if ctx_limit >= 1_000_000:
                ctx_str = f"{ctx_limit // 1_000_000}M ctx"
            elif ctx_limit >= 1_000:
                ctx_str = f"{ctx_limit // 1_000}k ctx"
            else:
                ctx_str = f"{ctx_limit} ctx"
            vision = "Vision" if "vl" in prof.model_name.lower() else "Text"
            choices.append(
                Choice(
                    title=f"{key}  [{vision} | {ctx_str}]",
                    value=key,
                )
            )

        selected = select(
            "Choose a model profile",
            choices=choices,
            default=min(profiles),
            use_shortcuts=True,
        )
        if selected is None:
            info("No model profile was selected. Cancelled.")
            raise typer.Exit(1)
        assert selected is not None
        profile = selected
        kv("Profile", profile)

    try:
        profile_obj = load_profile(profile)
    except ConfigError as exc:
        error(str(exc))
        raise typer.Exit(1)

    if profile_obj.kind != "chat":
        error(
            f"Profile {profile_obj.key!r} is a TTS profile; use "
            f"`agent speak --tts {profile_obj.key} --text ... --out ...` instead."
        )
        raise typer.Exit(1)

    if profile_obj.provider == "nvidia" and not os.environ.get("NVIDIA_API_KEY"):
        error("NVIDIA_API_KEY environment variable is not set.")
        raise typer.Exit(1)

    try:
        config_path = write_project_config(profile_obj)
    except (OSError, ConfigError) as exc:
        error(f"Could not update project config: {exc}")
        raise typer.Exit(1)
    info(f"Updated the project config with the selected model: {config_path}")

    step("1", f"Launching OpenCode with profile [{profile_obj.key}]")

    monitor = ConversationMonitor(
        profile_key=profile_obj.key,
        model_name=profile_obj.model_name,
        context_limit=profile_obj.context_limit,
    )
    monitor.start()

    try:
        _install_interrupt_handlers()
        if profile_obj.provider == "nvidia":
            code = _run_with_nvidia_proxy(profile_obj)
        else:
            code = _run_with_ollama(profile_obj)
    except KeyboardInterrupt:
        info("Session interrupted. Goodbye.")
        raise typer.Exit(130)
    finally:
        monitor.stop()
    raise typer.Exit(code)


def main() -> int:
    """Console-script entry point (``agent``)."""
    return cast(int, app())
