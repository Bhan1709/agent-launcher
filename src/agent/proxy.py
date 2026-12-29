"""Lifecycle helpers for the local NVIDIA rate-limit proxy.

The CLI and the HTTP API server both start, reuse, and stop the proxy, so the
mechanics live here without console presentation. Presentation and exit codes
remain the responsibility of the callers.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import httpx

from .constants import (
    PROXY_CHILD_ENV,
    PROXY_HEALTH_PATH,
    PROXY_HOST,
    PROXY_LOG_FILENAME,
    PROXY_MODULE,
    PROXY_POLL_INTERVAL_SECONDS,
    PROXY_PORT,
    PROXY_SERVICE_NAME,
    PROXY_START_TIMEOUT_SECONDS,
)


def proxy_health() -> dict[str, Any] | None:
    """Return the running proxy's health payload, or ``None`` if it is absent."""
    url = f"http://{PROXY_HOST}:{PROXY_PORT}{PROXY_HEALTH_PATH}"
    try:
        response = httpx.get(url, timeout=1.0, trust_env=False)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return None

    if not isinstance(payload, dict):
        return None
    if payload.get("service") != PROXY_SERVICE_NAME:
        return None
    return payload


def proxy_is_healthy() -> bool:
    """Return whether a healthy NVIDIA proxy is already listening."""
    return proxy_health() is not None


def proxy_log_path() -> Path:
    """Return the temp log file used by the proxy process."""
    return Path(tempfile.gettempdir()) / PROXY_LOG_FILENAME


def port_in_use() -> bool:
    """Return whether something is listening on the proxy port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((PROXY_HOST, PROXY_PORT)) == 0


def wait_for_proxy(
    timeout: float = PROXY_START_TIMEOUT_SECONDS,
    interval: float = PROXY_POLL_INTERVAL_SECONDS,
) -> bool:
    """Wait until the local NVIDIA proxy reports healthy."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proxy_is_healthy():
            return True
        time.sleep(interval)
    return False


def _proxy_popen_kwargs() -> dict[str, Any]:
    """Return platform flags that let the proxy outlive this process."""
    if os.name == "nt":
        # The venv's python.exe is a GUI-subsystem redirector, so launching it
        # with DETACHED_PROCESS makes the real interpreter allocate a visible
        # console window. CREATE_NO_WINDOW keeps it headless instead.
        # getattr keeps this type-checkable on non-Windows platforms where
        # these flags do not exist; the branch only runs on Windows.
        return {
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        }
    return {"start_new_session": True}


def _proxy_command_and_env() -> tuple[list[str], dict[str, str]]:
    """Return the command and environment for spawning the proxy child."""
    env = os.environ.copy()
    if getattr(sys, "frozen", False):
        # A PyInstaller executable cannot run ``-m agent.nvidia_proxy``; it
        # re-runs itself and dispatches on the marker in its entry point.
        env[PROXY_CHILD_ENV] = "1"
        return [sys.executable], env
    return [sys.executable, "-m", PROXY_MODULE], env


def start_proxy() -> subprocess.Popen[bytes]:
    """Start a detached proxy process, logging its output to a temp file."""
    command, env = _proxy_command_and_env()
    log_path = proxy_log_path()
    with log_path.open("ab") as log_file:
        return cast(
            subprocess.Popen[bytes],
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=env,
                **_proxy_popen_kwargs(),
            ),
        )


@dataclass(frozen=True, slots=True)
class ProxyStopOutcome:
    """Result of a proxy stop request."""

    status: Literal[
        "stopped",
        "not-running",
        "port-blocked",
        "invalid-pid",
        "stop-failed",
        "stop-timeout",
    ]
    pid: int | None = None


def request_proxy_stop(
    timeout: float = PROXY_START_TIMEOUT_SECONDS,
    interval: float = PROXY_POLL_INTERVAL_SECONDS,
) -> ProxyStopOutcome:
    """Stop a running NVIDIA proxy by PID and wait for it to disappear.

    ``stopped`` means the proxy is gone, ``not-running`` means there was
    nothing to stop, ``port-blocked`` means the port is held by something that
    is not a healthy NVIDIA proxy, and ``stop-timeout``/``stop-failed``/
    ``invalid-pid`` report failures while a (possibly unhealthy) proxy was
    running.
    """
    payload = proxy_health()
    if payload is None:
        if port_in_use():
            return ProxyStopOutcome("port-blocked")
        return ProxyStopOutcome("not-running")

    pid = payload.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return ProxyStopOutcome("invalid-pid")

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return ProxyStopOutcome("stop-failed", pid=pid)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proxy_health() is None:
            return ProxyStopOutcome("stopped", pid=pid)
        time.sleep(interval)

    return ProxyStopOutcome("stop-timeout", pid=pid)


def ensure_proxy_running() -> bool:
    """Start the proxy unless a healthy one is already listening.

    Returns whether a healthy NVIDIA proxy is listening afterwards. When the
    port is held by something that is not a healthy proxy, nothing is started
    and ``False`` is returned.
    """
    if proxy_is_healthy():
        return True
    if port_in_use():
        return False

    try:
        process = start_proxy()
    except OSError:
        return False

    if not wait_for_proxy() and not proxy_is_healthy():
        if process.poll() is None:
            process.terminate()
        return False

    if process.poll() is None:
        # Another launcher won the race to bind the port; reuse its proxy.
        # The proxy intentionally outlives this call. Clearing the return code
        # detaches it from this Popen handle so Python does not warn about a
        # subprocess that is still running at shutdown.
        process.returncode = 0
    return True
