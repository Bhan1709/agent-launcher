"""Local HTTP API for language-agnostic control of the agent launcher.

``agent serve`` starts this FastAPI application so projects written in any
language (Java, TypeScript, Go, ...) can drive the launcher over HTTP instead
of shelling out to the CLI.

Endpoints cover the full feature set: model profiles, the NVIDIA rate-limit
proxy lifecycle, writing ``opencode.json`` into any project directory,
launching OpenCode sessions (with the conversation monitor attached), and
text-to-speech synthesis from a transcript (``POST /speak``).

SECURITY: the API can write files and spawn processes. It binds to the
loopback interface by default and must not be exposed beyond the local
machine.
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import __version__, proxy
from .config import ConfigError, Profile, load_profile, load_profiles
from .constants import (
    SERVER_DEFAULT_HOST,
    SERVER_DEFAULT_PORT,
    SERVER_HOST_ENV,
    SERVER_PORT_ENV,
)
from .monitor import ConversationMonitor
from .opencode_config import write_project_config
from .tts import TTSError, synthesize

logger = logging.getLogger(__name__)

SERVICE_NAME = "agent-launcher"
DEFAULT_ALLOWED_ORIGINS = "*"

# Conversation monitors per launched session directory (resolved paths).
_monitors: dict[str, ConversationMonitor] = {}
# Keeps handles to launched OpenCode processes so Python does not warn about
# running subprocesses being garbage collected.
_launched: list[subprocess.Popen[bytes]] = []


# --------------------------------------------------------------------------- #
# Request / response models                                                   #
# --------------------------------------------------------------------------- #


class ProfileOut(BaseModel):
    """A model profile (chat or TTS)."""

    key: str
    kind: str
    provider: str
    model_name: str
    context_limit: int
    voice: str | None = None
    lang: str | None = None
    speed: float = 1.0
    base_url: str | None = None


class HealthResponse(BaseModel):
    """Service identity."""

    service: str
    version: str


class ProfilesResponse(BaseModel):
    """All configured model profiles."""

    profiles: list[ProfileOut]


class ProxyStatusResponse(BaseModel):
    """Whether the NVIDIA rate-limit proxy is running."""

    running: bool
    health: dict[str, object] | None = None
    port_in_use: bool


class ProxyStartResponse(BaseModel):
    """Result of a proxy start request."""

    running: bool
    log_path: str


class ProxyStopResponse(BaseModel):
    """Result of a proxy stop request."""

    status: str
    pid: int | None = None


class ProjectConfigRequest(BaseModel):
    """Write the profile's model settings into a project's ``opencode.json``."""

    profile: str
    directory: str | None = None


class ProjectConfigResponse(BaseModel):
    """Where the project config was written."""

    config_path: str
    directory: str
    model_selector: str


class LaunchRequest(BaseModel):
    """Launch an OpenCode session for a profile in a project directory."""

    profile: str
    directory: str | None = None
    monitor: bool = Field(
        default=True,
        description="Attach the conversation-context backup monitor.",
    )


class LaunchResponse(BaseModel):
    """Result of an OpenCode launch."""

    pid: int
    directory: str
    config_path: str
    model_selector: str
    proxy_running: bool


class MonitorStopRequest(BaseModel):
    """Stop the conversation monitor for a session directory."""

    directory: str


class MonitorStopResponse(BaseModel):
    """Whether a monitor was running and is now stopped."""

    stopped: bool


class SpeakRequest(BaseModel):
    """Synthesize speech from text or a text/transcript file."""

    profile: str
    output_path: str
    text: str | None = None
    input_path: str | None = None
    voice: str | None = None
    speed: float | None = None
    lang: str | None = None


class SpeakResponse(BaseModel):
    """Where the speech audio was written."""

    output_path: str
    bytes_written: int
    profile: str
    provider: str
    model_name: str


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _profile_out(profile: Profile) -> ProfileOut:
    return ProfileOut(
        key=profile.key,
        kind=profile.kind,
        provider=profile.provider,
        model_name=profile.model_name,
        context_limit=profile.context_limit,
        voice=profile.voice,
        lang=profile.lang,
        speed=profile.speed,
        base_url=profile.base_url,
    )


def _resolve_directory(directory: str | None) -> Path:
    """Resolve and validate a target project directory."""
    if directory is None:
        return Path.cwd()
    path = Path(directory).expanduser().resolve()
    if not path.is_dir():
        raise HTTPException(
            status_code=400,
            detail=f"Directory does not exist or is not a directory: {path}",
        )
    return path


def _load_profile_or_404(key: str) -> Profile:
    try:
        return load_profile(key)
    except ConfigError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _stop_monitor(directory: Path) -> bool:
    """Stop (and forget) the monitor for a directory. True if one was running."""
    monitor = _monitors.pop(str(directory), None)
    if monitor is None:
        return False
    monitor.stop()
    return True


def _spawn_opencode(directory: Path) -> subprocess.Popen[bytes]:
    """Spawn a detached OpenCode process in ``directory``."""
    try:
        if os.name == "nt":
            # A new console window hosts the TUI: the HTTP server itself has
            # no interactive console to attach it to.
            process = subprocess.Popen(
                ["opencode"],
                cwd=str(directory),
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            )
        else:
            process = subprocess.Popen(
                ["opencode"], cwd=str(directory), start_new_session=True
            )
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not launch opencode: {exc}"
        ) from exc
    _launched.append(process)
    return process


# --------------------------------------------------------------------------- #
# FastAPI application                                                         #
# --------------------------------------------------------------------------- #


def create_app() -> FastAPI:
    """Build the HTTP API application."""
    app = FastAPI(
        title="Agent Launcher API",
        description=(
            "Language-agnostic control of the OpenCode agent launcher: model "
            "profiles, NVIDIA rate-limit proxy, project config, and session "
            "launches. Local-only by design; do not expose beyond loopback."
        ),
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.environ.get("AGENT_SERVER_ALLOWED_ORIGINS", "*").split(","),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(service=SERVICE_NAME, version=__version__)

    @app.get("/profiles", response_model=ProfilesResponse)
    def get_profiles() -> ProfilesResponse:
        try:
            profiles = load_profiles()
        except ConfigError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return ProfilesResponse(
            profiles=[_profile_out(profiles[key]) for key in sorted(profiles)]
        )

    @app.get("/profiles/{key}", response_model=ProfileOut)
    def get_profile(key: str) -> ProfileOut:
        return _profile_out(_load_profile_or_404(key))

    @app.get("/proxy/status", response_model=ProxyStatusResponse)
    def proxy_status() -> ProxyStatusResponse:
        health_payload = proxy.proxy_health()
        return ProxyStatusResponse(
            running=health_payload is not None,
            health=health_payload,
            port_in_use=proxy.port_in_use(),
        )

    @app.post("/proxy/start", response_model=ProxyStartResponse)
    def proxy_start() -> ProxyStartResponse:
        running = proxy.ensure_proxy_running()
        if not running:
            raise HTTPException(
                status_code=503,
                detail=(
                    "The NVIDIA proxy did not become healthy. It may have failed "
                    f"to start (see {proxy.proxy_log_path()}) or port "
                    "8000 may be held by another process."
                ),
            )
        return ProxyStartResponse(
            running=True, log_path=str(proxy.proxy_log_path())
        )

    @app.post("/proxy/stop", response_model=ProxyStopResponse)
    def proxy_stop() -> ProxyStopResponse:
        outcome = proxy.request_proxy_stop()
        return ProxyStopResponse(status=outcome.status, pid=outcome.pid)

    @app.post("/project-config", response_model=ProjectConfigResponse)
    def write_config(request: ProjectConfigRequest) -> ProjectConfigResponse:
        profile = _load_profile_or_404(request.profile)
        directory = _resolve_directory(request.directory)
        try:
            path = write_project_config(profile, directory)
        except (OSError, ConfigError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ProjectConfigResponse(
            config_path=str(path),
            directory=str(directory),
            model_selector=f"{profile.provider}/{profile.model_name}",
        )

    @app.post("/launch", response_model=LaunchResponse)
    def launch(request: LaunchRequest) -> LaunchResponse:
        profile = _load_profile_or_404(request.profile)
        directory = _resolve_directory(request.directory)

        try:
            config_path = write_project_config(profile, directory)
        except (OSError, ConfigError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        proxy_running = True
        if profile.provider == "nvidia":
            proxy_running = proxy.ensure_proxy_running()
            if not proxy_running:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "The NVIDIA proxy did not become healthy; OpenCode was "
                        f"not launched. See {proxy.proxy_log_path()}."
                    ),
                )

        process = _spawn_opencode(directory)

        if request.monitor:
            _stop_monitor(directory)
            monitor = ConversationMonitor(
                profile_key=profile.key,
                model_name=profile.model_name,
                context_limit=profile.context_limit,
            )
            monitor.start()
            _monitors[str(directory)] = monitor

        return LaunchResponse(
            pid=process.pid,
            directory=str(directory),
            config_path=str(config_path),
            model_selector=f"{profile.provider}/{profile.model_name}",
            proxy_running=proxy_running,
        )

    @app.post("/monitor/stop", response_model=MonitorStopResponse)
    def monitor_stop(request: MonitorStopRequest) -> MonitorStopResponse:
        directory = Path(request.directory).expanduser().resolve()
        return MonitorStopResponse(stopped=_stop_monitor(directory))

    @app.post("/speak", response_model=SpeakResponse)
    def speak(request: SpeakRequest) -> SpeakResponse:
        profile = _load_profile_or_404(request.profile)
        if profile.kind != "tts":
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Profile {profile.key!r} is not a TTS profile "
                    f"(kind={profile.kind!r})."
                ),
            )
        if (request.text is None) == (request.input_path is None):
            raise HTTPException(
                status_code=400,
                detail="Provide exactly one of 'text' or 'input_path'.",
            )
        text = request.text
        if text is None:
            assert request.input_path is not None
            try:
                text = (
                    Path(request.input_path)
                    .expanduser()
                    .read_text(encoding="utf-8-sig")
                )
            except (OSError, UnicodeError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not read input_path: {exc}",
                ) from exc

        output_path = Path(request.output_path).expanduser().resolve()
        try:
            written = synthesize(
                profile,
                text,
                output_path,
                voice=request.voice,
                speed=request.speed,
                lang=request.lang,
            )
        except (TTSError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return SpeakResponse(
            output_path=str(written),
            bytes_written=written.stat().st_size,
            profile=profile.key,
            provider=profile.provider,
            model_name=profile.model_name,
        )

    return app


app = create_app()


def run(
    host: str | None = None,
    port: int | None = None,
    log_level: str = "info",
) -> None:
    """Run the HTTP API with Uvicorn (blocking).

    ``host``/``port`` fall back to the AGENT_SERVER_HOST / AGENT_SERVER_PORT
    environment variables, then to 127.0.0.1:8100.
    """
    resolved_host = host or os.environ.get(SERVER_HOST_ENV, SERVER_DEFAULT_HOST)
    resolved_port = port or int(
        os.environ.get(SERVER_PORT_ENV, str(SERVER_DEFAULT_PORT))
    )
    uvicorn.run(app, host=resolved_host, port=resolved_port, log_level=log_level)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    run()
