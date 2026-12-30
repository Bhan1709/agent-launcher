"""Shared constants for the agent subpackage."""

from __future__ import annotations

from typing import Final

PROXY_HOST: Final = "127.0.0.1"
PROXY_PORT: Final = 8000
PROXY_MODULE: Final = f"{__package__}.nvidia_proxy"
# Set on the child process when a frozen standalone executable re-spawns
# itself to run the NVIDIA proxy instead of `python -m agent.nvidia_proxy`.
PROXY_CHILD_ENV: Final = "AGENT_LAUNCHER_PROXY_CHILD"
PROXY_START_TIMEOUT_SECONDS: Final = 10.0
PROXY_POLL_INTERVAL_SECONDS: Final = 0.2
PROXY_HEALTH_PATH: Final = "/_nvidia_proxy/health"
PROXY_SERVICE_NAME: Final = "nvidia-proxy"
PROXY_LOG_FILENAME: Final = "opencode-nvidia-proxy.log"

# Local HTTP API (``agent serve``). Port 8100 keeps the control API clear of
# the NVIDIA proxy on 8000. Both host and port can be overridden per call and
# via the AGENT_SERVER_HOST / AGENT_SERVER_PORT environment variables.
SERVER_DEFAULT_HOST: Final = "127.0.0.1"
SERVER_DEFAULT_PORT: Final = 8100
SERVER_HOST_ENV: Final = "AGENT_SERVER_HOST"
SERVER_PORT_ENV: Final = "AGENT_SERVER_PORT"

# Text-to-speech (``agent speak`` / ``POST /speak``).
# Local Kokoro model files (downloaded once) live in a per-user cache directory
# unless overridden by profile fields or the environment variables below.
KOKORO_MODEL_FILENAME: Final = "kokoro-v1.0.onnx"
KOKORO_VOICES_FILENAME: Final = "voices-v1.0.bin"
KOKORO_MODEL_PATH_ENV: Final = "KOKORO_MODEL_PATH"
KOKORO_VOICES_PATH_ENV: Final = "KOKORO_VOICES_PATH"
# Optional ONNX Runtime execution provider override for local Kokoro TTS, e.g.
# ONNX_PROVIDER=CPUExecutionProvider (comma-separated provider names allowed).
KOKORO_PROVIDER_ENV: Final = "ONNX_PROVIDER"
KOKORO_DOWNLOAD_URLS: Final = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx",
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
)
# Maximum characters sent per ``/v1/audio/speech`` request. Kept below the
# strictest known limit (Ollama speech: 4096 characters) so long transcripts
# work with every OpenAI-compatible speech server; chunks are concatenated.
SPEECH_API_CHUNK_CHARS: Final = 4000
SPEECH_API_TIMEOUT_SECONDS: Final = 300.0
