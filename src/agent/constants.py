"""Shared constants for the agent subpackage."""

from __future__ import annotations

from typing import Final

PROXY_HOST: Final = "127.0.0.1"
PROXY_PORT: Final = 8000
PROXY_MODULE: Final = f"{__package__}.nvidia_proxy"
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
