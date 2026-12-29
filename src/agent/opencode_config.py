"""Writing of the OpenCode project config (``opencode.json``).

Extracted from the CLI so the HTTP API (and any other consumer) can point the
same profile-to-config logic at an arbitrary project directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from .config import ConfigError, Profile
from .constants import PROXY_HOST, PROXY_PORT

PROJECT_CONFIG_SCHEMA: Final = "https://opencode.ai/config.json"
OPENAI_COMPATIBLE_PACKAGE: Final = "@opencode/ai/providers/openai-compatible"
MAX_OUTPUT_TOKENS: Final = 32768
OLLAMA_BASE_URL: Final = "http://127.0.0.1:11434/v1"


def model_selector(profile: Profile) -> str:
    """Return the ``provider/model`` selector OpenCode expects."""
    return f"{profile.provider}/{profile.model_name}"


def project_config_path(directory: str | Path | None = None) -> Path:
    """Return the project OpenCode config to update, preferring existing files.

    ``directory`` defaults to the current working directory. An existing
    ``opencode.jsonc`` wins over ``opencode.json``; otherwise a new
    ``opencode.json`` is created in the directory.
    """
    base = Path(directory) if directory is not None else Path.cwd()
    for filename in ("opencode.jsonc", "opencode.json"):
        path = base / filename
        if path.exists():
            return path
    return base / "opencode.json"


def _ensure_object(parent: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    """Return a nested JSON object, rejecting non-object values."""
    value = parent.setdefault(key, {})
    if not isinstance(value, dict):
        raise ConfigError(
            f"Project config {path} has an invalid {key!r} value (expected an object)."
        )
    return value


def _read_project_config(path: Path) -> dict[str, Any]:
    """Read an existing project config, or return an empty object."""
    if not path.exists():
        return {}

    try:
        raw_config = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Project config {path} could not be read: {exc}") from exc

    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"Project config {path} contains comments or invalid JSON; "
            "convert it to plain JSON or add the model manually."
        ) from exc

    if not isinstance(config, dict):
        raise ConfigError(f"Project config {path} must contain a JSON object.")
    return config


def write_project_config(
    profile: Profile, directory: str | Path | None = None
) -> Path:
    """Write the profile's model and provider settings to the project config.

    ``directory`` selects which project's config to update (default: the
    current working directory). Existing keys are preserved; only the profile
    -related sections are added or updated. Returns the config path.
    """
    if profile.kind != "chat":
        raise ConfigError(
            f"Profile {profile.key!r} is a TTS profile (kind={profile.kind!r}) and "
            "cannot be used as an OpenCode chat model."
        )
    path = project_config_path(directory)
    config = _read_project_config(path)
    selector = model_selector(profile)
    provider_id, model_id = selector.split("/", 1)

    config.setdefault("$schema", PROJECT_CONFIG_SCHEMA)
    config["model"] = selector

    providers = _ensure_object(config, "providers", path)
    provider = _ensure_object(providers, provider_id, path)

    if provider_id == "nvidia":
        provider.setdefault("name", "NVIDIA NIM (Proxy)")
        provider["package"] = OPENAI_COMPATIBLE_PACKAGE
        settings = _ensure_object(provider, "settings", path)
        settings["baseURL"] = f"http://{PROXY_HOST}:{PROXY_PORT}/v1"
        settings.setdefault("apiKey", "local-proxy")
        settings.setdefault("timeout", 600000)
    elif provider_id == "ollama":
        provider.setdefault("name", "Ollama")
        settings = _ensure_object(provider, "settings", path)
        settings.setdefault("baseURL", OLLAMA_BASE_URL)
        settings.setdefault("apiKey", "ollama")

    models = _ensure_object(provider, "models", path)
    model = _ensure_object(models, model_id, path)
    model.setdefault("name", model_id)
    capabilities = _ensure_object(model, "capabilities", path)
    capabilities.setdefault("tools", True)
    model["limit"] = {
        "context": profile.context_limit,
        "output": min(MAX_OUTPUT_TOKENS, profile.context_limit),
    }

    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path
