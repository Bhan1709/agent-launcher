"""Loading and validation of bundled model profiles."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from typing import Any, Final

CONFIG_FILENAME: Final = "config.json"
CHAT_PROVIDERS: Final = frozenset({"ollama", "nvidia"})
TTS_PROVIDERS: Final = frozenset({"kokoro", "speech-api"})
SUPPORTED_PROVIDERS: Final = CHAT_PROVIDERS | TTS_PROVIDERS
SUPPORTED_KINDS: Final = frozenset({"chat", "tts"})


class ConfigError(RuntimeError):
    """Raised when the agent configuration is missing or invalid."""


def _optional_str(data: Mapping[str, Any], key: str, profile_key: str) -> str | None:
    """Return an optional non-empty string field, rejecting other values."""
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"Profile {profile_key!r} has an invalid {key!r} value.")
    return value.strip()


@dataclass(frozen=True, slots=True)
class Profile:
    """A validated model profile from ``config.json``.

    Chat profiles (``kind="chat"``) are used for OpenCode: they need a chat
    ``provider``, ``model_name`` and positive ``context_limit``. TTS profiles
    (``kind="tts"``) are used by ``agent speak`` / ``POST /speak`` and carry
    voice/language/backend settings instead of a context limit.
    """

    key: str
    provider: str
    model_name: str
    context_limit: int = 0
    kind: str = "chat"
    voice: str | None = None
    lang: str | None = None
    speed: float = 1.0
    base_url: str | None = None
    model_path: str | None = None
    voices_path: str | None = None
    api_key_env: str | None = None

    @classmethod
    def from_mapping(cls, key: str, data: Any) -> Profile:
        """Build a profile from a decoded JSON object."""
        if not isinstance(data, Mapping):
            raise ConfigError(f"Profile {key!r} must be a JSON object.")

        kind_raw = data.get("kind", "chat")
        if not isinstance(kind_raw, str) or kind_raw.strip().lower() not in SUPPORTED_KINDS:
            raise ConfigError(
                f"Profile {key!r} has an invalid 'kind' value (expected one of: "
                f"{', '.join(sorted(SUPPORTED_KINDS))})."
            )
        kind = kind_raw.strip().lower()

        required = ["provider", "model_name"]
        if kind == "chat":
            required.append("context_limit")
        missing = [field for field in required if field not in data]
        if missing:
            fields = ", ".join(repr(field) for field in missing)
            raise ConfigError(
                f"Profile {key!r} is missing required field(s): {fields}."
            )

        provider = data["provider"]
        model_name = data["model_name"]

        if not isinstance(provider, str) or not provider.strip():
            raise ConfigError(f"Profile {key!r} has an invalid 'provider' value.")
        provider = provider.strip().lower()
        allowed = CHAT_PROVIDERS if kind == "chat" else TTS_PROVIDERS
        if provider not in allowed:
            supported = ", ".join(sorted(allowed))
            raise ConfigError(
                f"Profile {key!r} uses unsupported provider {provider!r} "
                f"for kind {kind!r} (expected one of: {supported})."
            )

        if not isinstance(model_name, str) or not model_name.strip():
            raise ConfigError(f"Profile {key!r} has an invalid 'model_name' value.")
        model_name = model_name.strip()

        if kind == "chat":
            context_limit = data["context_limit"]
            if (
                isinstance(context_limit, bool)
                or not isinstance(context_limit, int)
                or context_limit <= 0
            ):
                raise ConfigError(
                    f"Profile {key!r} has an invalid 'context_limit' value."
                )
            return cls(
                key=key,
                provider=provider,
                model_name=model_name,
                context_limit=context_limit,
            )

        # TTS profile validation.
        voice = _optional_str(data, "voice", key)
        lang = _optional_str(data, "lang", key)
        base_url = _optional_str(data, "base_url", key)
        model_path = _optional_str(data, "model_path", key)
        voices_path = _optional_str(data, "voices_path", key)
        api_key_env = _optional_str(data, "api_key_env", key)

        speed_raw = data.get("speed", 1.0)
        if (
            isinstance(speed_raw, bool)
            or not isinstance(speed_raw, (int, float))
            or not math.isfinite(speed_raw)
            or speed_raw <= 0
        ):
            raise ConfigError(f"Profile {key!r} has an invalid 'speed' value.")
        speed = float(speed_raw)

        if provider == "speech-api":
            if base_url is None:
                raise ConfigError(
                    f"Profile {key!r} with provider 'speech-api' requires a 'base_url'."
                )
            if not base_url.lower().startswith(("http://", "https://")):
                raise ConfigError(
                    f"Profile {key!r} has an invalid 'base_url' value "
                    "(expected an http:// or https:// URL)."
                )

        return cls(
            key=key,
            provider=provider,
            model_name=model_name,
            context_limit=0,
            kind=kind,
            voice=voice,
            lang=lang,
            speed=speed,
            base_url=base_url,
            model_path=model_path,
            voices_path=voices_path,
            api_key_env=api_key_env,
        )


def _config_path() -> Traversable:
    """Return the traversable path to the bundled configuration file."""
    package = __package__ or __name__
    return resources.files(package).joinpath(CONFIG_FILENAME)


def load_profiles() -> dict[str, Profile]:
    """Load every profile from the bundled ``config.json``."""
    try:
        raw_config = _config_path().read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(
            f"Configuration file {CONFIG_FILENAME!r} could not be read: {exc}"
        ) from exc
    except UnicodeError as exc:
        raise ConfigError(
            f"Configuration file {CONFIG_FILENAME!r} is not valid UTF-8: {exc}"
        ) from exc

    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"Configuration file {CONFIG_FILENAME!r} contains invalid JSON: {exc}"
        ) from exc

    if not isinstance(config, Mapping):
        raise ConfigError(
            f"Configuration file {CONFIG_FILENAME!r} must contain a JSON object."
        )

    return {key: Profile.from_mapping(key, value) for key, value in config.items()}


def load_profile(profile_key: str) -> Profile:
    """Load a single profile by key, raising :class:`ConfigError` if unknown."""
    profiles = load_profiles()
    try:
        return profiles[profile_key]
    except KeyError:
        available = ", ".join(sorted(profiles)) or "<none>"
        raise ConfigError(
            f"Profile {profile_key!r} is not defined. Available profiles: {available}."
        ) from None
