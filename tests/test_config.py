"""Tests for profile loading and validation."""

from __future__ import annotations

import pytest

from agent.config import ConfigError, Profile, load_profile, load_profiles

EXPECTED_KEYS = {
    "gemma-4-12b-uncensored-64k",
    "qwen-3-vl-128k",
    "qwen-3-vl-64k",
    "qwen-3-vl-32k",
    "qwen-3-vl-16k",
    "nvidia-glm",
}


def test_load_profiles_returns_bundled_profiles() -> None:
    profiles = load_profiles()
    assert EXPECTED_KEYS.issubset(profiles)


def test_load_profile_returns_validated_profile() -> None:
    profile = load_profile("nvidia-glm")
    assert profile.key == "nvidia-glm"
    assert profile.provider == "nvidia"
    assert profile.model_name == "z-ai/glm-5.3-flash"
    assert profile.context_limit > 0


def test_load_profile_unknown_key_raises() -> None:
    with pytest.raises(ConfigError, match="not defined"):
        load_profile("does-not-exist")


def test_profile_from_mapping_rejects_unknown_provider() -> None:
    with pytest.raises(ConfigError, match="unsupported provider"):
        Profile.from_mapping(
            "bad",
            {"provider": "openai", "model_name": "gpt", "context_limit": 1000},
        )


def test_profile_from_mapping_rejects_missing_fields() -> None:
    with pytest.raises(ConfigError, match="missing required field"):
        Profile.from_mapping("bad", {"provider": "ollama"})


def test_profile_from_mapping_rejects_bad_context_limit() -> None:
    with pytest.raises(ConfigError, match="context_limit"):
        Profile.from_mapping(
            "bad", {"provider": "ollama", "model_name": "m", "context_limit": -1}
        )
