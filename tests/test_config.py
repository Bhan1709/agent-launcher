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
    "kokoro",
    "phonon",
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


def test_load_profiles_includes_tts_profiles() -> None:
    profiles = load_profiles()
    kokoro = profiles["kokoro"]
    assert kokoro.kind == "tts"
    assert kokoro.provider == "kokoro"
    assert kokoro.voice == "af_heart"
    # lang omitted in the default profile so it is inferred from the voice
    # (overriding the voice to another language then works per call).
    assert kokoro.lang is None
    assert kokoro.context_limit == 0

    phonon = profiles["phonon"]
    assert phonon.kind == "tts"
    assert phonon.provider == "speech-api"
    assert phonon.base_url == "http://127.0.0.1:11434/v1"


def test_tts_profile_parses_optional_fields() -> None:
    profile = Profile.from_mapping(
        "speech",
        {
            "kind": "tts",
            "provider": "speech-api",
            "base_url": "https://speech.example/v1",
            "model_name": "kokoro",
            "voice": "jf_alpha",
            "lang": "ja",
            "speed": 1.25,
            "model_path": "m.onnx",
            "voices_path": "v.bin",
            "api_key_env": "SPEECH_KEY",
        },
    )
    assert profile.kind == "tts"
    assert profile.provider == "speech-api"
    assert profile.voice == "jf_alpha"
    assert profile.lang == "ja"
    assert profile.speed == 1.25
    assert profile.api_key_env == "SPEECH_KEY"
    assert profile.context_limit == 0


def test_tts_profile_requires_base_url_for_speech_api() -> None:
    with pytest.raises(ConfigError, match="requires a 'base_url'"):
        Profile.from_mapping(
            "bad",
            {"kind": "tts", "provider": "speech-api", "model_name": "kokoro"},
        )


def test_tts_profile_rejects_non_http_base_url() -> None:
    with pytest.raises(ConfigError, match="base_url"):
        Profile.from_mapping(
            "bad",
            {
                "kind": "tts",
                "provider": "speech-api",
                "base_url": "ftp://example/v1",
                "model_name": "kokoro",
            },
        )


def test_tts_profile_rejects_bad_speed() -> None:
    with pytest.raises(ConfigError, match="speed"):
        Profile.from_mapping(
            "bad",
            {
                "kind": "tts",
                "provider": "kokoro",
                "model_name": "kokoro-v1.0",
                "speed": 0,
            },
        )


def test_provider_must_match_profile_kind() -> None:
    with pytest.raises(ConfigError, match="unsupported provider"):
        Profile.from_mapping(
            "bad-tts",
            {"kind": "tts", "provider": "ollama", "model_name": "m"},
        )
    with pytest.raises(ConfigError, match="unsupported provider"):
        Profile.from_mapping(
            "bad-chat",
            {
                "kind": "chat",
                "provider": "kokoro",
                "model_name": "m",
                "context_limit": 1000,
            },
        )


def test_profile_rejects_unknown_kind() -> None:
    with pytest.raises(ConfigError, match="kind"):
        Profile.from_mapping(
            "bad",
            {"kind": "video", "provider": "ollama", "model_name": "m", "context_limit": 10},
        )
