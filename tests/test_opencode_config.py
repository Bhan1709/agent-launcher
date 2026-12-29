"""Tests for the opencode.json project config writer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.config import ConfigError, load_profile
from agent.opencode_config import (
    OLLAMA_BASE_URL,
    model_selector,
    project_config_path,
    write_project_config,
)


def test_model_selector_joins_provider_and_model() -> None:
    profile = load_profile("nvidia-glm")
    assert model_selector(profile) == "nvidia/z-ai/glm-5.3-flash"


def test_project_config_path_prefers_existing_jsonc(tmp_path: Path) -> None:
    jsonc = tmp_path / "opencode.jsonc"
    jsonc.write_text("{}", encoding="utf-8")
    (tmp_path / "opencode.json").write_text("{}", encoding="utf-8")
    assert project_config_path(tmp_path) == jsonc


def test_project_config_path_defaults_to_json(tmp_path: Path) -> None:
    assert project_config_path(tmp_path) == tmp_path / "opencode.json"


def test_write_project_config_ollama_profile(tmp_path: Path) -> None:
    profile = load_profile("qwen-3-vl-32k")
    path = write_project_config(profile, tmp_path)

    config = json.loads(path.read_text(encoding="utf-8"))
    assert config["$schema"] == "https://opencode.ai/config.json"
    assert config["model"] == "ollama/qwen3-vl-32k"

    provider = config["providers"]["ollama"]
    assert provider["settings"]["baseURL"] == OLLAMA_BASE_URL

    model = provider["models"]["qwen3-vl-32k"]
    assert model["limit"]["context"] == profile.context_limit
    assert model["limit"]["output"] == min(32768, profile.context_limit)
    assert model["capabilities"]["tools"] is True


def test_write_project_config_nvidia_profile_points_at_proxy(tmp_path: Path) -> None:
    profile = load_profile("nvidia-glm")
    path = write_project_config(profile, tmp_path)

    config = json.loads(path.read_text(encoding="utf-8"))
    settings = config["providers"]["nvidia"]["settings"]
    assert settings["baseURL"] == "http://127.0.0.1:8000/v1"
    assert settings["apiKey"] == "local-proxy"


def test_write_project_config_rejects_tts_profile(tmp_path: Path) -> None:
    profile = load_profile("kokoro")
    with pytest.raises(ConfigError, match="TTS profile"):
        write_project_config(profile, tmp_path)


def test_write_project_config_preserves_existing_keys(tmp_path: Path) -> None:
    existing = tmp_path / "opencode.json"
    existing.write_text(json.dumps({"custom": {"keep": True}}), encoding="utf-8")

    write_project_config(load_profile("qwen-3-vl-16k"), tmp_path)

    config = json.loads(existing.read_text(encoding="utf-8"))
    assert config["custom"] == {"keep": True}
