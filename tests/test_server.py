"""Tests for the HTTP API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agent import server as server_module
from agent.server import create_app
from agent.tts import TTSError


def client() -> TestClient:
    return TestClient(create_app())


def test_health_reports_service_and_version() -> None:
    response = client().get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "agent-launcher"
    assert body["version"] == server_module.__version__


def test_list_profiles_includes_nvidia_glm() -> None:
    response = client().get("/profiles")
    assert response.status_code == 200
    keys = [profile["key"] for profile in response.json()["profiles"]]
    assert "nvidia-glm" in keys
    assert "qwen-3-vl-32k" in keys


def test_get_profile_and_unknown_key() -> None:
    app_client = client()
    response = app_client.get("/profiles/nvidia-glm")
    assert response.status_code == 200
    assert response.json()["provider"] == "nvidia"

    assert app_client.get("/profiles/nope").status_code == 404


def test_list_profiles_includes_tts_fields() -> None:
    response = client().get("/profiles/kokoro")
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "tts"
    assert body["provider"] == "kokoro"
    assert body["voice"] == "af_heart"
    assert body["lang"] is None


def test_project_config_writes_into_directory(tmp_path: Path) -> None:
    response = client().post(
        "/project-config",
        json={"profile": "qwen-3-vl-32k", "directory": str(tmp_path)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model_selector"] == "ollama/qwen3-vl-32k"

    config = json.loads(Path(body["config_path"]).read_text(encoding="utf-8"))
    assert config["model"] == "ollama/qwen3-vl-32k"


def test_project_config_rejects_missing_directory(tmp_path: Path) -> None:
    response = client().post(
        "/project-config",
        json={"profile": "qwen-3-vl-32k", "directory": str(tmp_path / "nope")},
    )
    assert response.status_code == 400


def test_project_config_rejects_unknown_profile(tmp_path: Path) -> None:
    response = client().post(
        "/project-config",
        json={"profile": "nope", "directory": str(tmp_path)},
    )
    assert response.status_code == 404


def test_proxy_status_reports_not_running(monkeypatch: Any) -> None:
    monkeypatch.setattr(server_module.proxy, "proxy_health", lambda: None)
    monkeypatch.setattr(server_module.proxy, "port_in_use", lambda: False)

    response = client().get("/proxy/status")
    assert response.status_code == 200
    body = response.json()
    assert body["running"] is False
    assert body["port_in_use"] is False


def test_proxy_stop_reports_not_running(monkeypatch: Any) -> None:
    outcome = server_module.proxy.ProxyStopOutcome("not-running")
    monkeypatch.setattr(server_module.proxy, "request_proxy_stop", lambda: outcome)

    response = client().post("/proxy/stop")
    assert response.status_code == 200
    assert response.json() == {"status": "not-running", "pid": None}


def test_proxy_start_failure_returns_503(monkeypatch: Any) -> None:
    monkeypatch.setattr(server_module.proxy, "ensure_proxy_running", lambda: False)

    response = client().post("/proxy/start")
    assert response.status_code == 503


class _FakeProcess:
    """Stand-in for the detached OpenCode process."""

    pid = 4321


def test_launch_spawns_opencode_without_monitor(monkeypatch: Any, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def fake_popen(command: list[str], **kwargs: Any) -> _FakeProcess:
        captured["command"] = command
        captured["cwd"] = kwargs.get("cwd")
        return _FakeProcess()

    monkeypatch.setattr(server_module.subprocess, "Popen", fake_popen)

    response = client().post(
        "/launch",
        json={"profile": "qwen-3-vl-32k", "directory": str(tmp_path), "monitor": False},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["pid"] == 4321
    assert body["model_selector"] == "ollama/qwen3-vl-32k"
    assert captured["cwd"] == str(tmp_path)

    config = json.loads(Path(body["config_path"]).read_text(encoding="utf-8"))
    assert config["model"] == "ollama/qwen3-vl-32k"


def test_speak_writes_output_with_text(
    monkeypatch: Any, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_synthesize(
        profile: Any,
        text: str,
        output_path: Path,
        *,
        voice: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
    ) -> Path:
        calls.append(
            {
                "profile": profile.key,
                "text": text,
                "voice": voice,
                "speed": speed,
                "lang": lang,
            }
        )
        output_path.write_bytes(b"audio-bytes")
        return output_path

    monkeypatch.setattr(server_module, "synthesize", fake_synthesize)

    out = tmp_path / "speech.wav"
    response = client().post(
        "/speak",
        json={
            "profile": "kokoro",
            "text": "Hello world.",
            "output_path": str(out),
            "voice": "zf_xiaoxiao",
            "speed": 1.1,
            "lang": "zh",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["output_path"] == str(out.resolve())
    assert body["bytes_written"] == len(b"audio-bytes")
    assert body["profile"] == "kokoro"
    assert body["provider"] == "kokoro"
    assert calls == [
        {
            "profile": "kokoro",
            "text": "Hello world.",
            "voice": "zf_xiaoxiao",
            "speed": 1.1,
            "lang": "zh",
        }
    ]


def test_speak_reads_input_path(monkeypatch: Any, tmp_path: Path) -> None:
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("Bonjour tout le monde.", encoding="utf-8")
    captured: list[str] = []

    def fake_synthesize(
        profile: Any,
        text: str,
        output_path: Path,
        *,
        voice: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
    ) -> Path:
        captured.append(text)
        output_path.write_bytes(b"wav")
        return output_path

    monkeypatch.setattr(server_module, "synthesize", fake_synthesize)
    response = client().post(
        "/speak",
        json={
            "profile": "kokoro",
            "input_path": str(transcript),
            "output_path": str(tmp_path / "out.wav"),
        },
    )
    assert response.status_code == 200
    assert captured == ["Bonjour tout le monde."]


def test_speak_request_validation(tmp_path: Path) -> None:
    app_client = client()
    out = str(tmp_path / "out.wav")

    # Neither text nor input_path.
    assert (
        app_client.post(
            "/speak", json={"profile": "kokoro", "output_path": out}
        ).status_code
        == 400
    )
    # Both text and input_path.
    transcript = tmp_path / "t.txt"
    transcript.write_text("Hi", encoding="utf-8")
    assert (
        app_client.post(
            "/speak",
            json={
                "profile": "kokoro",
                "output_path": out,
                "text": "Hi",
                "input_path": str(transcript),
            },
        ).status_code
        == 400
    )
    # Chat profile instead of TTS profile.
    assert (
        app_client.post(
            "/speak",
            json={"profile": "nvidia-glm", "output_path": out, "text": "Hi"},
        ).status_code
        == 400
    )
    # Unknown profile.
    assert (
        app_client.post(
            "/speak",
            json={"profile": "nope", "output_path": out, "text": "Hi"},
        ).status_code
        == 404
    )


def test_speak_maps_tts_errors_to_400(monkeypatch: Any, tmp_path: Path) -> None:
    def fail_synthesize(*args: Any, **kwargs: Any) -> Path:
        raise TTSError("no backend")

    monkeypatch.setattr(server_module, "synthesize", fail_synthesize)
    response = client().post(
        "/speak",
        json={
            "profile": "kokoro",
            "text": "Hi",
            "output_path": str(tmp_path / "out.wav"),
        },
    )
    assert response.status_code == 400
    assert "no backend" in response.json()["detail"]


def test_chat_endpoints_reject_tts_profile(tmp_path: Path) -> None:
    app_client = client()
    response = app_client.post(
        "/project-config", json={"profile": "kokoro", "directory": str(tmp_path)}
    )
    assert response.status_code == 400
    response = app_client.post(
        "/launch", json={"profile": "kokoro", "directory": str(tmp_path)}
    )
    assert response.status_code == 400


def test_monitor_stop_roundtrip(monkeypatch: Any, tmp_path: Path) -> None:
    monkeypatch.setattr(server_module.subprocess, "Popen", lambda *a, **k: _FakeProcess())
    monkeypatch.setattr(
        server_module.ConversationMonitor, "start", lambda self: None, raising=True
    )
    app_client = client()

    app_client.post(
        "/launch",
        json={"profile": "qwen-3-vl-32k", "directory": str(tmp_path)},
    )
    assert str(tmp_path) in server_module._monitors

    response = app_client.post("/monitor/stop", json={"directory": str(tmp_path)})
    assert response.status_code == 200
    assert response.json()["stopped"] is True
    assert str(tmp_path) not in server_module._monitors

    again = app_client.post("/monitor/stop", json={"directory": str(tmp_path)})
    assert again.json()["stopped"] is False
