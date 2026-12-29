"""CLI-level regression tests for reliable exit codes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent import cli
from agent.proxy import ProxyStopOutcome
from agent.tts import TTSError

runner = CliRunner()


def test_list_profiles_succeeds() -> None:
    result = runner.invoke(cli.app, ["list-profiles"])
    assert result.exit_code == 0


def test_list_profiles_flag_succeeds() -> None:
    result = runner.invoke(cli.app, ["--list-profiles"])
    assert result.exit_code == 0


def test_unknown_profile_fails() -> None:
    result = runner.invoke(cli.app, ["does-not-exist"])
    assert result.exit_code == 1


def test_stop_proxy_positional(monkeypatch: Any) -> None:
    outcome = ProxyStopOutcome("stopped", pid=99)
    monkeypatch.setattr(cli, "request_proxy_stop", lambda: outcome)

    result = runner.invoke(cli.app, ["stop-proxy"])
    assert result.exit_code == 0


def test_stop_proxy_flag(monkeypatch: Any) -> None:
    outcome = ProxyStopOutcome("not-running")
    monkeypatch.setattr(cli, "request_proxy_stop", lambda: outcome)

    result = runner.invoke(cli.app, ["--stop-proxy"])
    assert result.exit_code == 0


def test_stop_proxy_port_blocked_fails(monkeypatch: Any) -> None:
    outcome = ProxyStopOutcome("port-blocked")
    monkeypatch.setattr(cli, "request_proxy_stop", lambda: outcome)

    result = runner.invoke(cli.app, ["stop-proxy"])
    assert result.exit_code == 1


def test_list_profiles_shows_tts_profiles() -> None:
    result = runner.invoke(cli.app, ["list-profiles"])
    assert result.exit_code == 0
    assert "kokoro" in result.output
    assert "tts" in result.output


def test_tts_profile_cannot_be_launched(monkeypatch: Any) -> None:
    def fail_run_command(command: Any) -> int:
        raise AssertionError(f"OpenCode must not be launched for TTS: {command}")

    monkeypatch.setattr(cli, "_run_command", fail_run_command)

    result = runner.invoke(cli.app, ["kokoro"])
    assert result.exit_code == 1
    assert "TTS profile" in result.output


def test_speak_with_text_writes_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_synthesize(
        profile: Any,
        text: str,
        output_path: str | Path,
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
        path = Path(output_path)
        path.write_bytes(b"RIFFfake")
        return path

    monkeypatch.setattr(cli, "synthesize", fake_synthesize)

    out = tmp_path / "speech.wav"
    result = runner.invoke(
        cli.app,
        [
            "speak",
            "--tts",
            "kokoro",
            "--text",
            "Hello world.",
            "--out",
            str(out),
            "--voice",
            "bf_emma",
            "--speed",
            "1.2",
            "--lang",
            "en-gb",
        ],
    )
    assert result.exit_code == 0
    assert out.read_bytes() == b"RIFFfake"
    assert calls == [
        {
            "profile": "kokoro",
            "text": "Hello world.",
            "voice": "bf_emma",
            "speed": 1.2,
            "lang": "en-gb",
        }
    ]


def test_speak_reads_transcript_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("こんにちは、世界！\n", encoding="utf-8")
    captured: list[str] = []

    def fake_synthesize(
        profile: Any,
        text: str,
        output_path: str | Path,
        *,
        voice: str | None = None,
        speed: float | None = None,
        lang: str | None = None,
    ) -> Path:
        captured.append(text)
        path = Path(output_path)
        path.write_bytes(b"audio")
        return path

    monkeypatch.setattr(cli, "synthesize", fake_synthesize)
    out = tmp_path / "speech.wav"
    result = runner.invoke(
        cli.app,
        ["speak", "--tts", "kokoro", "--in", str(transcript), "--out", str(out)],
    )
    assert result.exit_code == 0
    assert captured == ["こんにちは、世界！\n"]


def test_speak_requires_tts_profile_and_output(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["speak", "--text", "Hi"])
    assert result.exit_code == 1
    result = runner.invoke(cli.app, ["speak", "--tts", "kokoro", "--text", "Hi"])
    assert result.exit_code == 1


def test_speak_rejects_chat_profile(tmp_path: Path) -> None:
    result = runner.invoke(
        cli.app,
        [
            "speak",
            "--tts",
            "nvidia-glm",
            "--text",
            "Hi",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )
    assert result.exit_code == 1
    assert "not a TTS profile" in result.output


def test_speak_rejects_both_text_and_input(tmp_path: Path) -> None:
    transcript = tmp_path / "t.txt"
    transcript.write_text("Hi", encoding="utf-8")
    result = runner.invoke(
        cli.app,
        [
            "speak",
            "--tts",
            "kokoro",
            "--text",
            "Hi",
            "--in",
            str(transcript),
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )
    assert result.exit_code == 1


def test_speak_backend_error_returns_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail_synthesize(*args: Any, **kwargs: Any) -> Path:
        raise TTSError("backend unavailable")

    monkeypatch.setattr(cli, "synthesize", fail_synthesize)
    result = runner.invoke(
        cli.app,
        [
            "speak",
            "--tts",
            "kokoro",
            "--text",
            "Hi",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )
    assert result.exit_code == 1
    assert "backend unavailable" in result.output
