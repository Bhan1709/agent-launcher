"""Tests for the TTS backends (Kokoro local + OpenAI-compatible speech-api)."""

from __future__ import annotations

import io
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import httpx
import pytest

from agent import tts
from agent.config import Profile
from agent.constants import SPEECH_API_CHUNK_CHARS
from agent.tts import TTSError, resolve_kokoro_lang, split_text, synthesize

# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _wav_bytes(
    pcm: bytes = b"\x01\x02\x03\x04",
    *,
    channels: int = 1,
    sample_width: int = 2,
    frame_rate: int = 24000,
) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(frame_rate)
        wav_file.writeframes(pcm)
    return buffer.getvalue()


def _read_wav(path: Path) -> tuple[int, bytes]:
    with wave.open(str(path), "rb") as wav_file:
        return wav_file.getnframes(), wav_file.readframes(wav_file.getnframes())


def _speech_profile(**overrides: Any) -> Profile:
    data: dict[str, Any] = {
        "kind": "tts",
        "provider": "speech-api",
        "base_url": "http://speech.local/v1",
        "model_name": "kokoro",
        "voice": "af_heart",
    }
    data.update(overrides)
    return Profile.from_mapping("test-speech", data)


def _kokoro_profile(**overrides: Any) -> Profile:
    data: dict[str, Any] = {
        "kind": "tts",
        "provider": "kokoro",
        "model_name": "kokoro-v1.0",
        "voice": "af_heart",
    }
    data.update(overrides)
    return Profile.from_mapping("test-kokoro", data)


# --------------------------------------------------------------------------- #
# Text chunking                                                               #
# --------------------------------------------------------------------------- #


def test_split_text_short_text_is_unchanged() -> None:
    assert split_text("Hello world.", 100) == ["Hello world."]


def test_split_text_long_text_respects_limit_and_preserves_content() -> None:
    text = "Sentence one. Sentence two! 这是第三句。\nFourth line? " * 40
    chunks = split_text(text, 120)
    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert "".join(chunks) == text


def test_split_text_hard_splits_unbroken_text() -> None:
    chunks = split_text("x" * 25, 10)
    assert chunks == ["x" * 10, "x" * 10, "x" * 5]


def test_split_text_rejects_non_positive_limit() -> None:
    with pytest.raises(ValueError):
        split_text("text", 0)


# --------------------------------------------------------------------------- #
# Kokoro language resolution                                                  #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("lang", "voice", "expected"),
    [
        ("en-gb", None, "en-gb"),
        ("en_us", None, "en-us"),
        ("a", None, "en-us"),
        ("f", None, "fr-fr"),
        ("pt_br", None, "pt-br"),
        (None, "af_heart", "en-us"),
        (None, "bf_emma", "en-gb"),
        (None, "jf_alpha", "ja"),
        (None, "zf_xiaoxiao", "zh"),
        ("ko", None, "ko"),  # unknown tags pass through for newer languages
        ("en", None, "en-us"),
    ],
)
def test_resolve_kokoro_lang_supported(
    lang: str | None, voice: str | None, expected: str
) -> None:
    assert resolve_kokoro_lang(lang, voice) == expected


def test_resolve_kokoro_lang_unknown_voice_without_lang_raises() -> None:
    with pytest.raises(TTSError, match="Could not infer the language"):
        resolve_kokoro_lang(None, "xf_unknown")


def test_resolve_kokoro_lang_requires_voice_or_lang() -> None:
    with pytest.raises(TTSError):
        resolve_kokoro_lang(None, None)


# --------------------------------------------------------------------------- #
# WAV parsing / download                                                      #
# --------------------------------------------------------------------------- #


def test_parse_wav_accepts_streamed_unknown_length_header() -> None:
    raw = bytearray(_wav_bytes(b"\x10\x20\x30\x40"))
    # Corrupt the data chunk size to 0xFFFFFFFF (unknown length, as Ollama does).
    data_index = raw.index(b"data")
    raw[data_index + 4 : data_index + 8] = b"\xff\xff\xff\xff"

    info, pcm = tts._parse_wav(bytes(raw))
    assert info.channels == 1
    assert info.sample_width == 2
    assert info.frame_rate == 24000
    assert pcm == b"\x10\x20\x30\x40"


def test_parse_wav_rejects_non_wav() -> None:
    with pytest.raises(TTSError, match="WAV"):
        tts._parse_wav(b"not a wav file at all")


def test_download_file_writes_atomically(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _FakeResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, chunk_size: int) -> Any:
            yield b"hello "
            yield b"world"

    monkeypatch.setattr(
        tts.httpx,
        "stream",
        lambda *a, **k: _FakeResponse(),
    )

    destination = tmp_path / "nested" / "model.onnx"
    tts._download_file("http://example.test/model.onnx", destination)

    assert destination.read_bytes() == b"hello world"
    assert not destination.with_name(destination.name + ".part").exists()


# --------------------------------------------------------------------------- #
# speech-api provider                                                         #
# --------------------------------------------------------------------------- #


def test_speech_api_synthesize_writes_wav(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> bytes:
        calls.append((url, payload, headers))
        return _wav_bytes(b"\x05\x06\x07\x08")

    monkeypatch.setattr(tts, "_post_speech", fake_post)

    output = tmp_path / "nested" / "speech.wav"
    result = synthesize(_speech_profile(), "Hello world.", output)

    assert result == output
    assert len(calls) == 1
    url, payload, headers = calls[0]
    assert url == "http://speech.local/v1/audio/speech"
    assert payload == {
        "model": "kokoro",
        "input": "Hello world.",
        "response_format": "wav",
        "voice": "af_heart",
    }
    assert "speed" not in payload
    assert headers["Content-Type"] == "application/json"
    assert "Authorization" not in headers
    assert _read_wav(output) == (2, b"\x05\x06\x07\x08")


def test_speech_api_chunks_long_multilingual_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    text = "第一句话。Second sentence! Troisième phrase? \n" * 400
    inputs: list[str] = []

    def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> bytes:
        inputs.append(payload["input"])
        return _wav_bytes(b"\x00\x01")

    monkeypatch.setattr(tts, "_post_speech", fake_post)

    output = tmp_path / "long.wav"
    synthesize(_speech_profile(), text, output)

    assert len(inputs) > 1
    assert all(len(chunk) <= SPEECH_API_CHUNK_CHARS for chunk in inputs)
    assert "".join(inputs) == text
    frames, _ = _read_wav(output)
    assert frames == len(inputs)


def test_speech_api_overrides_voice_speed_and_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, payload: dict[str, Any], headers: dict[str, str]) -> bytes:
        captured.append({"payload": payload, "headers": headers})
        return _wav_bytes()

    monkeypatch.setattr(tts, "_post_speech", fake_post)
    monkeypatch.setenv("MY_SPEECH_KEY", "secret-token")

    profile = _speech_profile(api_key_env="MY_SPEECH_KEY", voice=None)
    synthesize(profile, "Hi", tmp_path / "out.wav", voice="bf_emma", speed=1.25)

    payload = captured[0]["payload"]
    assert payload["voice"] == "bf_emma"
    assert payload["speed"] == 1.25
    assert captured[0]["headers"]["Authorization"] == "Bearer secret-token"


def test_speech_api_missing_api_key_env_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("MISSING_SPEECH_KEY", raising=False)
    profile = _speech_profile(api_key_env="MISSING_SPEECH_KEY")

    with pytest.raises(TTSError, match="MISSING_SPEECH_KEY"):
        synthesize(profile, "Hi", tmp_path / "out.wav")


def test_post_speech_maps_http_errors_to_tts_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = httpx.Request("POST", "http://speech.local/v1/audio/speech")
    response = httpx.Response(500, text="server exploded", request=request)
    monkeypatch.setattr(tts.httpx, "post", lambda *a, **k: response)

    with pytest.raises(TTSError, match="HTTP 500"):
        tts._post_speech("http://speech.local/v1/audio/speech", {}, {})


def test_post_speech_maps_connection_errors_to_tts_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_connect(*args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(tts.httpx, "post", raise_connect)

    with pytest.raises(TTSError, match="Could not reach speech API"):
        tts._post_speech("http://speech.local/v1/audio/speech", {}, {})


def test_synthesize_rejects_chat_profile(tmp_path: Path) -> None:
    profile = Profile.from_mapping(
        "chat",
        {"provider": "ollama", "model_name": "qwen3-vl-32k", "context_limit": 32768},
    )
    with pytest.raises(TTSError, match="not a TTS profile"):
        synthesize(profile, "Hi", tmp_path / "out.wav")


def test_synthesize_rejects_empty_text(tmp_path: Path) -> None:
    with pytest.raises(TTSError, match="empty"):
        synthesize(_speech_profile(), "   \n", tmp_path / "out.wav")


# --------------------------------------------------------------------------- #
# kokoro provider                                                             #
# --------------------------------------------------------------------------- #


def _fake_kokoro_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    available_providers: tuple[str, ...] = ("CPUExecutionProvider",),
    failing_session_providers: tuple[str, ...] | None = None,
    failing_create_providers: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    monkeypatch.delenv("ONNX_PROVIDER", raising=False)

    class _FakeSession:
        def __init__(self, model_path: str, providers: list[str]) -> None:
            self.model_path = model_path
            self.providers = list(providers)

        def get_providers(self) -> list[str]:
            return list(self.providers)

    class _FakeKokoro:
        def __init__(self, session: _FakeSession, voices_path: str) -> None:
            self.session = session
            captured["model_path"] = session.model_path
            captured["voices_path"] = voices_path
            captured.setdefault("instance_providers", []).append(
                list(session.providers)
            )

        @classmethod
        def from_session(
            cls, session: _FakeSession, voices_path: str
        ) -> Self:
            return cls(session, voices_path)

        def create(
            self, text: str, *, voice: str, speed: float, lang: str
        ) -> tuple[list[float], int]:
            if (
                failing_create_providers is not None
                and self.session.providers == list(failing_create_providers)
            ):
                raise RuntimeError("GPU inference failed")
            captured["create"] = {
                "text": text,
                "voice": voice,
                "speed": speed,
                "lang": lang,
            }
            return [0.0, 0.5], 24000

    class _FakeRuntime:
        def get_available_providers(self) -> list[str]:
            return list(available_providers)

        def preload_dlls(self, **kwargs: Any) -> None:
            captured["preload_dlls"] = kwargs

        def InferenceSession(
            self, model_path: str, *, providers: list[str]
        ) -> _FakeSession:
            captured.setdefault("session_providers", []).append(list(providers))
            if (
                failing_session_providers is not None
                and list(providers) == list(failing_session_providers)
            ):
                raise RuntimeError("GPU session init failed")
            return _FakeSession(model_path, providers)

    def fake_write(path: str, samples: list[float], sample_rate: int) -> None:
        captured["write"] = {
            "path": path,
            "samples": samples,
            "sample_rate": sample_rate,
        }

    monkeypatch.setattr(
        tts, "_import_kokoro_onnx", lambda: SimpleNamespace(Kokoro=_FakeKokoro)
    )
    monkeypatch.setattr(
        tts, "_import_soundfile", lambda: SimpleNamespace(write=fake_write)
    )
    monkeypatch.setattr(tts, "_import_onnxruntime", lambda: _FakeRuntime())
    return captured


def test_kokoro_synthesize_uses_profile_paths_and_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _fake_kokoro_modules(monkeypatch)
    model_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    model_file.write_bytes(b"model")
    voices_file.write_bytes(b"voices")

    profile = _kokoro_profile(
        voice="jf_alpha",
        lang=None,  # inferred from the voice prefix
        speed=1.1,
        model_path=str(model_file),
        voices_path=str(voices_file),
    )
    output = tmp_path / "out" / "ja.wav"
    result = synthesize(profile, "こんにちは世界。", output)

    assert result == output
    assert captured["model_path"] == str(model_file)
    assert captured["voices_path"] == str(voices_file)
    assert captured["create"] == {
        "text": "こんにちは世界。",
        "voice": "jf_alpha",
        "speed": 1.1,
        "lang": "ja",
    }
    assert captured["write"]["path"] == str(output)
    assert captured["write"]["sample_rate"] == 24000


def test_kokoro_lang_override_wins_over_voice_prefix(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _fake_kokoro_modules(monkeypatch)
    model_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    model_file.write_bytes(b"model")
    voices_file.write_bytes(b"voices")

    profile = _kokoro_profile(
        voice="af_heart",
        model_path=str(model_file),
        voices_path=str(voices_file),
    )
    synthesize(profile, "안녕하세요", tmp_path / "ko.wav", lang="ko")

    assert captured["create"]["lang"] == "ko"


def test_kokoro_voice_override_infers_its_own_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _fake_kokoro_modules(monkeypatch)
    model_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    model_file.write_bytes(b"model")
    voices_file.write_bytes(b"voices")

    profile = _kokoro_profile(
        voice="af_heart",
        lang=None,
        model_path=str(model_file),
        voices_path=str(voices_file),
    )
    synthesize(profile, "こんにちは", tmp_path / "ja.wav", voice="jf_alpha")

    assert captured["create"]["lang"] == "ja"


def test_kokoro_auto_downloads_models_into_os_cache_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _fake_kokoro_modules(monkeypatch)
    cache_dir = tmp_path / "os-cache" / "agent-launcher" / "kokoro"
    monkeypatch.setattr(tts, "_default_kokoro_dir", lambda: cache_dir)
    monkeypatch.delenv("KOKORO_MODEL_PATH", raising=False)
    monkeypatch.delenv("KOKORO_VOICES_PATH", raising=False)

    downloads: list[tuple[str, Path]] = []

    def fake_download(url: str, destination: Path) -> None:
        downloads.append((url, destination))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"downloaded")

    monkeypatch.setattr(tts, "_download_file", fake_download)

    synthesize(_kokoro_profile(), "Hi", tmp_path / "out.wav")

    assert [dest for _, dest in downloads] == [
        cache_dir / "kokoro-v1.0.onnx",
        cache_dir / "voices-v1.0.bin",
    ]
    assert downloads[0][0].endswith("kokoro-v1.0.onnx")
    assert downloads[1][0].endswith("voices-v1.0.bin")
    assert captured["model_path"] == str(cache_dir / "kokoro-v1.0.onnx")
    assert captured["voices_path"] == str(cache_dir / "voices-v1.0.bin")


def test_kokoro_uses_second_download_only_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_kokoro_modules(monkeypatch)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "kokoro-v1.0.onnx").write_bytes(b"already here")
    monkeypatch.setattr(tts, "_default_kokoro_dir", lambda: cache_dir)
    monkeypatch.delenv("KOKORO_MODEL_PATH", raising=False)
    monkeypatch.delenv("KOKORO_VOICES_PATH", raising=False)

    downloads: list[Path] = []

    def fake_download(url: str, destination: Path) -> None:
        downloads.append(destination)
        destination.write_bytes(b"downloaded")

    monkeypatch.setattr(tts, "_download_file", fake_download)

    synthesize(_kokoro_profile(), "Hi", tmp_path / "out.wav")

    assert downloads == [cache_dir / "voices-v1.0.bin"]


def test_kokoro_explicit_missing_path_raises_without_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_kokoro_modules(monkeypatch)

    def fail_download(url: str, destination: Path) -> None:
        raise AssertionError("explicit paths must not be auto-downloaded")

    monkeypatch.setattr(tts, "_download_file", fail_download)
    profile = _kokoro_profile(
        model_path=str(tmp_path / "missing.onnx"),
        voices_path=str(tmp_path / "missing.bin"),
    )

    with pytest.raises(TTSError, match="was not found at the configured path"):
        synthesize(profile, "Hi", tmp_path / "out.wav")


def test_kokoro_requires_voice(tmp_path: Path) -> None:
    profile = _kokoro_profile(voice=None, lang="en-us")
    with pytest.raises(TTSError, match="requires a 'voice'"):
        synthesize(profile, "Hi", tmp_path / "out.wav")


def _write_kokoro_inputs(tmp_path: Path) -> tuple[Path, Path]:
    model_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    model_file.write_bytes(b"model")
    voices_file.write_bytes(b"voices")
    return model_file, voices_file


def test_kokoro_prefers_gpu_provider_and_keeps_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _fake_kokoro_modules(
        monkeypatch,
        available_providers=("CPUExecutionProvider", "CUDAExecutionProvider"),
    )
    model_file, voices_file = _write_kokoro_inputs(tmp_path)
    profile = _kokoro_profile(
        model_path=str(model_file), voices_path=str(voices_file)
    )

    synthesize(profile, "Hello", tmp_path / "out.wav")

    assert captured["session_providers"] == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ]
    assert captured["preload_dlls"] == {"cuda": True, "cudnn": True}
    assert captured["write"]["path"] == str(tmp_path / "out.wav")


@pytest.mark.parametrize(
    ("available", "expected"),
    [
        (
            ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"),
            "CUDAExecutionProvider",
        ),
        (
            ("CPUExecutionProvider", "CoreMLExecutionProvider"),
            "CoreMLExecutionProvider",
        ),
        (
            ("DmlExecutionProvider", "CPUExecutionProvider"),
            "DmlExecutionProvider",
        ),
        (
            ("AzureExecutionProvider", "CPUExecutionProvider"),
            "CPUExecutionProvider",
        ),
    ],
)
def test_kokoro_gpu_provider_selection_priority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    available: tuple[str, ...],
    expected: str,
) -> None:
    captured = _fake_kokoro_modules(
        monkeypatch, available_providers=available
    )
    model_file, voices_file = _write_kokoro_inputs(tmp_path)
    profile = _kokoro_profile(
        model_path=str(model_file), voices_path=str(voices_file)
    )

    synthesize(profile, "Hello", tmp_path / "out.wav")

    assert captured["session_providers"][0][0] == expected
    assert captured["session_providers"][0][-1] == "CPUExecutionProvider"


def test_kokoro_gpu_session_failure_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gpu_providers = ("CUDAExecutionProvider", "CPUExecutionProvider")
    captured = _fake_kokoro_modules(
        monkeypatch,
        available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        failing_session_providers=gpu_providers,
    )
    model_file, voices_file = _write_kokoro_inputs(tmp_path)
    profile = _kokoro_profile(
        model_path=str(model_file), voices_path=str(voices_file)
    )

    synthesize(profile, "Hello", tmp_path / "out.wav")

    assert captured["session_providers"] == [
        list(gpu_providers),
        ["CPUExecutionProvider"],
    ]
    assert captured["instance_providers"] == [["CPUExecutionProvider"]]
    assert captured["write"]["sample_rate"] == 24000


def test_kokoro_gpu_inference_failure_retries_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gpu_providers = ("CUDAExecutionProvider", "CPUExecutionProvider")
    captured = _fake_kokoro_modules(
        monkeypatch,
        available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        failing_create_providers=gpu_providers,
    )
    model_file, voices_file = _write_kokoro_inputs(tmp_path)
    profile = _kokoro_profile(
        model_path=str(model_file), voices_path=str(voices_file)
    )

    synthesize(profile, "Hello", tmp_path / "out.wav")

    assert captured["session_providers"] == [
        list(gpu_providers),
        ["CPUExecutionProvider"],
    ]
    assert captured["instance_providers"] == [
        list(gpu_providers),
        ["CPUExecutionProvider"],
    ]
    assert captured["create"]["text"] == "Hello"
    assert captured["write"]["sample_rate"] == 24000


def test_kokoro_provider_override_forces_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _fake_kokoro_modules(
        monkeypatch,
        available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    monkeypatch.setenv("ONNX_PROVIDER", "cpu")
    model_file, voices_file = _write_kokoro_inputs(tmp_path)
    profile = _kokoro_profile(
        model_path=str(model_file), voices_path=str(voices_file)
    )

    synthesize(profile, "Hello", tmp_path / "out.wav")

    assert captured["session_providers"] == [["CPUExecutionProvider"]]
    assert "preload_dlls" not in captured


def test_kokoro_unknown_provider_override_falls_back_to_auto(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured = _fake_kokoro_modules(
        monkeypatch,
        available_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    monkeypatch.setenv("ONNX_PROVIDER", "DoesNotExist")
    model_file, voices_file = _write_kokoro_inputs(tmp_path)
    profile = _kokoro_profile(
        model_path=str(model_file), voices_path=str(voices_file)
    )

    synthesize(profile, "Hello", tmp_path / "out.wav")

    assert captured["session_providers"] == [
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ]
