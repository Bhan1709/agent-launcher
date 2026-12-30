"""OS- and language-neutral text-to-speech backends.

Two providers are supported, both cross-platform and not tied to any language:

- ``kokoro``: local, in-process Kokoro TTS via ``kokoro-onnx`` and ONNX
  Runtime. Uses the best available GPU execution provider first (CUDA, ROCm,
  CoreML, DirectML, OpenVINO, QNN) and falls back to CPU automatically if no
  GPU provider is available or GPU initialization/inference fails. Works on
  Windows, Linux, and macOS. Requires the optional ``tts`` (CPU) or
  ``tts-gpu`` (CUDA) extra plus the Kokoro model files (downloaded once).
- ``speech-api``: any OpenAI-compatible ``POST /v1/audio/speech`` server (for
  example Kokoro-FastAPI, hangry-labs kokoroTTS, Ollama's ``phonon`` speech
  model, or a hosted endpoint). Only needs an HTTP client.

Long text is split into sentence-ish chunks and WAV chunks are concatenated so
transcripts of any length work with every speech server.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx

from .config import Profile
from .constants import (
    KOKORO_DOWNLOAD_URLS,
    KOKORO_MODEL_FILENAME,
    KOKORO_MODEL_PATH_ENV,
    KOKORO_PROVIDER_ENV,
    KOKORO_VOICES_FILENAME,
    KOKORO_VOICES_PATH_ENV,
    SPEECH_API_CHUNK_CHARS,
    SPEECH_API_TIMEOUT_SECONDS,
)

logger = logging.getLogger(__name__)

# Kokoro v1.0 voice prefixes -> language tag (first letter of the voice name).
_KOKORO_LANG_BY_VOICE_PREFIX: Final[dict[str, str]] = {
    "a": "en-us",
    "b": "en-gb",
    "e": "es",
    "f": "fr-fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-br",
    "z": "zh",
}
# Accepted language aliases (BCP-47-ish tags and Kokoro's single-letter codes).
# Unknown tags are passed through unchanged so newer Kokoro languages work.
_KOKORO_LANG_ALIASES: Final[dict[str, str]] = {
    "a": "en-us",
    "en": "en-us",
    "en-us": "en-us",
    "b": "en-gb",
    "en-gb": "en-gb",
    "e": "es",
    "es": "es",
    "f": "fr-fr",
    "fr": "fr-fr",
    "fr-fr": "fr-fr",
    "h": "hi",
    "hi": "hi",
    "i": "it",
    "it": "it",
    "j": "ja",
    "ja": "ja",
    "p": "pt-br",
    "pt": "pt-br",
    "pt-br": "pt-br",
    "z": "zh",
    "zh": "zh",
    "zh-cn": "zh",
}

# Sentence-ish boundary characters across scripts (Latin, CJK, ellipsis...).
_SENTENCE_SPLIT_RE: Final = re.compile(r"(?<=[.!?。！？…；;\n])")

# ONNX Runtime execution providers tried in order for local Kokoro TTS.
# TensorRT is intentionally omitted: kokoro-onnx notes it cannot infer this
# model's shapes and fails to load it. It can still be requested explicitly
# through ONNX_PROVIDER.
_KOKORO_CPU_PROVIDER: Final = "CPUExecutionProvider"
_KOKORO_GPU_PROVIDERS: Final[tuple[str, ...]] = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
    "CoreMLExecutionProvider",
    "DmlExecutionProvider",
    "OpenVINOExecutionProvider",
    "QNNExecutionProvider",
)
_KOKORO_PROVIDER_ALIASES: Final[dict[str, str]] = {
    "cpu": _KOKORO_CPU_PROVIDER,
    "cuda": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "qnn": "QNNExecutionProvider",
}


class TTSError(RuntimeError):
    """Raised when speech synthesis cannot be completed."""


# --------------------------------------------------------------------------- #
# Text chunking (language-neutral, shared by HTTP providers)                  #
# --------------------------------------------------------------------------- #


def split_text(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` characters.

    Splits on newlines and common sentence terminators (including CJK
    punctuation) where possible, falling back to hard character splits for
    unbroken text. Concatenating the returned chunks reproduces ``text``.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if len(text) <= max_chars:
        return [text]

    pieces = [piece for piece in _SENTENCE_SPLIT_RE.split(text) if piece]
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        while len(piece) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(piece[:max_chars])
            piece = piece[max_chars:]
        if len(current) + len(piece) > max_chars:
            chunks.append(current)
            current = piece
        else:
            current += piece
    if current:
        chunks.append(current)
    return chunks or [text]


# --------------------------------------------------------------------------- #
# Kokoro voice/language resolution                                            #
# --------------------------------------------------------------------------- #


def resolve_kokoro_lang(lang: str | None, voice: str | None) -> str:
    """Resolve a Kokoro language tag from an explicit ``lang`` or voice name.

    ``lang`` may be a BCP-47 style tag (``en-gb``, ``fr``, ``pt-br``, ...) or a
    Kokoro single-letter code (``a``, ``b``, ...). Unknown tags are passed
    through so newer Kokoro languages work without code changes. When ``lang``
    is omitted the language is inferred from the Kokoro voice prefix.
    """
    if lang is not None and lang.strip():
        normalized = lang.strip().lower().replace("_", "-")
        if normalized in _KOKORO_LANG_ALIASES:
            return _KOKORO_LANG_ALIASES[normalized]
        base = normalized.split("-", 1)[0]
        if base in _KOKORO_LANG_ALIASES:
            return _KOKORO_LANG_ALIASES[base]
        return normalized

    if voice is not None and voice.strip():
        prefix = voice.strip().lower()[:1]
        if prefix in _KOKORO_LANG_BY_VOICE_PREFIX:
            return _KOKORO_LANG_BY_VOICE_PREFIX[prefix]

    if voice is not None and voice.strip():
        raise TTSError(
            f"Could not infer the language for voice {voice!r}; "
            "set 'lang' in the TTS profile (for example 'en-us', 'fr', 'ja')."
        )
    raise TTSError("Kokoro TTS requires a 'voice' and/or a 'lang' setting.")


# --------------------------------------------------------------------------- #
# WAV helpers                                                                 #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class _WavInfo:
    channels: int
    sample_width: int
    frame_rate: int


def _parse_wav(data: bytes) -> tuple[_WavInfo, bytes]:
    """Parse RIFF/WAVE bytes, tolerating streamed headers with unknown length."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise TTSError("Speech server did not return WAV audio.")

    info: _WavInfo | None = None
    pcm: bytes | None = None
    pos = 12
    while pos + 8 <= len(data):
        chunk_id = data[pos : pos + 4]
        chunk_size = int.from_bytes(data[pos + 4 : pos + 8], "little")
        start = pos + 8
        end = start + chunk_size
        if chunk_id == b"fmt " and chunk_size >= 16:
            format_tag = int.from_bytes(data[start : start + 2], "little")
            channels = int.from_bytes(data[start + 2 : start + 4], "little")
            frame_rate = int.from_bytes(data[start + 4 : start + 8], "little")
            bits = int.from_bytes(data[start + 14 : start + 16], "little")
            if format_tag == 0xFFFE and chunk_size >= 40:
                # WAVE_FORMAT_EXTENSIBLE: check the PCM sub-format GUID.
                format_tag = int.from_bytes(data[start + 24 : start + 26], "little")
            if format_tag != 1:
                raise TTSError(
                    f"Unsupported WAV encoding (format tag {format_tag}); expected PCM."
                )
            if channels <= 0 or frame_rate <= 0 or bits <= 0 or bits % 8 != 0:
                raise TTSError("Speech server returned an invalid WAV header.")
            info = _WavInfo(channels, bits // 8, frame_rate)
        elif chunk_id == b"data":
            # Streamed WAVs (notably Ollama) may declare an unknown length.
            if chunk_size in (0, 0xFFFFFFFF) or chunk_size > len(data) - start:
                pcm = data[start:]
            else:
                pcm = data[start:end]
            break
        if chunk_size <= 0 or chunk_size == 0xFFFFFFFF or end <= pos:
            break
        pos = end + (chunk_size & 1)  # RIFF chunks are word-aligned.

    if info is None or pcm is None:
        raise TTSError("Speech server returned incomplete WAV audio.")
    return info, pcm


def _write_wav(path: Path, info: _WavInfo, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(info.channels)
        wav_file.setsampwidth(info.sample_width)
        wav_file.setframerate(info.frame_rate)
        wav_file.writeframes(pcm)


# --------------------------------------------------------------------------- #
# speech-api provider (OpenAI-compatible /v1/audio/speech)                     #
# --------------------------------------------------------------------------- #


def _post_speech(url: str, payload: dict[str, Any], headers: dict[str, str]) -> bytes:
    """POST one speech request and return the response body."""
    try:
        response = httpx.post(
            url,
            json=payload,
            headers=headers,
            timeout=SPEECH_API_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text.strip()[:500]
        suffix = f": {detail}" if detail else ""
        raise TTSError(
            f"Speech API at {url} returned HTTP {exc.response.status_code}{suffix}"
        ) from exc
    except httpx.HTTPError as exc:
        raise TTSError(f"Could not reach speech API at {url}: {exc}") from exc
    return response.content


def _synthesize_speech_api(
    profile: Profile,
    text: str,
    output: Path,
    voice: str | None,
    speed: float,
) -> Path:
    assert profile.base_url is not None  # validated in config.py
    url = profile.base_url.rstrip("/") + "/audio/speech"
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if profile.api_key_env is not None:
        token = os.environ.get(profile.api_key_env)
        if not token:
            raise TTSError(
                f"Environment variable {profile.api_key_env!r} (api_key_env) is not set."
            )
        headers["Authorization"] = f"Bearer {token}"

    wav_info: _WavInfo | None = None
    pcm_parts: list[bytes] = []
    for chunk in split_text(text, SPEECH_API_CHUNK_CHARS):
        if not chunk.strip():
            continue
        payload: dict[str, Any] = {
            "model": profile.model_name,
            "input": chunk,
            "response_format": "wav",
        }
        if voice:
            payload["voice"] = voice
        if speed != 1.0:
            payload["speed"] = speed
        chunk_info, chunk_pcm = _parse_wav(_post_speech(url, payload, headers))
        if wav_info is None:
            wav_info = chunk_info
        elif chunk_info != wav_info:
            raise TTSError(
                "Speech server returned WAV chunks with mismatched audio parameters."
            )
        pcm_parts.append(chunk_pcm)

    if wav_info is None:
        raise TTSError("Text to speak is empty.")
    _write_wav(output, wav_info, b"".join(pcm_parts))
    return output


# --------------------------------------------------------------------------- #
# kokoro provider (local, in-process via kokoro-onnx)                          #
# --------------------------------------------------------------------------- #


def _import_kokoro_onnx() -> Any:
    try:
        return importlib.import_module("kokoro_onnx")
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise TTSError(
            "The local Kokoro backend needs the optional 'tts' extra. Install it "
            "with `uv sync --extra tts` (or `pip install kokoro-onnx soundfile`), "
            "or use a 'speech-api' profile instead."
        ) from exc


def _import_soundfile() -> Any:
    try:
        return importlib.import_module("soundfile")
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise TTSError(
            "The local Kokoro backend needs the optional 'tts' extra. Install it "
            "with `uv sync --extra tts` (or `pip install kokoro-onnx soundfile`), "
            "or use a 'speech-api' profile instead."
        ) from exc


def _import_onnxruntime() -> Any:
    try:
        return importlib.import_module("onnxruntime")
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise TTSError(
            "The local Kokoro backend needs the optional 'tts' extra. Install it "
            "with `uv sync --extra tts` (or `uv sync --extra tts-gpu` for CUDA), "
            "or use a 'speech-api' profile instead."
        ) from exc


def _default_kokoro_dir() -> Path:
    """Return the per-user Kokoro cache directory for the current OS.

    Model files are never stored in the repository; they live in the user's
    platform cache directory:

    - Windows: ``%LOCALAPPDATA%\\agent-launcher\\kokoro``
    - macOS:   ``~/Library/Caches/agent-launcher/kokoro``
    - Linux/other: ``$XDG_CACHE_HOME/agent-launcher/kokoro``
      (default ``~/.cache/agent-launcher/kokoro``)
    """
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "agent-launcher" / "kokoro"
        return Path.home() / "AppData" / "Local" / "agent-launcher" / "kokoro"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "agent-launcher" / "kokoro"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    return base / "agent-launcher" / "kokoro"


def _download_file(url: str, destination: Path) -> None:
    """Download ``url`` to ``destination`` atomically (via a temp file)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(destination.name + ".part")
    logger.info("Downloading %s -> %s", url, destination)
    try:
        with (
            httpx.stream(
                "GET",
                url,
                follow_redirects=True,
                timeout=SPEECH_API_TIMEOUT_SECONDS,
            ) as response,
            temp_path.open("wb") as handle,
        ):
            response.raise_for_status()
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                handle.write(chunk)
        os.replace(temp_path, destination)
    except httpx.HTTPError as exc:
        temp_path.unlink(missing_ok=True)
        raise TTSError(f"Could not download {url}: {exc}") from exc
    except OSError as exc:
        temp_path.unlink(missing_ok=True)
        raise TTSError(
            f"Could not save downloaded Kokoro file to {destination}: {exc}"
        ) from exc


def _resolve_kokoro_paths(profile: Profile) -> tuple[Path, Path]:
    """Resolve Kokoro model/voices files, auto-downloading defaults per OS.

    Explicit paths (profile fields or environment variables) must already
    exist. The default per-OS cache location is populated automatically on
    first use from the official kokoro-onnx release URLs.
    """
    base = _default_kokoro_dir()
    model_override = profile.model_path or os.environ.get(KOKORO_MODEL_PATH_ENV)
    voices_override = profile.voices_path or os.environ.get(KOKORO_VOICES_PATH_ENV)
    model_path = (
        Path(model_override).expanduser()
        if model_override
        else base / KOKORO_MODEL_FILENAME
    )
    voices_path = (
        Path(voices_override).expanduser()
        if voices_override
        else base / KOKORO_VOICES_FILENAME
    )

    targets = (
        (model_path, model_override is not None, KOKORO_DOWNLOAD_URLS[0]),
        (voices_path, voices_override is not None, KOKORO_DOWNLOAD_URLS[1]),
    )
    for path, is_explicit, url in targets:
        if path.is_file():
            continue
        if is_explicit:
            raise TTSError(
                f"Kokoro file was not found at the configured path: {path}. "
                f"Download it from {url} or unset the override to let the "
                "launcher download it automatically into "
                f"{base}."
            )
        _download_file(url, path)
    return model_path, voices_path


def _canonical_provider(raw_name: str, available: list[str]) -> str:
    name = raw_name.strip()
    if not name:
        return ""
    alias = _KOKORO_PROVIDER_ALIASES.get(name.lower())
    if alias:
        return alias
    for provider in (*available, *_KOKORO_GPU_PROVIDERS):
        if provider.lower() == name.lower():
            return provider
    return name


def _with_cpu_fallback(providers: list[str]) -> list[str]:
    ordered = [p for p in providers if p != _KOKORO_CPU_PROVIDER]
    ordered.append(_KOKORO_CPU_PROVIDER)
    return ordered


def _kokoro_provider_candidates(onnxruntime: Any) -> list[str]:
    """Return execution providers in priority order (GPU first, CPU last).

    An ONNX_PROVIDER override (comma-separated names or short aliases such as
    ``cpu``/``cuda``/``coreml``) wins when available. Otherwise the first
    available accelerated provider is selected, followed by CPU for fallback
    when no GPU provider exists at all.
    """
    try:
        available = list(onnxruntime.get_available_providers())
    except Exception as exc:  # noqa: BLE001 - fall back to CPU on any ORT error
        logger.warning("Could not query ONNX Runtime providers: %s", exc)
        return [_KOKORO_CPU_PROVIDER]
    available_set = set(available)

    requested = os.environ.get(KOKORO_PROVIDER_ENV, "").strip()
    if requested:
        selected: list[str] = []
        for raw_name in requested.split(","):
            name = _canonical_provider(raw_name, available)
            if not name:
                continue
            if name in available_set:
                if name not in selected:
                    selected.append(name)
            else:
                logger.warning(
                    "%s=%s is not available in this ONNX Runtime build "
                    "(available: %s); ignoring it.",
                    KOKORO_PROVIDER_ENV,
                    name,
                    ", ".join(available) or "<none>",
                )
        if selected:
            return _with_cpu_fallback(selected)
        logger.warning(
            "No requested %s provider is available; using automatic "
            "GPU-first selection.",
            KOKORO_PROVIDER_ENV,
        )

    for provider in _KOKORO_GPU_PROVIDERS:
        if provider in available_set:
            return _with_cpu_fallback([provider])
    return [_KOKORO_CPU_PROVIDER]


def _preload_kokoro_gpu_dlls(onnxruntime: Any, providers: list[str]) -> None:
    """Preload pip-installed CUDA/cuDNN DLLs before initializing CUDA."""
    if "CUDAExecutionProvider" not in providers:
        return
    preload = getattr(onnxruntime, "preload_dlls", None)
    if not callable(preload):
        return
    try:
        preload(cuda=True, cudnn=True)
    except Exception as exc:  # noqa: BLE001 - DLL preload is best effort
        logger.debug("ONNX Runtime GPU DLL preload failed: %s", exc)


def _session_providers(session: Any, default: list[str]) -> list[str]:
    get_providers = getattr(session, "get_providers", None)
    if callable(get_providers):
        try:
            active = list(get_providers())
            if active:
                return active
        except Exception as exc:  # noqa: BLE001 - fall back to requested list
            logger.debug("Could not read active ONNX Runtime providers: %s", exc)
    return list(default)


def _build_kokoro(
    onnxruntime: Any,
    kokoro_module: Any,
    model_path: Path,
    voices_path: Path,
) -> tuple[Any, list[str]]:
    """Create a Kokoro instance on GPU if possible, otherwise on CPU."""
    providers = _kokoro_provider_candidates(onnxruntime)
    _preload_kokoro_gpu_dlls(onnxruntime, providers)
    try:
        session = onnxruntime.InferenceSession(
            str(model_path), providers=providers
        )
    except Exception as exc:
        if providers == [_KOKORO_CPU_PROVIDER]:
            raise TTSError(f"Could not load Kokoro model on CPU: {exc}") from exc
        logger.warning(
            "Could not initialize Kokoro on %s (%s); falling back to CPU.",
            ", ".join(providers),
            exc,
        )
        try:
            session = onnxruntime.InferenceSession(
                str(model_path), providers=[_KOKORO_CPU_PROVIDER]
            )
        except Exception as cpu_exc:
            raise TTSError(
                f"Could not load Kokoro model on CPU: {cpu_exc}"
            ) from cpu_exc

    active = _session_providers(session, providers)
    logger.info("Kokoro execution providers: %s", ", ".join(active))
    try:
        kokoro = kokoro_module.Kokoro.from_session(session, str(voices_path))
    except Exception as exc:
        raise TTSError(f"Could not initialize Kokoro: {exc}") from exc
    return kokoro, active


def _synthesize_kokoro(
    profile: Profile,
    text: str,
    output: Path,
    voice: str | None,
    speed: float,
    lang_override: str | None,
) -> Path:
    if not voice:
        raise TTSError(
            "The local Kokoro backend requires a 'voice' "
            "(set it in the TTS profile or pass one at synthesis time)."
        )
    lang = resolve_kokoro_lang(lang_override or profile.lang, voice)
    model_path, voices_path = _resolve_kokoro_paths(profile)
    kokoro_module = _import_kokoro_onnx()
    soundfile_module = _import_soundfile()
    onnxruntime = _import_onnxruntime()

    kokoro, active_providers = _build_kokoro(
        onnxruntime, kokoro_module, model_path, voices_path
    )
    try:
        samples, sample_rate = kokoro.create(
            text, voice=voice, speed=speed, lang=lang
        )
    except Exception as exc:
        if active_providers == [_KOKORO_CPU_PROVIDER]:
            raise TTSError(f"Kokoro synthesis failed on CPU: {exc}") from exc
        logger.warning(
            "Kokoro synthesis failed on %s (%s); retrying on CPU.",
            ", ".join(active_providers),
            exc,
        )
        try:
            cpu_session = onnxruntime.InferenceSession(
                str(model_path), providers=[_KOKORO_CPU_PROVIDER]
            )
            kokoro_cpu = kokoro_module.Kokoro.from_session(
                cpu_session, str(voices_path)
            )
            samples, sample_rate = kokoro_cpu.create(
                text, voice=voice, speed=speed, lang=lang
            )
        except Exception as cpu_exc:
            raise TTSError(f"Kokoro synthesis failed: {cpu_exc}") from cpu_exc

    output.parent.mkdir(parents=True, exist_ok=True)
    soundfile_module.write(str(output), samples, sample_rate)
    return output


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #


def synthesize(
    profile: Profile,
    text: str,
    output_path: str | Path,
    *,
    voice: str | None = None,
    speed: float | None = None,
    lang: str | None = None,
) -> Path:
    """Synthesize ``text`` to ``output_path`` using a TTS ``profile``.

    ``voice``/``speed``/``lang`` override the profile defaults when provided.
    Raises :class:`TTSError` on invalid input or backend failures.
    """
    if profile.kind != "tts":
        raise TTSError(
            f"Profile {profile.key!r} is not a TTS profile (kind={profile.kind!r})."
        )
    if not text or not text.strip():
        raise TTSError("Text to speak is empty.")

    resolved_voice = voice if voice is not None else profile.voice
    resolved_speed = speed if speed is not None else profile.speed
    if resolved_speed <= 0:
        raise TTSError("Speech speed must be positive.")

    output = Path(output_path).expanduser()
    if profile.provider == "kokoro":
        return _synthesize_kokoro(
            profile, text, output, resolved_voice, resolved_speed, lang
        )
    if profile.provider == "speech-api":
        return _synthesize_speech_api(
            profile, text, output, resolved_voice, resolved_speed
        )
    raise TTSError(f"Unsupported TTS provider: {profile.provider!r}.")


__all__ = [
    "TTSError",
    "resolve_kokoro_lang",
    "split_text",
    "synthesize",
]
