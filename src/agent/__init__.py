"""Standalone OpenCode agent launcher.

Bundles model profiles (Ollama + NVIDIA), a rate-limiting NVIDIA proxy, a
conversation-context monitor, and a language-agnostic interface for other
projects: an ``agent`` CLI and a local HTTP API (``agent serve``).

Extracted from the Ren'Py photoreal VN converter's ``src/agent`` package so it
can be consumed from any project, in any language.
"""

from __future__ import annotations

from .config import ConfigError, Profile, load_profile, load_profiles

__version__ = "0.2.0"

__all__ = [
    "ConfigError",
    "Profile",
    "__version__",
    "load_profile",
    "load_profiles",
]
