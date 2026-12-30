"""Build a self-contained ``agent`` executable and its release archive.

The archive contains a single top-level ``agent/`` directory with the native
executable (``agent`` / ``agent.exe``) and PyInstaller's ``_internal`` support
files, so ``mise``'s GitHub backend can install it directly.

The standalone build bundles the GPU-first TTS runtime: ``onnxruntime-gpu`` with
its pip-installed CUDA/cuDNN libraries on Windows x64 and Linux, and the stock
``onnxruntime`` with CoreML on macOS Apple Silicon. Local Kokoro still falls
back to CPU on machines without a usable GPU.

Requires the optional ``tts-gpu`` extra and PyInstaller in the active
environment::

    uv run --extra tts-gpu --with "pyinstaller>=6.15" python scripts/build_standalone.py
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[1]
ENTRYPOINT: Final = ROOT / "scripts" / "standalone_entry.py"
PACKAGED_DATA: Final = (
    (ROOT / "src" / "agent" / "config.json", "agent"),
    (ROOT / "src" / "agent" / "Modelfiles", "agent/Modelfiles"),
)
# These packages are imported dynamically or load data/binaries relative to
# their package directory, so PyInstaller needs them collected explicitly.
COLLECT_ALL_PACKAGES: Final = (
    "kokoro_onnx",
    "espeakng_loader",
    "onnxruntime",
    "soundfile",
    "_soundfile_data",
    "phonemizer",
)


def _read_version() -> str:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return str(pyproject["project"]["version"])


def _platform_target() -> tuple[str, str]:
    """Return ``(os_name, arch)`` using mise's asset naming tokens."""
    os_name = {
        "windows": "windows",
        "linux": "linux",
        "darwin": "macos",
    }.get(platform.system().lower())
    if os_name is None:
        raise SystemExit(f"Unsupported operating system: {platform.system()}")

    arch = {
        "amd64": "x64",
        "x86_64": "x64",
        "arm64": "arm64",
        "aarch64": "arm64",
    }.get(platform.machine().lower())
    if arch is None:
        raise SystemExit(f"Unsupported CPU architecture: {platform.machine()}")
    return os_name, arch


def _verify_gpu_runtime() -> None:
    """Fail early if the build environment does not have the GPU runtime."""
    import onnxruntime

    providers = set(onnxruntime.get_available_providers())
    system = platform.system().lower()
    machine = platform.machine().lower()
    if (system == "windows" and machine == "amd64") or (
        system == "linux" and machine in ("x86_64", "amd64", "aarch64", "arm64")
    ):
        if "CUDAExecutionProvider" not in providers:
            raise SystemExit(
                "The standalone build needs the GPU ONNX Runtime (CUDA). "
                "Build with `uv run --extra tts-gpu --with \"pyinstaller>=6.15\" "
                "python scripts/build_standalone.py` instead of the CPU `tts` "
                f"extra. Available providers: {sorted(providers)}"
            )
    elif (
        system == "darwin"
        and machine in ("arm64", "aarch64")
        and "CoreMLExecutionProvider" not in providers
    ):
        raise SystemExit(
            "The macOS arm64 standalone build needs CoreML support in "
            f"onnxruntime. Available providers: {sorted(providers)}"
        )


def _copy_nvidia_runtime(app_dir: Path) -> None:
    """Copy pip-installed CUDA/cuDNN libraries next to onnxruntime.

    ``onnxruntime.preload_dlls()`` looks for ``../nvidia`` relative to the
    ``onnxruntime`` package directory, both in a venv and in a frozen
    PyInstaller onedir build (``_internal/onnxruntime`` -> ``_internal/nvidia``).
    Only the runtime library directory (``bin`` on Windows, ``lib`` on Linux)
    is copied; headers and other package assets are not needed.
    """
    spec = importlib.util.find_spec("onnxruntime")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("onnxruntime is not installed in the build environment")
    site_packages = Path(next(iter(spec.submodule_search_locations))).resolve().parent
    nvidia_root = site_packages / "nvidia"
    if not nvidia_root.is_dir():
        # macOS/CPU builds (and CPU-only fallback bundles) have no nvidia wheels.
        return

    runtime_dir = "bin" if platform.system().lower() == "windows" else "lib"
    destination_root = app_dir / "_internal" / "nvidia"
    copied_bytes = 0
    for package_dir in sorted(nvidia_root.iterdir()):
        source = package_dir / runtime_dir
        if not package_dir.is_dir() or not source.is_dir():
            continue
        destination = destination_root / package_dir.name / runtime_dir
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination, dirs_exist_ok=True)
        copied_bytes += sum(
            path.stat().st_size for path in destination.rglob("*") if path.is_file()
        )
    if copied_bytes == 0:
        raise SystemExit(
            f"No NVIDIA CUDA/cuDNN runtime libraries found under {nvidia_root}"
        )
    print(
        f"Bundled NVIDIA CUDA/cuDNN runtime libraries "
        f"({copied_bytes / (1024 * 1024):.1f} MiB)"
    )


def _run_pyinstaller(build_root: Path, dist_dir: Path) -> Path:
    _verify_gpu_runtime()
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "agent",
        "--paths",
        str(ROOT / "src"),
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(build_root / "work"),
        "--specpath",
        str(build_root),
        "--hidden-import",
        "kokoro_onnx",
        "--hidden-import",
        "soundfile",
    ]
    for source, destination in PACKAGED_DATA:
        command.extend(
            ["--add-data", f"{source}{os.pathsep}{destination}"]
        )
    for package in COLLECT_ALL_PACKAGES:
        command.extend(["--collect-all", package])
    command.append(str(ENTRYPOINT))

    subprocess.run(command, cwd=ROOT, check=True)
    app_dir = dist_dir / "agent"
    if not app_dir.is_dir():
        raise SystemExit(f"PyInstaller did not produce {app_dir}")
    return app_dir


def _create_zip(app_dir: Path, archive: Path) -> None:
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zip_file:
        for path in sorted(app_dir.rglob("*")):
            if path.is_file():
                arcname = Path(app_dir.name) / path.relative_to(app_dir)
                zip_file.write(path, arcname.as_posix())


def _create_tar_gz(app_dir: Path, archive: Path) -> None:
    with tarfile.open(archive, "w:gz") as tar_file:
        tar_file.add(app_dir, arcname=app_dir.name, recursive=True)


def build(out_dir: Path) -> Path:
    """Build the standalone executable and package it into ``out_dir``."""
    version = _read_version()
    os_name, arch = _platform_target()
    archive_ext = "zip" if os_name == "windows" else "tar.gz"

    build_root = ROOT / "build" / "standalone"
    if build_root.exists():
        shutil.rmtree(build_root)
    build_root.mkdir(parents=True)
    dist_dir = build_root / "dist"
    app_dir = _run_pyinstaller(build_root, dist_dir)
    _copy_nvidia_runtime(app_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    archive = (
        out_dir / f"agent-launcher-{version}-{os_name}-{arch}.{archive_ext}"
    )
    if archive_ext == "zip":
        _create_zip(app_dir, archive)
    else:
        _create_tar_gz(app_dir, archive)
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "dist",
        help="Directory for the release archive (default: dist/).",
    )
    args = parser.parse_args()
    archive = build(args.out_dir.resolve())
    print(f"Built {archive} ({archive.stat().st_size / (1024 * 1024):.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
