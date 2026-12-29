"""Entry point for PyInstaller-built standalone executables.

The frozen ``agent`` executable uses this instead of the console-script shim
so it can also re-spawn itself to run the NVIDIA proxy child process.
"""

from __future__ import annotations

import os

from agent.constants import PROXY_CHILD_ENV


def main() -> int:
    """Run the internal proxy child or the normal CLI."""
    if os.environ.get(PROXY_CHILD_ENV) == "1":
        from agent.nvidia_proxy import run

        run()
        return 0

    from agent.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
