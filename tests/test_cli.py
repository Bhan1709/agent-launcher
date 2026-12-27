"""CLI-level regression tests for reliable exit codes."""

from __future__ import annotations

from typing import Any

from typer.testing import CliRunner

from agent import cli
from agent.proxy import ProxyStopOutcome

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
