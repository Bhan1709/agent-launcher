"""Tests for the NVIDIA proxy lifecycle helpers."""

from __future__ import annotations

from typing import Any

from agent import proxy


class _FakeProcess:
    def __init__(self, alive: bool = True) -> None:
        self.returncode: int | None = None if alive else 0
        self.terminated = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True


def _patch_health(monkeypatch: Any, payload: dict[str, Any] | None) -> None:
    monkeypatch.setattr(proxy, "proxy_health", lambda: payload)


def test_proxy_health_returns_none_on_connection_error(monkeypatch: Any) -> None:
    def raise_http_error(*_args: Any, **_kwargs: Any) -> Any:
        raise proxy.httpx.ConnectError("refused")

    monkeypatch.setattr(proxy.httpx, "get", raise_http_error)
    assert proxy.proxy_health() is None


def test_request_proxy_stop_not_running(monkeypatch: Any) -> None:
    _patch_health(monkeypatch, None)
    monkeypatch.setattr(proxy, "port_in_use", lambda: False)
    assert proxy.request_proxy_stop().status == "not-running"


def test_request_proxy_stop_port_blocked(monkeypatch: Any) -> None:
    _patch_health(monkeypatch, None)
    monkeypatch.setattr(proxy, "port_in_use", lambda: True)
    assert proxy.request_proxy_stop().status == "port-blocked"


def test_request_proxy_stop_stopped(monkeypatch: Any) -> None:
    payloads = [{"service": "nvidia-proxy", "pid": 1234}, None]
    monkeypatch.setattr(proxy, "proxy_health", lambda: payloads.pop(0))
    monkeypatch.setattr(proxy.os, "kill", lambda pid, sig: None)
    monkeypatch.setattr(proxy.time, "sleep", lambda _s: None)
    outcome = proxy.request_proxy_stop()
    assert outcome.status == "stopped"
    assert outcome.pid == 1234


def test_request_proxy_stop_invalid_pid(monkeypatch: Any) -> None:
    _patch_health(monkeypatch, {"service": "nvidia-proxy", "pid": 0})
    assert proxy.request_proxy_stop().status == "invalid-pid"


def test_ensure_proxy_running_reuses_healthy_proxy(monkeypatch: Any) -> None:
    _patch_health(monkeypatch, {"service": "nvidia-proxy", "pid": 1})
    started: list[bool] = []
    monkeypatch.setattr(proxy, "start_proxy", lambda: started.append(True))

    assert proxy.ensure_proxy_running() is True
    assert started == []


def test_ensure_proxy_running_refuses_blocked_port(monkeypatch: Any) -> None:
    _patch_health(monkeypatch, None)
    monkeypatch.setattr(proxy, "port_in_use", lambda: True)
    started: list[bool] = []
    monkeypatch.setattr(proxy, "start_proxy", lambda: started.append(True))

    assert proxy.ensure_proxy_running() is False
    assert started == []


def test_ensure_proxy_running_starts_and_detaches(monkeypatch: Any) -> None:
    # Not healthy at the first check; wait_for_proxy reports success after the
    # start, so the spawned proxy is kept and detached.
    monkeypatch.setattr(proxy, "proxy_health", lambda: None)
    monkeypatch.setattr(proxy, "port_in_use", lambda: False)
    monkeypatch.setattr(proxy, "wait_for_proxy", lambda: True)
    fake = _FakeProcess()
    monkeypatch.setattr(proxy, "start_proxy", lambda: fake)

    assert proxy.ensure_proxy_running() is True
    assert fake.returncode == 0  # detached, not terminated
    assert fake.terminated is False


def test_ensure_proxy_running_terminates_failed_start(monkeypatch: Any) -> None:
    _patch_health(monkeypatch, None)
    monkeypatch.setattr(proxy, "port_in_use", lambda: False)
    monkeypatch.setattr(proxy, "wait_for_proxy", lambda: False)
    fake = _FakeProcess()
    monkeypatch.setattr(proxy, "start_proxy", lambda: fake)

    assert proxy.ensure_proxy_running() is False
    assert fake.terminated is True


def _patch_popen(monkeypatch: Any) -> list[tuple[list[str], dict[str, Any]]]:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    class FakePopen:
        def __class_getitem__(cls, _item: Any) -> type[FakePopen]:
            return cls

        def __init__(self, command: list[str], **kwargs: Any) -> None:
            calls.append((command, kwargs))

    monkeypatch.setattr(proxy.subprocess, "Popen", FakePopen)
    return calls


def test_start_proxy_spawns_module_in_source(monkeypatch: Any, tmp_path: Any) -> None:
    monkeypatch.delattr(proxy.sys, "frozen", raising=False)
    calls = _patch_popen(monkeypatch)
    monkeypatch.setattr(proxy, "proxy_log_path", lambda: tmp_path / "proxy.log")

    proxy.start_proxy()

    command, kwargs = calls[0]
    assert command == [proxy.sys.executable, "-m", proxy.PROXY_MODULE]
    assert proxy.PROXY_CHILD_ENV not in kwargs["env"]


def test_start_proxy_respawns_frozen_executable(
    monkeypatch: Any, tmp_path: Any
) -> None:
    monkeypatch.setattr(proxy.sys, "frozen", True, raising=False)
    calls = _patch_popen(monkeypatch)
    monkeypatch.setattr(proxy, "proxy_log_path", lambda: tmp_path / "proxy.log")

    proxy.start_proxy()

    command, kwargs = calls[0]
    assert command == [proxy.sys.executable]
    assert kwargs["env"][proxy.PROXY_CHILD_ENV] == "1"
