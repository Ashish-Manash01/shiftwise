"""Shared fixtures. Every test runs with real network access blocked."""

from __future__ import annotations

import ipaddress
import socket
from pathlib import Path

import httpx
import pytest

from shiftwise.config import Config, ProviderConfig
from shiftwise.core.models import Message, ModelOutput, TestCase

FIXTURES = Path(__file__).parent / "fixtures"


class NetworkBlockedError(RuntimeError):
    pass


def _is_loopback(address: object) -> bool:
    host = address[0] if isinstance(address, tuple) else address
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return str(host) in ("localhost",)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that tries to make a real HTTP request or a non-loopback connection.

    Loopback sockets stay allowed because asyncio on Windows uses them internally.
    """

    def blocked_sync(self, request):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError(f"Network access blocked in tests: {request.url}")

    async def blocked_async(self, request):  # type: ignore[no-untyped-def]
        raise NetworkBlockedError(f"Network access blocked in tests: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked_sync)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked_async)

    real_connect = socket.socket.connect

    def guarded_connect(self, address):  # type: ignore[no-untyped-def]
        if self.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address):
            raise NetworkBlockedError(f"Network access blocked in tests: {address}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty project directory set as the working directory."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def mock_config(tmp_path: Path) -> Config:
    """A config using only the MockProvider."""
    return Config(
        base_dir=tmp_path,
        models={
            "from": "mock/gold",
            "to": "mock/gold",
            "judge": "mock/judge",
            "fixer": "mock/fixer",
            "embedding": "mock/embed",
        },
        providers={"mock": ProviderConfig(type="mock")},
    )


def make_case(
    prompt_id: str = "p1",
    user: str = "hello",
    system: str | None = "You are helpful.",
    expected: str | None = None,
    baseline: str | None = None,
    **kw: object,
) -> TestCase:
    """Build a TestCase quickly."""
    msgs = []
    if system is not None:
        msgs.append(Message(role="system", content=system))
    msgs.append(Message(role="user", content=user))
    bo = ModelOutput(text=baseline, source="log") if baseline is not None else None
    return TestCase(
        prompt_id=prompt_id, messages=msgs, expected_output=expected, baseline_output=bo, **kw
    )  # type: ignore[arg-type]
