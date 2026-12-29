from __future__ import annotations

import asyncio
import hashlib
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import httpx
import pytest

from imgdesc.call_budget import (
    CallBudgetError,
    PersistentCallBudget,
    worst_case_calls_per_asset,
)
from imgdesc.provider_http import (
    BudgetedHTTPTransport,
    FakeHTTPTransport,
    HTTPRequest,
    HTTPResponse,
    HTTPTransportPolicyError,
    RealHTTPTransport,
    RealHTTPTransportConfig,
)
from imgdesc.state import StateStore


def _request(url: str, *, index: int = 0, attempt: int = 1) -> HTTPRequest:
    digest = "sha256:" + hashlib.sha256(str(index).encode()).hexdigest()
    return HTTPRequest(
        method="POST",
        url=url,
        headers={"content-type": "application/json", "x-api-key": "test-placeholder"},
        json_body={"index": index},
        timeout_seconds=1.0,
        run_id="run-budget-test",
        asset_id=digest,
        stage="single",
        attempt=attempt,
        request_identity_sha256=digest,
    )


def test_real_http_transport_fake_post_redirect_limit_and_no_proxy(monkeypatch):
    requests = []

    async def handler(request):
        requests.append(
            {"path": request.url.path, "body": request.content, "headers": request.headers}
        )
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"location": "/target"})
        payload = b"x" * 128 if request.url.path == "/large" else b'{"ok":true}'
        return httpx.Response(200, content=payload)

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    base = "https://provider.invalid"
    config = RealHTTPTransportConfig(
        total_timeout_seconds=2.0,
        max_response_bytes=64,
    )
    transport = RealHTTPTransport(
        config, client_transport=httpx.MockTransport(handler)
    )
    response = asyncio.run(transport.send(_request(base + "/ok")))
    assert response.status_code == 200
    assert response.body == b'{"ok":true}'
    assert json.loads(requests[0]["body"]) == {"index": 0}
    assert transport.identity["tls_verify"] is True
    assert transport.identity["follow_redirects"] is False
    assert transport.identity["trust_env"] is False

    redirected = asyncio.run(transport.send(_request(base + "/redirect", index=1)))
    assert redirected.status_code == 302
    assert [item["path"] for item in requests] == ["/ok", "/redirect"]

    with pytest.raises(HTTPTransportPolicyError, match="byte limit"):
        asyncio.run(transport.send(_request(base + "/large", index=2)))


def test_real_transport_constructor_is_zero_socket_and_total_timeout(monkeypatch):
    def forbidden_socket(*_args, **_kwargs):
        raise AssertionError("constructor attempted a socket")

    monkeypatch.setattr(socket, "create_connection", forbidden_socket)

    async def slow_handler(_request):
        await asyncio.sleep(0.05)
        return httpx.Response(200, content=b"{}")

    config = RealHTTPTransportConfig(
        connect_timeout_seconds=0.1,
        read_timeout_seconds=0.1,
        write_timeout_seconds=0.1,
        pool_timeout_seconds=0.1,
        total_timeout_seconds=0.01,
    )
    transport = RealHTTPTransport(
        config, client_transport=httpx.MockTransport(slow_handler)
    )
    with pytest.raises(TimeoutError):
        asyncio.run(transport.send(_request("https://provider.invalid/v1")))


def test_real_transport_cancellation_cleans_up_and_errors_are_redacted():
    async def cancellation_case():
        started = asyncio.Event()

        async def waiting_handler(_request):
            started.set()
            await asyncio.Event().wait()

        transport = RealHTTPTransport(
            client_transport=httpx.MockTransport(waiting_handler)
        )
        task = asyncio.create_task(
            transport.send(_request("https://provider.invalid/v1"))
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancellation_case())

    async def failing_handler(request):
        raise httpx.ConnectError(
            "must-not-leak-test-placeholder-or-image-base64", request=request
        )

    transport = RealHTTPTransport(
        client_transport=httpx.MockTransport(failing_handler)
    )
    with pytest.raises(OSError) as captured:
        asyncio.run(transport.send(_request("https://provider.invalid/v1")))
    assert "test-placeholder" not in str(captured.value)
    assert "base64" not in str(captured.value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tls_verify": False},
        {"follow_redirects": True},
        {"trust_env": True},
        {"max_response_bytes": 0},
    ],
)
def test_real_transport_policy_cannot_be_relaxed(kwargs):
    with pytest.raises(ValueError):
        RealHTTPTransportConfig(**kwargs)


def test_sqlite_budget_is_concurrency_safe_persistent_and_counts_attempts(tmp_path):
    state_path = tmp_path / "budget.sqlite3"
    run_id = "run-budget-test"
    plan_sha = "sha256:" + ("a" * 64)
    with StateStore(state_path) as state:
        state.configure_call_budget(
            run_id, budget_total=7, evaluation_plan_sha256=plan_sha
        )

    def send(index: int) -> bool:
        with StateStore(state_path) as state:
            budget = PersistentCallBudget(state)
            transport = BudgetedHTTPTransport(
                FakeHTTPTransport([HTTPResponse(200, b"{}")]), budget
            )
            try:
                asyncio.run(
                    transport.send(
                        _request("https://provider.invalid/v1", index=index)
                    )
                )
                return True
            except CallBudgetError:
                return False

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(send, range(20)))
    assert sum(results) == 7

    with StateStore(state_path) as state:
        summary = state.call_budget_summary(run_id)
        assert summary["budget_total"] == 7
        assert summary["budget_reserved"] == 0
        assert summary["budget_used"] == 7
        assert summary["budget_remaining"] == 0
        assert summary["failed_before_send"] == 13
        assert summary["calls_by_stage"] == {"single": 7}
        assert summary["calls_by_attempt"] == {"single": {"1": 7}}

        second_run = "run-reserved-survives-reopen"
        state.configure_call_budget(
            second_run, budget_total=2, evaluation_plan_sha256=plan_sha
        )
        state.reserve_provider_call(
            run_id=second_run,
            asset_id="sha256:" + ("b" * 64),
            stage="probe",
            attempt=1,
            request_identity_sha256="sha256:" + ("c" * 64),
        )
    with StateStore(state_path) as state:
        resumed = state.call_budget_summary(second_run)
        assert resumed["budget_reserved"] == 1
        assert resumed["budget_used"] == 0
        assert resumed["budget_remaining"] == 1


def test_two_stage_projection_reserves_every_retry_attempt():
    assert worst_case_calls_per_asset("single_call", 3) == 3
    assert worst_case_calls_per_asset("two_stage", 3) == 6


def test_budget_summary_separates_stage_attempt_and_failed_before_send(tmp_path):
    state_path = tmp_path / "attempts.sqlite3"
    run_id = "run-stage-attempts"
    plan_sha = "sha256:" + ("e" * 64)
    with StateStore(state_path) as state:
        state.configure_call_budget(
            run_id, budget_total=4, evaluation_plan_sha256=plan_sha
        )
        budget = PersistentCallBudget(state)
        for stage, attempt in (("probe", 1), ("probe", 2), ("gen", 1)):
            request = replace(
                _request("https://provider.invalid/v1"),
                run_id=run_id,
                asset_id="sha256:" + ("f" * 64),
                stage=stage,
                attempt=attempt,
                request_identity_sha256=(
                    "sha256:" + hashlib.sha256(f"{stage}:{attempt}".encode()).hexdigest()
                ),
            )
            asyncio.run(
                BudgetedHTTPTransport(
                    FakeHTTPTransport([HTTPResponse(200, b"{}")]), budget
                ).send(request)
            )
        state.record_failed_before_send(
            run_id=run_id,
            asset_id="sha256:" + ("f" * 64),
            stage="gen",
            attempt=2,
            error_class="CredentialUnavailable",
            error_identity={"key_env_name": "redacted"},
        )
        summary = state.call_budget_summary(run_id)
    assert summary["calls_by_stage"] == {"gen": 1, "probe": 2}
    assert summary["calls_by_attempt"] == {
        "gen": {"1": 1},
        "probe": {"1": 1, "2": 1},
    }
    assert summary["failed_before_send"] == 1
    assert summary["budget_used"] == 3
    assert summary["budget_remaining"] == 1
