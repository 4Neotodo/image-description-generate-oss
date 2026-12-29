"""显式 HTTP 合同、零网络 fake 与默认禁用的真实 transport。

import、构造对象、doctor、mock 与 preflight 都不会建立连接。只有调用方显式
执行 ``send()`` 时，真实 transport 才创建客户端；代理继承、重定向与非 TLS
公网请求一律 fail closed。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from .provider_identity import canonical_json

REAL_HTTP_TRANSPORT_VERSION = "imgdesc-real-http-transport-v0.1"
FAKE_HTTP_TRANSPORT_VERSION = "imgdesc-fake-http-transport-v0.2"


HTTPBody = Mapping[str, Any] | str | bytes | None


@dataclass(frozen=True)
class HTTPRequest:
    method: str
    url: str
    headers: Mapping[str, str]
    json_body: Mapping[str, Any]
    timeout_seconds: float
    run_id: str = ""
    asset_id: str = ""
    stage: str = ""
    attempt: int = 0
    request_identity_sha256: str = ""


@dataclass(frozen=True)
class HTTPResponse:
    status_code: int
    body: HTTPBody
    headers: Mapping[str, str] = field(default_factory=dict)


def response_body_bytes(body: HTTPBody) -> bytes:
    if isinstance(body, bytes):
        return body
    if isinstance(body, str):
        return body.encode("utf-8")
    if isinstance(body, Mapping):
        return canonical_json(dict(body)).encode("utf-8")
    return b""


class HTTPTransport(Protocol):
    identity: Mapping[str, Any]

    async def send(self, request: HTTPRequest) -> HTTPResponse: ...


class HTTPTransportPolicyError(OSError):
    """请求被本地 transport 策略阻断；异常不得携带请求正文或 header。"""


@dataclass(frozen=True)
class RealHTTPTransportConfig:
    connect_timeout_seconds: float = 10.0
    read_timeout_seconds: float = 60.0
    write_timeout_seconds: float = 60.0
    pool_timeout_seconds: float = 10.0
    total_timeout_seconds: float = 75.0
    max_response_bytes: int = 2 * 1024 * 1024
    tls_verify: bool = True
    follow_redirects: bool = False
    trust_env: bool = False
    allow_loopback_http: bool = False

    def __post_init__(self) -> None:
        for name in (
            "connect_timeout_seconds",
            "read_timeout_seconds",
            "write_timeout_seconds",
            "pool_timeout_seconds",
            "total_timeout_seconds",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_response_bytes < 1:
            raise ValueError("max_response_bytes must be positive")
        if self.tls_verify is not True:
            raise ValueError("real HTTP transport requires TLS verification")
        if self.follow_redirects is not False:
            raise ValueError("real HTTP transport forbids implicit redirects")
        if self.trust_env is not False:
            raise ValueError("real HTTP transport forbids proxy inheritance")

    def identity_payload(self) -> dict[str, Any]:
        return {
            "transport_version": REAL_HTTP_TRANSPORT_VERSION,
            "client": "httpx",
            "connect_timeout_seconds": self.connect_timeout_seconds,
            "read_timeout_seconds": self.read_timeout_seconds,
            "write_timeout_seconds": self.write_timeout_seconds,
            "pool_timeout_seconds": self.pool_timeout_seconds,
            "total_timeout_seconds": self.total_timeout_seconds,
            "max_response_bytes": self.max_response_bytes,
            "tls_verify": self.tls_verify,
            "follow_redirects": self.follow_redirects,
            "trust_env": self.trust_env,
            "allow_loopback_http": self.allow_loopback_http,
        }


class RealHTTPTransport:
    """每次 send 显式创建并关闭 async client，不保留隐式网络状态。"""

    def __init__(
        self,
        config: RealHTTPTransportConfig | None = None,
        *,
        client_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or RealHTTPTransportConfig()
        self._client_transport = client_transport
        self.identity = self.config.identity_payload()

    @staticmethod
    def _validate_request(request: HTTPRequest, *, allow_loopback_http: bool) -> None:
        if request.method != "POST":
            raise HTTPTransportPolicyError("real HTTP transport only permits POST")
        parsed = urlsplit(request.url)
        if parsed.username or parsed.password or parsed.fragment:
            raise HTTPTransportPolicyError("request URL contains forbidden components")
        if parsed.scheme == "https" and parsed.hostname:
            return
        if (
            allow_loopback_http
            and parsed.scheme == "http"
            and parsed.hostname in {"127.0.0.1", "::1"}
        ):
            return
        raise HTTPTransportPolicyError("real HTTP transport requires HTTPS")

    async def send(self, request: HTTPRequest) -> HTTPResponse:
        self._validate_request(
            request, allow_loopback_http=self.config.allow_loopback_http
        )
        total_timeout = min(request.timeout_seconds, self.config.total_timeout_seconds)
        if total_timeout <= 0:
            raise HTTPTransportPolicyError("request timeout must be positive")
        timeout = httpx.Timeout(
            connect=min(self.config.connect_timeout_seconds, total_timeout),
            read=min(self.config.read_timeout_seconds, total_timeout),
            write=min(self.config.write_timeout_seconds, total_timeout),
            pool=min(self.config.pool_timeout_seconds, total_timeout),
        )
        encoded_body = canonical_json(dict(request.json_body)).encode("utf-8")

        async def execute() -> HTTPResponse:
            async with httpx.AsyncClient(
                verify=True,
                follow_redirects=False,
                trust_env=False,
                timeout=timeout,
                transport=self._client_transport,
            ) as client:
                async with client.stream(
                    "POST",
                    request.url,
                    headers=dict(request.headers),
                    content=encoded_body,
                ) as response:
                    chunks: list[bytes] = []
                    byte_count = 0
                    async for chunk in response.aiter_bytes():
                        byte_count += len(chunk)
                        if byte_count > self.config.max_response_bytes:
                            raise HTTPTransportPolicyError(
                                "provider response exceeds the configured byte limit"
                            )
                        chunks.append(chunk)
                    return HTTPResponse(
                        status_code=response.status_code,
                        body=b"".join(chunks),
                        headers={key.casefold(): value for key, value in response.headers.items()},
                    )

        try:
            async with asyncio.timeout(total_timeout):
                return await execute()
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            raise
        except httpx.TimeoutException as exc:
            raise TimeoutError("HTTP transport timed out") from exc
        except HTTPTransportPolicyError:
            raise
        except httpx.TransportError as exc:
            raise OSError(f"HTTP transport failed: {type(exc).__name__}") from exc


FakeOutcome = (
    HTTPResponse
    | BaseException
    | Callable[[HTTPRequest], HTTPResponse | Awaitable[HTTPResponse]]
)


class FakeHTTPTransport:
    """按队列返回响应的零网络 transport，并保留完整请求供合同测试检查。"""

    def __init__(self, outcomes: Sequence[FakeOutcome]) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[HTTPRequest] = []
        self.identity = {
            "transport_version": FAKE_HTTP_TRANSPORT_VERSION,
            "network_enabled": False,
        }

    async def send(self, request: HTTPRequest) -> HTTPResponse:
        self.requests.append(request)
        if not self._outcomes:
            raise AssertionError("fake transport response queue exhausted")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            response = outcome(request)
            if isinstance(response, Awaitable):
                response = await response
        else:
            response = outcome
        if not isinstance(response, HTTPResponse):
            raise TypeError("fake transport outcome must be an HTTPResponse")
        return response


class CallBudgetCoordinator(Protocol):
    def reserve(self, request: HTTPRequest) -> Any: ...

    def mark_used(self, reservation: Any) -> None: ...


class BudgetedHTTPTransport:
    """在每次实际 inner.send 前原子 reserve，并在所有终态消费该 reserve。"""

    def __init__(self, inner: HTTPTransport, budget: CallBudgetCoordinator) -> None:
        self.inner = inner
        self.budget = budget
        self.identity = dict(inner.identity)

    async def send(self, request: HTTPRequest) -> HTTPResponse:
        reservation = self.budget.reserve(request)
        try:
            return await self.inner.send(request)
        finally:
            self.budget.mark_used(reservation)
