"""GCV-free 视觉 Provider 抽象与零外部调用 mock。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import yaml

from .contracts import (
    CONTRACT_VERSION,
    PROBE_SCHEMA_VERSION,
    stage_schema_identity,
)
from .provider_identity import (
    RESPONSE_EVIDENCE_VERSION,
    AdapterIdentity,
    RequestIdentity,
    build_request_identity,
    canonical_json,
    error_signature,
    sha256_canonical,
)

STRUCTURED_OUTPUT_MODES = frozenset({"native_schema", "prompt_json_strict", "none"})
MOCK_REQUEST_SCHEMA_VERSION = "imgdesc-mock-request-v0.1"
_MOCK_REQUEST_SCHEMA = {
    "stage": ["probe", "single", "gen"],
    "payload": ["system_prompt", "user_prompt", "image"],
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProviderError(RuntimeError):
    """Provider 调用失败。"""

    def __init__(
        self,
        message: str,
        *,
        provider_error_identity: Mapping[str, Any] | None = None,
        request_identity: RequestIdentity | None = None,
        provider: str = "",
        protocol: str = "",
        model_id: str = "",
        http_status: int | None = None,
        started_at: str = "",
        finished_at: str = "",
        latency_ms: int = 0,
        raw_response_bytes: bytes = b"",
        transport_attempted: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider_error_identity = dict(provider_error_identity or {})
        self.request_identity = request_identity
        self.provider = provider
        self.protocol = protocol
        self.model_id = model_id
        self.http_status = http_status
        self.started_at = started_at
        self.finished_at = finished_at
        self.latency_ms = latency_ms
        self.raw_response_bytes = bytes(raw_response_bytes)
        self.transport_attempted = transport_attempted

    def evidence_record(
        self,
        *,
        asset_id: str,
        stage: str,
        attempt: int,
    ) -> dict[str, Any] | None:
        if self.request_identity is None:
            return None
        return {
            "evidence_version": RESPONSE_EVIDENCE_VERSION,
            "request_identity": self.request_identity.to_dict(),
            "provider": self.provider,
            "protocol": self.protocol,
            "asset_id": asset_id,
            "stage": stage,
            "attempt": attempt,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "latency_ms": self.latency_ms,
            "http_status": self.http_status,
            "finish_reason": "",
            "usage_metadata": {},
            "model_version": self.model_id,
            "response_id": "",
            "schema_validation_status": "not_run",
            "error_class": type(self).__name__,
            "error_signature": error_signature(
                type(self).__name__, self.provider_error_identity
            ),
            "provider_error_identity": dict(self.provider_error_identity),
            "transport_attempted": self.transport_attempted,
            "raw_response_relative_path": "",
            "raw_response_byte_length": 0,
            "raw_response_sha256": "",
            "raw_response_write_status": "not_available",
        }


class TransientProviderError(ProviderError):
    """可在固定重试预算内重试的错误。"""


class ProviderTimeoutError(TransientProviderError):
    pass


class ProviderHTTPError(ProviderError):
    def __init__(self, status_code: int, **kwargs: Any):
        kwargs.setdefault("http_status", status_code)
        super().__init__(f"provider HTTP {status_code}", **kwargs)
        self.status_code = status_code

    @property
    def retryable(self) -> bool:
        return self.status_code in {429, 500, 502, 503, 504}


class CapabilityError(ProviderError):
    pass


class ProviderProtocolError(ProviderError):
    """HTTP 成功但响应 shape、内容或 JSON 不满足协议。"""


@dataclass(frozen=True)
class ProviderCapabilities:
    supports_vision: bool
    supports_structured_output: bool
    supports_retry: bool
    structured_output_mode: str = "native_schema"


@dataclass(frozen=True)
class VisionRequest:
    asset_id: str
    image_path: Path
    stage: str
    mode: str
    prompt_version: str
    system_prompt: str
    user_prompt: str
    source_path: Path | None = None
    probe_context: Mapping[str, Any] | None = None
    source_sha256: str = ""
    image_sha256: str = ""
    media_mime: str = ""
    upload_byte_length: int = 0
    image_preparation_profile: str = "imgdesc-upload-safe-jpeg-v0.1:max-long-side=2048"
    image_encoder_identity: Mapping[str, Any] = field(default_factory=dict)
    sample_manifest_sha256: str = ""
    concurrency_profile: Mapping[str, int] = field(default_factory=dict)
    retry_attempts: int | None = None
    runtime_retry_attempts_max: int | None = None
    run_id: str = ""
    call_attempt: int = 0


@dataclass(frozen=True)
class ProviderResponse:
    request_identity: RequestIdentity
    provider: str
    protocol: str
    model_id: str
    parsed_payload: str | Mapping[str, Any]
    raw_text_or_structured_value: str | Mapping[str, Any]
    http_status: int
    finish_reason: str
    usage_metadata: Mapping[str, Any]
    model_version: str
    response_id: str
    latency_ms: int
    provider_error_identity: Mapping[str, Any] | None
    started_at: str
    finished_at: str
    raw_response_bytes: bytes = b""

    def evidence_record(
        self,
        *,
        asset_id: str,
        stage: str,
        attempt: int,
        schema_validation_status: str,
        validation_error: str = "",
    ) -> dict[str, Any]:
        error_identity = (
            {"validation_error_sha256": sha256_canonical(validation_error)}
            if validation_error
            else dict(self.provider_error_identity or {})
        )
        error_class = "ContractError" if validation_error else ""
        return {
            "evidence_version": RESPONSE_EVIDENCE_VERSION,
            "request_identity": self.request_identity.to_dict(),
            "provider": self.provider,
            "protocol": self.protocol,
            "asset_id": asset_id,
            "stage": stage,
            "attempt": attempt,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "latency_ms": self.latency_ms,
            "http_status": self.http_status,
            "finish_reason": self.finish_reason,
            "usage_metadata": dict(self.usage_metadata),
            "model_version": self.model_version,
            "response_id": self.response_id,
            "schema_validation_status": schema_validation_status,
            "error_class": error_class,
            "error_signature": (
                error_signature(error_class, error_identity) if error_class else ""
            ),
            "provider_error_identity": error_identity,
            "transport_attempted": True,
            "raw_response_relative_path": "",
            "raw_response_byte_length": 0,
            "raw_response_sha256": "",
            "raw_response_write_status": "not_available",
        }


class VisionProvider(Protocol):
    name: str
    model: str
    is_mock: bool
    capabilities: ProviderCapabilities
    protocol: str
    adapter_identity: AdapterIdentity

    def build_request_identity(self, request: VisionRequest) -> RequestIdentity: ...

    async def request(self, request: VisionRequest) -> ProviderResponse: ...


ProviderPayload = str | Mapping[str, Any]
ResponseFactory = Callable[
    [VisionRequest], ProviderPayload | Awaitable[ProviderPayload]
]


def _default_probe() -> dict[str, Any]:
    return {
        "schema_version": PROBE_SCHEMA_VERSION,
        "landmark_state": "none",
        "confidence": "low",
        "confidence_raw": None,
        "landmark": "",
        "visual_evidence": ["mock visual evidence"],
        "competing_candidates": [],
        "abstain": True,
    }


def _default_final(request: VisionRequest) -> dict[str, Any]:
    suffix = request.asset_id.removeprefix("sha256:")[:8]
    return {
        "schema_version": CONTRACT_VERSION,
        "landmark_state": "none",
        "confidence": "low",
        "confidence_raw": None,
        "landmark": "",
        "visual_evidence": ["mock visual evidence"],
        "competing_candidates": [],
        "abstain": True,
        "title": f"模拟图片-{suffix}",
        "caption": "这是用于零 Provider 工程验证的模拟中文描述。",
        "caption_en": "This is a deterministic mock caption for offline validation.",
    }


class MockVisionProvider:
    """可注入延迟、失败和响应的确定性 mock。

    该类的调用不计入真实 Provider 预算，也不会建立网络连接。
    """

    name = "mock"
    model = "mock_vision"
    protocol = "offline_mock"
    is_mock = True
    capabilities = ProviderCapabilities(True, True, True, "native_schema")

    def __init__(
        self,
        response_factory: ResponseFactory | None = None,
        *,
        delays: Mapping[tuple[str, str], float] | None = None,
        failure_plan: Mapping[tuple[str, str], list[BaseException]] | None = None,
    ) -> None:
        self.response_factory = response_factory
        self.delays = dict(delays or {})
        self.failure_plan = {key: list(value) for key, value in (failure_plan or {}).items()}
        self.calls: list[tuple[str, str]] = []
        self.requests: list[VisionRequest] = []
        self.active_by_stage: dict[str, int] = defaultdict(int)
        self.max_active_by_stage: dict[str, int] = defaultdict(int)

        self.adapter_identity = AdapterIdentity(
            provider=self.name,
            protocol=self.protocol,
            api_primitive="in_process_mock",
            base_url="offline://mock",
            resolved_endpoint="offline://mock/request",
            adapter_version="mock-adapter-v0.1",
            model_id=self.model,
            structured_output_mode="native_schema",
            thinking_config=None,
            max_output_tokens=0,
            timeout_seconds=0,
            retry_attempts=1,
            runtime_retry_attempts_max=1,
            non_secret_header_identity={
                "header_names": [],
                "secret_header_names": [],
                "non_secret_values": {},
            },
            request_schema_version=MOCK_REQUEST_SCHEMA_VERSION,
            request_schema_sha256=sha256_canonical(_MOCK_REQUEST_SCHEMA),
            transport_identity={
                "transport_version": "imgdesc-in-process-mock-v0.1",
                "network_enabled": False,
            },
        )

    def build_request_identity(self, request: VisionRequest) -> RequestIdentity:
        response_version, response_digest, _schema = stage_schema_identity(request.stage)
        image_sha256 = request.image_sha256
        if not image_sha256 and request.image_path.is_file():
            image_sha256 = "sha256:" + hashlib.sha256(request.image_path.read_bytes()).hexdigest()
        return build_request_identity(
            adapter=self.adapter_identity,
            asset_id=request.asset_id,
            stage=request.stage,
            mode=request.mode,
            prompt_version=request.prompt_version,
            system_prompt=request.system_prompt,
            user_prompt=request.user_prompt,
            response_schema_version=response_version,
            response_schema_sha256=response_digest,
            image_preparation_profile=request.image_preparation_profile,
            image_sha256=image_sha256 or request.asset_id,
            media_mime=request.media_mime or "application/octet-stream",
            source_sha256=request.source_sha256 or request.asset_id,
            upload_byte_length=request.upload_byte_length,
            image_encoder_identity=request.image_encoder_identity,
            concurrency_profile=request.concurrency_profile,
            sample_manifest_sha256=request.sample_manifest_sha256 or request.asset_id,
            retry_attempts=request.retry_attempts,
            runtime_retry_attempts_max=request.runtime_retry_attempts_max,
        )

    async def request(self, request: VisionRequest) -> ProviderResponse:
        key = (request.asset_id, request.stage)
        started_at = _utc_now()
        started = time.perf_counter()
        self.calls.append(key)
        self.requests.append(request)
        self.active_by_stage[request.stage] += 1
        self.max_active_by_stage[request.stage] = max(
            self.max_active_by_stage[request.stage], self.active_by_stage[request.stage]
        )
        try:
            delay = self.delays.get(key, 0.0)
            if delay:
                await asyncio.sleep(delay)
            failures = self.failure_plan.get(key)
            if failures:
                raise failures.pop(0)
            if self.response_factory is not None:
                response = self.response_factory(request)
                if isinstance(response, Awaitable):
                    response = await response
                payload = dict(response) if isinstance(response, Mapping) else response
            elif request.stage == "probe":
                payload = _default_probe()
            else:
                payload = _default_final(request)
            finished_at = _utc_now()
            latency_ms = max(0, round((time.perf_counter() - started) * 1000))
            if isinstance(payload, str):
                try:
                    raw_value: str | Mapping[str, Any] = json.loads(payload)
                except json.JSONDecodeError:
                    raw_value = payload
            else:
                raw_value = dict(payload)
            return ProviderResponse(
                request_identity=self.build_request_identity(request),
                provider=self.name,
                protocol=self.protocol,
                model_id=self.model,
                parsed_payload=payload,
                raw_text_or_structured_value=raw_value,
                http_status=200,
                finish_reason="mock_stop",
                usage_metadata={"input_tokens": 0, "output_tokens": 0},
                model_version=self.model,
                response_id=f"mock-{request.asset_id[-8:]}-{request.stage}",
                latency_ms=latency_ms,
                provider_error_identity=None,
                started_at=started_at,
                finished_at=finished_at,
                raw_response_bytes=(
                    raw_value.encode("utf-8")
                    if isinstance(raw_value, str)
                    else canonical_json(raw_value).encode("utf-8")
                ),
            )
        finally:
            self.active_by_stage[request.stage] -= 1


def load_model_capabilities(models_path: str | Path, model_name: str) -> ProviderCapabilities:
    try:
        data = yaml.safe_load(Path(models_path).read_text(encoding="utf-8"))
        model = data["models"][model_name]
        caps = model["capabilities"]
        required = ("supports_vision", "supports_structured_output", "supports_retry")
        if any(type(caps[key]) is not bool for key in required):
            raise TypeError("capability values must be booleans")
        mode = model["structured_output_mode"]
        if mode not in STRUCTURED_OUTPUT_MODES:
            raise TypeError("structured_output_mode has an invalid value")
        if bool(caps["supports_structured_output"]) != (mode != "none"):
            raise TypeError("structured output capability and mode disagree")
        return ProviderCapabilities(
            supports_vision=bool(caps["supports_vision"]),
            supports_structured_output=bool(caps["supports_structured_output"]),
            supports_retry=bool(caps["supports_retry"]),
            structured_output_mode=mode,
        )
    except (OSError, KeyError, TypeError) as exc:
        raise CapabilityError(f"invalid capability declaration for {model_name}: {exc}") from exc


def doctor_model(models_path: str | Path, model_name: str) -> dict[str, Any]:
    capabilities = load_model_capabilities(models_path, model_name)
    errors: list[str] = []
    if not capabilities.supports_vision:
        errors.append("model does not declare supports_vision")
    if not capabilities.supports_structured_output:
        errors.append("model does not declare supports_structured_output")
    return {
        "model": model_name,
        "capabilities": {
            "supports_vision": capabilities.supports_vision,
            "supports_structured_output": capabilities.supports_structured_output,
            "supports_retry": capabilities.supports_retry,
            "structured_output_mode": capabilities.structured_output_mode,
        },
        "ok": not errors,
        "errors": errors,
    }
