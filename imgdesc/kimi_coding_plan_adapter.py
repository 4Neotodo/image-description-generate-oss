"""Kimi Coding Plan Anthropic Messages-compatible adapter（实验、非默认）。"""

from __future__ import annotations

import base64
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    stage_schema_identity,
    tracked_schema_identity,
    validate_tracked_schema,
)
from .provider_adapter_common import (
    SecretResolver,
    parse_json_object,
    parse_payload_text,
    request_image_bytes,
    response_schema_identity,
    resolve_injected_secret,
    sanitized_error_identity,
    strict_prompt_with_schema,
)
from .provider_http import (
    HTTPRequest,
    HTTPTransport,
    HTTPTransportPolicyError,
    response_body_bytes,
)
from .provider_identity import AdapterIdentity, RequestIdentity, build_request_identity
from .prompts import prompt_sha256_by_stage as base_prompt_sha256_by_stage
from .providers import (
    ProviderCapabilities,
    ProviderHTTPError,
    ProviderProtocolError,
    ProviderResponse,
    ProviderTimeoutError,
    TransientProviderError,
    VisionRequest,
)

KIMI_CODING_PLAN_ADAPTER_VERSION = "kimi-coding-plan-anthropic-messages-v0.2"
KIMI_REQUEST_SCHEMA = "kimi-anthropic-messages-request.schema.v0.1.json"
KIMI_CODING_PLAN_BASE_URL = "https://api.kimi.com/coding"
KIMI_CODING_PLAN_MODEL_IDS = frozenset(
    {"k3", "k3-256k", "kimi-for-coding", "kimi-for-coding-highspeed"}
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class KimiCodingPlanConfig:
    model_id: str
    base_url: str = KIMI_CODING_PLAN_BASE_URL
    messages_path: str = "/v1/messages"
    anthropic_version: str = "2023-06-01"
    max_output_tokens: int = 2048
    timeout_seconds: float = 60.0
    retry_attempts: int = 2
    thinking_config: Mapping[str, Any] | None = None
    user_agent: str = "image-description-generate/IMG1R2"
    lifecycle_status: str = "experimental_non_default"

    def __post_init__(self) -> None:
        if self.model_id not in KIMI_CODING_PLAN_MODEL_IDS:
            raise ValueError("unsupported Kimi Coding Plan model candidate")
        if self.base_url != KIMI_CODING_PLAN_BASE_URL:
            if self.base_url.endswith("/"):
                raise ValueError("Kimi Coding Plan base_url must not end with a slash")
            raise ValueError("Kimi Coding Plan base_url must match the frozen endpoint root")
        if self.messages_path != "/v1/messages":
            raise ValueError("Kimi Coding Plan messages_path must be /v1/messages")
        if self.max_output_tokens < 1 or self.timeout_seconds <= 0 or self.retry_attempts < 1:
            raise ValueError("Kimi Coding Plan limits must be positive")
        if self.lifecycle_status != "experimental_non_default":
            raise ValueError("Kimi Coding Plan lifecycle status must remain experimental")
        user_agent = self.user_agent.casefold()
        if not user_agent.startswith("image-description-generate/") or any(
            token in user_agent for token in ("claude", "kimi code", "kimi-code", "kimi_code")
        ):
            raise ValueError("Kimi Coding Plan user-agent must use the truthful project identity")
        if not self.anthropic_version:
            raise ValueError("anthropic_version must be explicit")

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + self.messages_path


class KimiCodingPlanAdapter:
    name = "kimi_coding_plan"
    protocol = "anthropic_messages_compatible"
    is_mock = False
    capabilities = ProviderCapabilities(True, True, True, "prompt_json_strict")

    def __init__(
        self,
        *,
        config: KimiCodingPlanConfig,
        transport: HTTPTransport,
        api_key_resolver: SecretResolver,
    ) -> None:
        self.config = config
        self.transport = transport
        self.api_key_resolver = api_key_resolver
        self.model = config.model_id
        request_schema_version, request_schema_digest, _schema = tracked_schema_identity(
            KIMI_REQUEST_SCHEMA
        )
        self.adapter_identity = AdapterIdentity(
            provider=self.name,
            protocol=self.protocol,
            api_primitive="messages",
            base_url=config.base_url,
            resolved_endpoint=config.endpoint,
            adapter_version=KIMI_CODING_PLAN_ADAPTER_VERSION,
            model_id=config.model_id,
            structured_output_mode="prompt_json_strict",
            thinking_config=config.thinking_config,
            max_output_tokens=config.max_output_tokens,
            timeout_seconds=config.timeout_seconds,
            retry_attempts=config.retry_attempts,
            runtime_retry_attempts_max=config.retry_attempts,
            non_secret_header_identity={
                "header_names": [
                    "anthropic-version",
                    "content-type",
                    "user-agent",
                    "x-api-key",
                ],
                "secret_header_names": ["x-api-key"],
                "non_secret_values": {
                    "anthropic-version": config.anthropic_version,
                    "content-type": "application/json",
                    "user-agent": config.user_agent,
                },
            },
            request_schema_version=request_schema_version,
            request_schema_sha256=request_schema_digest,
            transport_identity=dict(getattr(transport, "identity", {})),
        )

    def _effective_user_prompt(
        self, request: VisionRequest, response_schema: Mapping[str, Any]
    ) -> str:
        return strict_prompt_with_schema(request.user_prompt, response_schema)

    def prompt_sha256_by_stage(self) -> dict[str, str]:
        def transform(stage: str, user_prompt: str) -> str:
            _version, _digest, response_schema = stage_schema_identity(stage)
            return strict_prompt_with_schema(user_prompt, response_schema)

        return base_prompt_sha256_by_stage(user_prompt_transform=transform)

    def _request_body(
        self,
        request: VisionRequest,
        image_bytes: bytes | None,
        effective_user_prompt: str,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = []
        if image_bytes is not None:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": request.media_mime,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": effective_user_prompt})
        body: dict[str, Any] = {
            "model": self.config.model_id,
            "max_tokens": self.config.max_output_tokens,
            "system": request.system_prompt,
            "messages": [
                {
                    "role": "user",
                    "content": content,
                }
            ],
            "stream": False,
        }
        if self.config.thinking_config is not None:
            body["thinking"] = dict(self.config.thinking_config)
        return body

    def build_request_identity(self, request: VisionRequest) -> RequestIdentity:
        response_version, response_digest, response_schema = response_schema_identity(
            request
        )
        effective_user_prompt = self._effective_user_prompt(request, response_schema)
        return build_request_identity(
            adapter=self.adapter_identity,
            asset_id=request.asset_id,
            stage=request.stage,
            mode=request.mode,
            prompt_version=request.prompt_version,
            system_prompt=request.system_prompt,
            user_prompt=effective_user_prompt,
            response_schema_version=response_version,
            response_schema_sha256=response_digest,
            image_preparation_profile=request.image_preparation_profile,
            image_sha256=request.image_sha256,
            media_mime=request.media_mime,
            source_sha256=request.source_sha256,
            upload_byte_length=request.upload_byte_length,
            image_encoder_identity=request.image_encoder_identity,
            concurrency_profile=request.concurrency_profile,
            sample_manifest_sha256=request.sample_manifest_sha256,
            retry_attempts=request.retry_attempts,
            runtime_retry_attempts_max=request.runtime_retry_attempts_max,
        )

    def _error_kwargs(
        self,
        identity: RequestIdentity,
        *,
        provider_error_identity: Mapping[str, Any],
        http_status: int | None,
        started_at: str,
        finished_at: str,
        latency_ms: int,
        raw_response_bytes: bytes = b"",
        transport_attempted: bool = True,
    ) -> dict[str, Any]:
        return {
            "provider_error_identity": provider_error_identity,
            "request_identity": identity,
            "provider": self.name,
            "protocol": self.protocol,
            "model_id": self.model,
            "http_status": http_status,
            "started_at": started_at,
            "finished_at": finished_at,
            "latency_ms": latency_ms,
            "raw_response_bytes": raw_response_bytes,
            "transport_attempted": transport_attempted,
        }

    async def request(self, request: VisionRequest) -> ProviderResponse:
        image_bytes = (
            None if request.image_path is None else request_image_bytes(request)
        )
        _version, _digest, response_schema = response_schema_identity(request)
        effective_user_prompt = self._effective_user_prompt(request, response_schema)
        body = self._request_body(request, image_bytes, effective_user_prompt)
        if image_bytes is None:
            content = body["messages"][0]["content"]
            if content != [{"type": "text", "text": effective_user_prompt}]:
                raise ValueError("Kimi text-only request contains an image payload")
        else:
            validate_tracked_schema(body, KIMI_REQUEST_SCHEMA)
        identity = self.build_request_identity(request)
        try:
            api_key = resolve_injected_secret(self.api_key_resolver)
        except Exception as exc:
            now = _utc_now()
            raise ProviderProtocolError(
                "injected Kimi credential resolver failed",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": "credential_unavailable"},
                    http_status=None,
                    started_at=now,
                    finished_at=now,
                    latency_ms=0,
                    transport_attempted=False,
                ),
            ) from exc
        http_request = HTTPRequest(
            method="POST",
            url=self.config.endpoint,
            headers={
                "content-type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": self.config.anthropic_version,
                "user-agent": self.config.user_agent,
            },
            json_body=body,
            timeout_seconds=self.config.timeout_seconds,
            run_id=request.run_id,
            asset_id=request.asset_id,
            stage=request.stage,
            attempt=request.call_attempt,
            request_identity_sha256=identity.identity_sha256,
        )
        started_at = _utc_now()
        started = time.perf_counter()
        try:
            response = await self.transport.send(http_request)
        except HTTPTransportPolicyError as exc:
            finished_at = _utc_now()
            latency_ms = max(0, round((time.perf_counter() - started) * 1000))
            raise ProviderProtocolError(
                "Kimi Coding Plan transport policy rejected the request or response",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": type(exc).__name__},
                    http_status=None,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                ),
            ) from exc
        except TimeoutError as exc:
            finished_at = _utc_now()
            latency_ms = max(0, round((time.perf_counter() - started) * 1000))
            raise ProviderTimeoutError(
                "Kimi Coding Plan transport timed out",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": "timeout"},
                    http_status=None,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                ),
            ) from exc
        except OSError as exc:
            finished_at = _utc_now()
            latency_ms = max(0, round((time.perf_counter() - started) * 1000))
            raise TransientProviderError(
                "Kimi Coding Plan transport failed",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": type(exc).__name__},
                    http_status=None,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                ),
            ) from exc

        finished_at = _utc_now()
        latency_ms = max(0, round((time.perf_counter() - started) * 1000))
        raw_response = response_body_bytes(response.body)
        try:
            data = parse_json_object(response.body)
        except ValueError as exc:
            if not 200 <= response.status_code < 300:
                data = {}
            else:
                raise ProviderProtocolError(
                    "Kimi Coding Plan response body is invalid",
                    **self._error_kwargs(
                        identity,
                        provider_error_identity={"error_type": "invalid_response_json"},
                        http_status=response.status_code,
                        started_at=started_at,
                        finished_at=finished_at,
                        latency_ms=latency_ms,
                        raw_response_bytes=raw_response,
                    ),
                ) from exc
        if not 200 <= response.status_code < 300:
            raise ProviderHTTPError(
                response.status_code,
                **self._error_kwargs(
                    identity,
                    provider_error_identity=sanitized_error_identity(data),
                    http_status=response.status_code,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                    raw_response_bytes=raw_response,
                ),
            )

        content = data.get("content")
        texts = [
            block["text"]
            for block in content or []
            if isinstance(block, Mapping)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
        raw_text = "".join(texts).strip()
        stop_reason = data.get("stop_reason")
        response_id = data.get("id")
        model = data.get("model")
        usage = data.get("usage")
        if not raw_text:
            protocol_error = "no_final_text"
        elif not isinstance(stop_reason, str) or not stop_reason:
            protocol_error = "missing_stop_reason"
        elif stop_reason != "end_turn":
            protocol_error = "inadmissible_stop_reason"
        elif not isinstance(response_id, str) or not response_id:
            protocol_error = "missing_response_id"
        elif not isinstance(model, str) or not model:
            protocol_error = "missing_model"
        elif model != self.config.model_id:
            protocol_error = "model_mismatch"
        elif not isinstance(usage, Mapping) or not usage:
            protocol_error = "missing_usage"
        else:
            protocol_error = ""
        if protocol_error:
            raise ProviderProtocolError(
                "Kimi Coding Plan response identity or final text is incomplete",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": protocol_error},
                    http_status=response.status_code,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                    raw_response_bytes=raw_response,
                ),
            )
        try:
            parsed = parse_payload_text(raw_text)
        except ValueError as exc:
            raise ProviderProtocolError(
                "Kimi Coding Plan final text is not strict JSON",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": "invalid_final_json"},
                    http_status=response.status_code,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                    raw_response_bytes=raw_response,
                ),
            ) from exc
        return ProviderResponse(
            request_identity=identity,
            provider=self.name,
            protocol=self.protocol,
            model_id=self.model,
            parsed_payload=parsed,
            raw_text_or_structured_value=raw_text,
            http_status=response.status_code,
            finish_reason=stop_reason,
            usage_metadata=dict(usage),
            model_version=model,
            response_id=response_id,
            latency_ms=latency_ms,
            provider_error_identity=None,
            started_at=started_at,
            finished_at=finished_at,
            raw_response_bytes=raw_response,
        )
