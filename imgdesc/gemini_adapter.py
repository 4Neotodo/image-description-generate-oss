"""Gemini ``generateContent`` adapter；仅通过显式注入 transport 工作。"""

from __future__ import annotations

import base64
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from .contracts import (
    tracked_schema_identity,
    validate_tracked_schema,
)
from .provider_adapter_common import (
    SecretResolver,
    parse_json_object,
    parse_payload_text,
    provider_json_schema,
    request_image_bytes,
    response_schema_identity,
    resolve_injected_secret,
    sanitized_error_identity,
)
from .provider_http import (
    HTTPRequest,
    HTTPTransport,
    HTTPTransportPolicyError,
    response_body_bytes,
)
from .provider_identity import AdapterIdentity, RequestIdentity, build_request_identity
from .providers import (
    ProviderCapabilities,
    ProviderHTTPError,
    ProviderProtocolError,
    ProviderResponse,
    ProviderTimeoutError,
    TransientProviderError,
    VisionRequest,
)

GEMINI_ADAPTER_VERSION = "gemini-generate-content-v0.2"
GEMINI_REQUEST_SCHEMA = "gemini-generate-content-request.schema.v0.1.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class GeminiAdapterConfig:
    model_id: str = "gemini-3.6-flash"
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    max_output_tokens: int = 2048
    timeout_seconds: float = 60.0
    retry_attempts: int = 2
    thinking_config: Mapping[str, Any] | None = None
    user_agent: str = "image-description-generate/IMG1R2"

    def __post_init__(self) -> None:
        if not self.model_id or "/" in self.model_id:
            raise ValueError("Gemini model_id must be a non-empty model token")
        if self.base_url.endswith("/"):
            raise ValueError("Gemini base_url must not end with a slash")
        if self.max_output_tokens < 1 or self.timeout_seconds <= 0 or self.retry_attempts < 1:
            raise ValueError("Gemini limits must be positive")
        if not self.user_agent.casefold().startswith("image-description-generate/"):
            raise ValueError("Gemini user-agent must use the truthful project identity")

    @property
    def endpoint(self) -> str:
        model = quote(self.model_id, safe="-._")
        return f"{self.base_url}/models/{model}:generateContent"


class GeminiGenerateContentAdapter:
    name = "gemini"
    protocol = "google_generate_content"
    is_mock = False
    capabilities = ProviderCapabilities(True, True, True, "native_schema")

    def __init__(
        self,
        *,
        config: GeminiAdapterConfig,
        transport: HTTPTransport,
        api_key_resolver: SecretResolver,
    ) -> None:
        self.config = config
        self.transport = transport
        self.api_key_resolver = api_key_resolver
        self.model = config.model_id
        request_schema_version, request_schema_digest, _schema = tracked_schema_identity(
            GEMINI_REQUEST_SCHEMA
        )
        self.adapter_identity = AdapterIdentity(
            provider=self.name,
            protocol=self.protocol,
            api_primitive="generateContent",
            base_url=config.base_url,
            resolved_endpoint=config.endpoint,
            adapter_version=GEMINI_ADAPTER_VERSION,
            model_id=config.model_id,
            structured_output_mode="native_schema",
            thinking_config=config.thinking_config,
            max_output_tokens=config.max_output_tokens,
            timeout_seconds=config.timeout_seconds,
            retry_attempts=config.retry_attempts,
            runtime_retry_attempts_max=config.retry_attempts,
            non_secret_header_identity={
                "header_names": ["content-type", "user-agent", "x-goog-api-key"],
                "secret_header_names": ["x-goog-api-key"],
                "non_secret_values": {
                    "content-type": "application/json",
                    "user-agent": config.user_agent,
                },
            },
            request_schema_version=request_schema_version,
            request_schema_sha256=request_schema_digest,
            transport_identity=dict(getattr(transport, "identity", {})),
        )

    def _request_body(
        self,
        request: VisionRequest,
        image_bytes: bytes | None,
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        generation: dict[str, Any] = {
            "responseMimeType": "application/json",
            "responseJsonSchema": provider_json_schema(response_schema),
            "maxOutputTokens": self.config.max_output_tokens,
        }
        if self.config.thinking_config is not None:
            generation["thinkingConfig"] = dict(self.config.thinking_config)
        parts: list[dict[str, Any]] = []
        if image_bytes is not None:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": request.media_mime,
                        "data": base64.b64encode(image_bytes).decode("ascii"),
                    }
                }
            )
        parts.append({"text": request.user_prompt})
        return {
            "systemInstruction": {"parts": [{"text": request.system_prompt}]},
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
            "generationConfig": generation,
        }

    def build_request_identity(self, request: VisionRequest) -> RequestIdentity:
        response_version, response_digest, _schema = response_schema_identity(request)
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
        body = self._request_body(request, image_bytes, response_schema)
        if image_bytes is None:
            parts = body["contents"][0]["parts"]
            if parts != [{"text": request.user_prompt}]:
                raise ValueError("Gemini text-only request contains an image payload")
        else:
            validate_tracked_schema(body, GEMINI_REQUEST_SCHEMA)
        identity = self.build_request_identity(request)
        try:
            api_key = resolve_injected_secret(self.api_key_resolver)
        except Exception as exc:
            now = _utc_now()
            raise ProviderProtocolError(
                "injected Gemini credential resolver failed",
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
                "user-agent": self.config.user_agent,
                "x-goog-api-key": api_key,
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
                "Gemini transport policy rejected the request or response",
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
                "Gemini transport timed out",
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
                "Gemini transport failed",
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
                    "Gemini response body is invalid",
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

        block_reason = data.get("promptFeedback", {}).get("blockReason") if isinstance(
            data.get("promptFeedback"), Mapping
        ) else None
        candidates = data.get("candidates")
        if block_reason or not isinstance(candidates, list) or not candidates:
            raise ProviderProtocolError(
                "Gemini response was blocked or has no candidate",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": "blocked_or_no_candidate"},
                    http_status=response.status_code,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                    raw_response_bytes=raw_response,
                ),
            )
        candidate = candidates[0]
        if not isinstance(candidate, Mapping):
            raise ProviderProtocolError(
                "Gemini candidate has an invalid shape",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": "invalid_candidate"},
                    http_status=response.status_code,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                    raw_response_bytes=raw_response,
                ),
            )
        finish_reason = candidate.get("finishReason")
        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, Mapping) else None
        texts = [
            part["text"]
            for part in parts or []
            if isinstance(part, Mapping)
            and isinstance(part.get("text"), str)
            and not part.get("thought", False)
        ]
        raw_text = "".join(texts).strip()
        if not isinstance(finish_reason, str) or not finish_reason:
            protocol_error = "missing_finish_reason"
        elif finish_reason != "STOP":
            protocol_error = "blocked_finish_reason"
        elif not raw_text:
            protocol_error = "no_final_text"
        else:
            protocol_error = ""
        if protocol_error:
            raise ProviderProtocolError(
                "Gemini response contains no admissible final text",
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
                "Gemini final text is not strict JSON",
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
        model_version = data.get("modelVersion")
        response_id = data.get("responseId")
        usage = data.get("usageMetadata")
        if not isinstance(model_version, str) or not model_version or not isinstance(
            response_id, str
        ) or not response_id or not isinstance(usage, Mapping) or not usage:
            raise ProviderProtocolError(
                "Gemini response identity is incomplete",
                **self._error_kwargs(
                    identity,
                    provider_error_identity={"error_type": "incomplete_response_identity"},
                    http_status=response.status_code,
                    started_at=started_at,
                    finished_at=finished_at,
                    latency_ms=latency_ms,
                    raw_response_bytes=raw_response,
                ),
            )
        return ProviderResponse(
            request_identity=identity,
            provider=self.name,
            protocol=self.protocol,
            model_id=self.model,
            parsed_payload=parsed,
            raw_text_or_structured_value=raw_text,
            http_status=response.status_code,
            finish_reason=finish_reason,
            usage_metadata=dict(usage),
            model_version=model_version,
            response_id=response_id,
            latency_ms=latency_ms,
            provider_error_identity=None,
            started_at=started_at,
            finished_at=finished_at,
            raw_response_bytes=raw_response,
        )
