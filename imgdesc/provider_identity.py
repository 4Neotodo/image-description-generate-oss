"""Provider-neutral request identity 与脱敏 response evidence。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

REQUEST_IDENTITY_VERSION = "imgdesc-request-identity-v0.3"
RESPONSE_EVIDENCE_VERSION = "imgdesc-response-evidence-v0.2"


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_canonical(value: Any) -> str:
    return sha256_text(canonical_json(value))


@dataclass(frozen=True)
class AdapterIdentity:
    provider: str
    protocol: str
    api_primitive: str
    base_url: str
    resolved_endpoint: str
    adapter_version: str
    model_id: str
    structured_output_mode: str
    thinking_config: Mapping[str, Any] | None
    max_output_tokens: int
    timeout_seconds: float
    retry_attempts: int
    runtime_retry_attempts_max: int
    non_secret_header_identity: Mapping[str, Any]
    request_schema_version: str
    request_schema_sha256: str
    transport_identity: Mapping[str, Any] = field(default_factory=dict)
    provider_factory_config_sha256: str = ""

    def run_identity_payload(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "protocol": self.protocol,
            "api_primitive": self.api_primitive,
            "base_url": self.base_url,
            "resolved_endpoint": self.resolved_endpoint,
            "adapter_version": self.adapter_version,
            "model_id": self.model_id,
            "structured_output_mode": self.structured_output_mode,
            "thinking_config": dict(self.thinking_config or {}),
            "max_output_tokens": self.max_output_tokens,
            "timeout_seconds": self.timeout_seconds,
            "retry_attempts": self.retry_attempts,
            "runtime_retry_attempts_max": self.runtime_retry_attempts_max,
            "effective_retry_attempts": self.retry_attempts,
            "non_secret_header_identity": dict(self.non_secret_header_identity),
            "request_schema_version": self.request_schema_version,
            "request_schema_sha256": self.request_schema_sha256,
            "transport_identity": dict(self.transport_identity),
            "provider_factory_config_sha256": self.provider_factory_config_sha256,
        }


@dataclass(frozen=True)
class RequestIdentity:
    fields: Mapping[str, Any]
    identity_sha256: str

    def to_dict(self) -> dict[str, Any]:
        if sha256_canonical(self.fields) != self.identity_sha256:
            raise ValueError("request identity fields no longer match their SHA-256")
        return {**dict(self.fields), "request_identity_sha256": self.identity_sha256}


def build_request_identity(
    *,
    adapter: AdapterIdentity,
    asset_id: str,
    stage: str,
    mode: str,
    prompt_version: str,
    system_prompt: str,
    user_prompt: str,
    response_schema_version: str,
    response_schema_sha256: str,
    image_preparation_profile: str,
    image_sha256: str,
    media_mime: str,
    source_sha256: str = "",
    upload_byte_length: int = 0,
    image_encoder_identity: Mapping[str, Any] | None = None,
    concurrency_profile: Mapping[str, int],
    sample_manifest_sha256: str,
    retry_attempts: int | None = None,
    runtime_retry_attempts_max: int | None = None,
) -> RequestIdentity:
    effective_retry_attempts = (
        adapter.retry_attempts if retry_attempts is None else retry_attempts
    )
    runtime_retry_max = (
        adapter.runtime_retry_attempts_max
        if runtime_retry_attempts_max is None
        else runtime_retry_attempts_max
    )
    fields = {
        "identity_version": REQUEST_IDENTITY_VERSION,
        "provider": adapter.provider,
        "protocol": adapter.protocol,
        "api_primitive": adapter.api_primitive,
        "base_url": adapter.base_url,
        "resolved_endpoint": adapter.resolved_endpoint,
        "adapter_version": adapter.adapter_version,
        "model_id": adapter.model_id,
        "asset_id": asset_id,
        "mode": mode,
        "stage": stage,
        "prompt_version": prompt_version,
        "prompt_sha256": sha256_canonical(
            {"system_prompt": system_prompt, "user_prompt": user_prompt}
        ),
        "request_schema_version": adapter.request_schema_version,
        "request_schema_sha256": adapter.request_schema_sha256,
        "transport_identity": dict(adapter.transport_identity),
        "provider_factory_config_sha256": adapter.provider_factory_config_sha256,
        "response_schema_version": response_schema_version,
        "response_schema_sha256": response_schema_sha256,
        "structured_output_mode": adapter.structured_output_mode,
        "image_preparation_profile": image_preparation_profile,
        "image_encoder_identity": dict(image_encoder_identity or {}),
        "source_sha256": source_sha256 or asset_id,
        "upload_derivative_sha256": image_sha256,
        "upload_media_mime": media_mime,
        "upload_byte_length": upload_byte_length,
        "image_sha256": image_sha256,
        "media_mime": media_mime,
        "thinking_config": dict(adapter.thinking_config or {}),
        "max_output_tokens": adapter.max_output_tokens,
        "timeout_seconds": adapter.timeout_seconds,
        "retry_attempts": effective_retry_attempts,
        "runtime_retry_attempts_max": runtime_retry_max,
        "effective_retry_attempts": effective_retry_attempts,
        "concurrency_profile": dict(concurrency_profile),
        "sample_manifest_sha256": sample_manifest_sha256,
        "non_secret_header_identity": dict(adapter.non_secret_header_identity),
    }
    return RequestIdentity(fields=fields, identity_sha256=sha256_canonical(fields))


def error_signature(error_class: str, error_identity: Mapping[str, Any] | None) -> str:
    return sha256_canonical(
        {"error_class": error_class, "provider_error_identity": dict(error_identity or {})}
    )
