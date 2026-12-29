"""Thin GF1 JSON compatibility layer over the current Provider adapters."""

from __future__ import annotations

import asyncio
import hashlib
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from .imaging import prepared_image
from .provider_adapter_common import SecretResolver
from .provider_factory import (
    build_provider_adapter,
    create_real_http_transport,
    load_provider_factory_spec,
)
from .provider_http import (
    BudgetedHTTPTransport,
    CallBudgetCoordinator,
    HTTPTransport,
)
from .providers import (
    ProviderError,
    ProviderHTTPError,
    ProviderResponse,
    TransientProviderError,
)
from .response_evidence import RawResponseEvidenceWriter


GF1_PROBE_SCHEMA_VERSION = "photosite-p1-gf1-probe-v0.1"
GF1_GEN_SCHEMA_VERSION = "photosite-p1-gf1-gen-v0.2"
GF1_POLISH_SCHEMA_VERSION = "photosite-p1-gf1-polish-v0.2"

GF1_PROBE_SCHEMA: dict[str, Any] = {
    "$id": GF1_PROBE_SCHEMA_VERSION,
    "type": "object",
    "additionalProperties": False,
    "required": ["detected_landmarks"],
    "properties": {
        "detected_landmarks": {
            "type": "array",
            "maxItems": 12,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "confidence"],
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
            },
        }
    },
}

# The historical retry Prompts own prose-length guidance. The recovered
# production script accepted non-empty writing fields and left stylistic/length
# acceptance to human review. Do not add a second, stricter global character
# limit here: single/multi bilingual captions can legitimately exceed 600
# Unicode code points.
GF1_GEN_SCHEMA: dict[str, Any] = {
    "$id": GF1_GEN_SCHEMA_VERSION,
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "caption", "caption_en"],
    "properties": {
        "title": {"type": "string", "minLength": 1},
        "caption": {"type": "string", "minLength": 1},
        "caption_en": {"type": "string", "minLength": 1},
    },
}

GF1_POLISH_SCHEMA: dict[str, Any] = {
    **GF1_GEN_SCHEMA,
    "$id": GF1_POLISH_SCHEMA_VERSION,
}


class GF1ProviderContractError(ValueError):
    pass


@dataclass(frozen=True)
class GF1ProviderRequest:
    """GF1-only request with a custom schema and an optional image payload."""

    asset_id: str
    image_path: Path | None
    stage: str
    mode: str
    prompt_version: str
    system_prompt: str
    user_prompt: str
    source_path: Path | None = None
    source_sha256: str = ""
    image_sha256: str = ""
    media_mime: str = ""
    upload_byte_length: int = 0
    image_preparation_profile: str = "text-only:no-image"
    image_encoder_identity: Mapping[str, Any] = field(default_factory=dict)
    sample_manifest_sha256: str = ""
    concurrency_profile: Mapping[str, int] = field(default_factory=dict)
    retry_attempts: int | None = None
    runtime_retry_attempts_max: int | None = None
    run_id: str = ""
    call_attempt: int = 0
    response_schema_version: str = ""
    response_schema: Mapping[str, Any] | None = None


class GF1Client(Protocol):
    async def probe(
        self,
        image_path: Path,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> list[dict[str, Any]]: ...

    async def generate(
        self,
        image_path: Path,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> dict[str, str]: ...

    async def polish(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> dict[str, str]: ...


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _sha256_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def _mapping_payload(response: ProviderResponse) -> dict[str, Any]:
    payload = response.parsed_payload
    if not isinstance(payload, Mapping):
        raise GF1ProviderContractError("Provider response must be a JSON object")
    return dict(payload)


def validate_probe_payload(value: Mapping[str, Any]) -> list[dict[str, Any]]:
    if set(value) != {"detected_landmarks"}:
        raise GF1ProviderContractError(
            "Probe result must contain detected_landmarks only"
        )
    items = value["detected_landmarks"]
    if not isinstance(items, list) or len(items) > 12:
        raise GF1ProviderContractError("detected_landmarks must be a bounded list")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping) or set(item) != {"name", "confidence"}:
            raise GF1ProviderContractError("each landmark needs name and confidence")
        name = item["name"]
        confidence = item["confidence"]
        if not isinstance(name, str) or not name.strip():
            raise GF1ProviderContractError("landmark name must be non-empty text")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= float(confidence) <= 1
        ):
            raise GF1ProviderContractError(
                "landmark confidence must be within 0..1"
            )
        cleaned = name.strip()
        if cleaned.casefold() in seen:
            continue
        seen.add(cleaned.casefold())
        normalized.append({"name": cleaned, "confidence": float(confidence)})
    return normalized


def validate_writing_payload(value: Mapping[str, Any]) -> dict[str, str]:
    expected = {"title", "caption", "caption_en"}
    if set(value) != expected:
        raise GF1ProviderContractError(
            "Gen/polish result must contain writing fields only"
        )
    output: dict[str, str] = {}
    for field in ("title", "caption", "caption_en"):
        item = value[field]
        if not isinstance(item, str) or not item.strip():
            raise GF1ProviderContractError(f"{field} must be non-empty text")
        output[field] = item.strip()
    return output


class AdapterGF1Client:
    """Expose GF1 Probe/Gen/text operations through an existing adapter."""

    def __init__(
        self,
        adapter: Any,
        *,
        send_authorized: bool = False,
        temp_root: str | Path | None = None,
        run_id: str = "gf1-local",
        concurrency_profile: Mapping[str, int] | None = None,
    ) -> None:
        self.adapter = adapter
        self.send_authorized = send_authorized
        self.temp_root = Path(temp_root) if temp_root is not None else None
        self.raw_evidence_writer = (
            RawResponseEvidenceWriter(self.temp_root / "raw-responses")
            if self.temp_root is not None
            else None
        )
        self.run_id = run_id
        self.concurrency_profile = dict(
            concurrency_profile
            or {"global": 1, "probe": 1, "gen": 1, "batch_size": 1}
        )
        self.calls: list[dict[str, Any]] = []
        self._attempts: defaultdict[tuple[str, str], int] = defaultdict(int)

    @property
    def provider(self) -> str:
        return str(self.adapter.name)

    @property
    def model(self) -> str:
        return str(self.adapter.model)

    def _network_enabled(self) -> bool:
        identity = getattr(self.adapter.transport, "identity", {})
        return bool(identity.get("network_enabled", True))

    def _gate(self) -> None:
        if self._network_enabled() and not self.send_authorized:
            raise PermissionError(
                "GF1 Provider send is disabled; no API key was resolved and no "
                "transport was attempted"
            )

    def _next_attempt(self, asset_id: str, stage: str) -> int:
        key = (asset_id, stage)
        self._attempts[key] += 1
        return self._attempts[key]

    def _retry_limits(self) -> tuple[int, int]:
        identity = self.adapter.adapter_identity
        effective = int(getattr(identity, "retry_attempts", 1) or 1)
        runtime_max = int(
            getattr(identity, "runtime_retry_attempts_max", effective) or effective
        )
        if effective < 1 or runtime_max < effective:
            raise GF1ProviderContractError(
                "Provider retry identity is invalid for GF1"
            )
        return effective, runtime_max

    async def _request_with_bounded_transport_retry(
        self,
        request: GF1ProviderRequest,
    ) -> ProviderResponse:
        """Restore the historical request-level retry boundary.

        Retry only bounded transport/server failures. JSON/schema/Prompt
        failures are business results and continue to flow to the explicit
        human-selected retry stage. HTTP 429 is never retried here.
        """

        effective, runtime_max = self._retry_limits()
        last_error: Exception | None = None
        for logical_attempt in range(1, effective + 1):
            attempt_request = replace(
                request,
                retry_attempts=effective,
                runtime_retry_attempts_max=runtime_max,
                call_attempt=self._next_attempt(request.asset_id, request.stage),
            )
            try:
                response = await self.adapter.request(attempt_request)
                self._persist_raw_response(attempt_request, response.raw_response_bytes)
                return response
            except ProviderHTTPError as exc:
                self._persist_raw_response(attempt_request, exc.raw_response_bytes)
                if exc.status_code == 429 or not exc.retryable:
                    raise
                last_error = exc
            except TransientProviderError as exc:
                self._persist_raw_response(attempt_request, exc.raw_response_bytes)
                last_error = exc
            except ProviderError as exc:
                self._persist_raw_response(attempt_request, exc.raw_response_bytes)
                raise

            if logical_attempt < effective:
                await asyncio.sleep(0)

        assert last_error is not None
        raise last_error

    def _persist_raw_response(
        self,
        request: GF1ProviderRequest,
        body: bytes,
    ) -> None:
        if self.raw_evidence_writer is None or not body:
            return
        self.raw_evidence_writer.write(
            run_id=self.run_id,
            asset_id=request.asset_id,
            stage=request.stage,
            attempt=request.call_attempt,
            body=body,
        )

    async def _vision_json(
        self,
        image_path: Path,
        *,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
        response_schema_version: str,
        response_schema: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._gate()
        source = Path(image_path)
        if not source.is_file():
            raise FileNotFoundError(source)
        asset_id = _sha256_path(source)
        async with prepared_image(
            source,
            asset_id,
            temp_root=self.temp_root,
        ) as image:
            request = GF1ProviderRequest(
                asset_id=asset_id,
                image_path=image.path,
                source_path=source,
                stage=stage,
                mode="gf1_probe_route_gen",
                prompt_version=prompt_version,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                source_sha256=asset_id,
                image_sha256=image.sha256,
                media_mime=image.media_mime,
                upload_byte_length=image.byte_length,
                image_preparation_profile=image.profile,
                image_encoder_identity=dict(image.encoder_identity),
                sample_manifest_sha256=asset_id,
                concurrency_profile=self.concurrency_profile,
                run_id=self.run_id,
                response_schema_version=response_schema_version,
                response_schema=dict(response_schema),
            )
            response = await self._request_with_bounded_transport_retry(request)
        self.calls.append(
            {
                "stage": stage,
                "asset_id": asset_id,
                "image_attached": True,
                "provider": self.provider,
                "model": self.model,
            }
        )
        return _mapping_payload(response)

    async def probe(
        self,
        image_path: Path,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> list[dict[str, Any]]:
        payload = await self._vision_json(
            image_path,
            stage="probe",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            prompt_version=prompt_version,
            response_schema_version=GF1_PROBE_SCHEMA_VERSION,
            response_schema=GF1_PROBE_SCHEMA,
        )
        return validate_probe_payload(payload)

    async def generate(
        self,
        image_path: Path,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> dict[str, str]:
        payload = await self._vision_json(
            image_path,
            stage="gen",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            prompt_version=prompt_version,
            response_schema_version=GF1_GEN_SCHEMA_VERSION,
            response_schema=GF1_GEN_SCHEMA,
        )
        return validate_writing_payload(payload)

    async def polish(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> dict[str, str]:
        self._gate()
        asset_id = _sha256_text(system_prompt + "\n" + user_prompt)
        request = GF1ProviderRequest(
            asset_id=asset_id,
            image_path=None,
            source_path=None,
            stage="gen",
            mode="gf1_text_polish",
            prompt_version=prompt_version,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            source_sha256=asset_id,
            image_sha256="",
            media_mime="",
            upload_byte_length=0,
            image_preparation_profile="text-only:no-image",
            image_encoder_identity={},
            sample_manifest_sha256=asset_id,
            concurrency_profile=self.concurrency_profile,
            run_id=self.run_id,
            response_schema_version=GF1_POLISH_SCHEMA_VERSION,
            response_schema=dict(GF1_POLISH_SCHEMA),
        )
        response = await self._request_with_bounded_transport_retry(request)
        self.calls.append(
            {
                "stage": "polish",
                "asset_id": asset_id,
                "image_attached": False,
                "provider": self.provider,
                "model": self.model,
            }
        )
        return validate_writing_payload(_mapping_payload(response))


def build_adapter_client(
    *,
    models_path: str | Path,
    provider: str,
    model_id: str,
    transport: HTTPTransport | None = None,
    secret_resolver: SecretResolver | None = None,
    send_authorized: bool = False,
    budget: CallBudgetCoordinator | None = None,
    temp_root: str | Path | None = None,
    run_id: str = "gf1-local",
    concurrency_profile: Mapping[str, int] | None = None,
) -> AdapterGF1Client:
    """Build an explicit Gemini/Kimi client; real sends require a budget gate."""

    spec = load_provider_factory_spec(
        models_path,
        provider=provider,
        model_id=model_id,
    )
    selected_transport = transport
    if selected_transport is None:
        real = create_real_http_transport(spec)
        if send_authorized:
            if budget is None:
                raise ValueError(
                    "authorized real Provider transport requires a call budget"
                )
            selected_transport = BudgetedHTTPTransport(real, budget)
        else:
            selected_transport = real
    elif (
        bool(
            getattr(selected_transport, "identity", {}).get(
                "network_enabled", True
            )
        )
        and send_authorized
        and not isinstance(selected_transport, BudgetedHTTPTransport)
    ):
        if budget is None:
            raise ValueError(
                "authorized injected Provider transport requires a call budget"
            )
        selected_transport = BudgetedHTTPTransport(selected_transport, budget)
    adapter = build_provider_adapter(
        spec,
        transport=selected_transport,
        secret_resolver=secret_resolver,
    )
    return AdapterGF1Client(
        adapter,
        send_authorized=send_authorized,
        temp_root=temp_root,
        run_id=run_id,
        concurrency_profile=concurrency_profile,
    )
