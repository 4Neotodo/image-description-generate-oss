"""双 Provider adapter 共用的本地、脱敏、零隐式网络工具。"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .contracts import stage_schema_identity
from .provider_identity import canonical_json, sha256_canonical
from .providers import VisionRequest

SecretResolver = Callable[[], str]
_SHA256_ID = re.compile(r"^sha256:[0-9a-f]{64}$")


def _sha256_path(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def lazy_environment_secret(env_name: str) -> SecretResolver:
    """只创建惰性读取器；创建和 import 本身不访问环境变量。"""

    if not env_name:
        raise ValueError("environment variable name must not be empty")

    def resolve() -> str:
        value = os.environ.get(env_name, "")
        if not value:
            raise RuntimeError(f"required API key environment variable is missing: {env_name}")
        return value

    return resolve


def resolve_injected_secret(resolver: SecretResolver) -> str:
    value = resolver()
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError("injected API key resolver returned an empty value")
    return value.strip()


def response_schema_identity(request: Any) -> tuple[str, str, dict[str, Any]]:
    """Resolve an optional GF1 schema without changing legacy request behavior."""

    custom = getattr(request, "response_schema", None)
    if custom is None:
        return stage_schema_identity(request.stage)
    schema = dict(custom)
    version = getattr(request, "response_schema_version", "") or str(
        schema.get("$id", "")
    )
    if not version:
        raise ValueError("custom response schema requires a version")
    return version, sha256_canonical(schema), schema


def request_image_bytes(request: VisionRequest) -> bytes:
    if request.image_path is None:
        raise ValueError("vision request requires a prepared image")
    if not request.image_path.is_file():
        raise ValueError("prepared image does not exist")
    if request.source_path is None or not request.source_path.is_file():
        raise ValueError("source image identity is unavailable")
    if request.image_path.resolve() == request.source_path.resolve():
        raise ValueError("Provider upload path must not be the source path")
    if request.media_mime != "image/jpeg":
        raise ValueError("upload derivative MIME must be image/jpeg")
    if not request.image_preparation_profile:
        raise ValueError("image_preparation_profile must not be empty")
    if not _SHA256_ID.fullmatch(request.source_sha256):
        raise ValueError("source_sha256 must be a sha256 identity")
    if request.source_sha256 != request.asset_id:
        raise ValueError("source_sha256 must equal asset_id")
    source_digest = _sha256_path(request.source_path)
    if source_digest != request.source_sha256:
        raise ValueError("source image SHA-256 mismatch")
    if not request.image_encoder_identity:
        raise ValueError("image_encoder_identity must not be empty")
    profile_version = request.image_encoder_identity.get("profile_version")
    if not isinstance(profile_version, str) or not request.image_preparation_profile.startswith(
        profile_version + ":"
    ):
        raise ValueError("image encoder identity conflicts with preparation profile")
    if not _SHA256_ID.fullmatch(request.sample_manifest_sha256):
        raise ValueError("sample_manifest_sha256 must be a sha256 identity")
    if not request.concurrency_profile:
        raise ValueError("concurrency_profile must not be empty")
    content = request.image_path.read_bytes()
    digest = "sha256:" + hashlib.sha256(content).hexdigest()
    if request.image_sha256 and request.image_sha256 != digest:
        raise ValueError("prepared image SHA-256 mismatch")
    if not request.image_sha256:
        raise ValueError("image_sha256 must be frozen before adapter request")
    if request.upload_byte_length != len(content):
        raise ValueError("prepared image byte length mismatch")
    return content


def parse_json_object(body: Mapping[str, Any] | str | bytes | None) -> dict[str, Any]:
    if isinstance(body, Mapping):
        value: Any = dict(body)
    elif isinstance(body, bytes):
        try:
            value = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("provider response is not valid UTF-8 JSON") from exc
    elif isinstance(body, str):
        try:
            value = json.loads(body)
        except json.JSONDecodeError as exc:
            raise ValueError("provider response is not valid JSON") from exc
    else:
        raise ValueError("provider response body is empty")
    if not isinstance(value, dict):
        raise ValueError("provider response root must be an object")
    return value


def parse_payload_text(text: str) -> dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("provider response contains no final text")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("provider final text is not strict JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("provider final JSON root must be an object")
    return value


def sanitized_error_identity(body: Any) -> dict[str, Any]:
    error = body.get("error") if isinstance(body, Mapping) else None
    source = error if isinstance(error, Mapping) else body if isinstance(body, Mapping) else {}
    error_type = ""
    for key in ("type", "status", "code"):
        value = source.get(key) if isinstance(source, Mapping) else None
        if isinstance(value, (str, int)) and str(value):
            error_type = str(value)
            break
    message = source.get("message", "") if isinstance(source, Mapping) else ""
    return {
        "error_type": error_type or "unknown_provider_error",
        "message_sha256": sha256_canonical(str(message)),
        "response_keys": sorted(str(key) for key in body) if isinstance(body, Mapping) else [],
    }


def provider_json_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """移除只用于本地治理的 JSON Schema 元数据，保留约束本体。"""

    def clean(value: Any) -> Any:
        if isinstance(value, Mapping):
            output: dict[str, Any] = {}
            for key, child in value.items():
                if key in {"$schema", "$id", "title"}:
                    continue
                if key == "properties" and isinstance(child, Mapping):
                    output[key] = {
                        property_name: clean(property_schema)
                        for property_name, property_schema in child.items()
                    }
                else:
                    output[key] = clean(child)
            return output
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    return clean(schema)


def strict_prompt_with_schema(user_prompt: str, schema: Mapping[str, Any]) -> str:
    return (
        user_prompt
        + "严格按以下 JSON Schema 输出唯一 JSON 对象："
        + canonical_json(provider_json_schema(schema))
    )
