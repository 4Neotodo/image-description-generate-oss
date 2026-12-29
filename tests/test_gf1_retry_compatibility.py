from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from imgdesc.gf1_provider_compat import (
    GF1_GEN_SCHEMA,
    build_adapter_client,
    validate_writing_payload,
)
from imgdesc.provider_http import FakeHTTPTransport, HTTPResponse
from imgdesc.providers import ProviderHTTPError
from imgdesc.providers import ProviderProtocolError


REPO = Path(__file__).resolve().parents[1]


def _gemini_success(payload: dict[str, Any]) -> HTTPResponse:
    return HTTPResponse(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": json.dumps(payload, ensure_ascii=False)}
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1,
                "candidatesTokenCount": 1,
                "totalTokenCount": 2,
            },
            "modelVersion": "fake-gemini-version",
            "responseId": "fake-gemini-response",
        },
    )


def _client(transport: FakeHTTPTransport, tmp_path: Path):
    return build_adapter_client(
        models_path=REPO / "models.yaml",
        provider="gemini",
        model_id="gemini-3.6-flash",
        transport=transport,
        secret_resolver=lambda: "fixture-secret-not-from-environment",
        send_authorized=False,
        temp_root=tmp_path / "prepared",
        run_id="gf1-r4-fixture",
    )


def test_writing_contract_does_not_add_a_global_caption_length_limit() -> None:
    payload = {
        "title": "A title that remains a human review concern",
        "caption": "中" * 800,
        "caption_en": " ".join(["English translation"] * 90),
    }

    assert validate_writing_payload(payload) == payload
    properties = GF1_GEN_SCHEMA["properties"]
    assert "maxLength" not in properties["title"]
    assert "maxLength" not in properties["caption"]
    assert "maxLength" not in properties["caption_en"]


def test_gf1_restores_bounded_request_level_retry_for_retryable_5xx(
    tmp_path: Path,
    make_image,
) -> None:
    transport = FakeHTTPTransport(
        [
            HTTPResponse(
                503,
                {"error": {"code": 503, "message": "temporary unavailable"}},
            ),
            _gemini_success(
                {
                    "title": "Recovered title",
                    "caption": "Recovered caption",
                    "caption_en": "Recovered English caption",
                }
            ),
        ]
    )
    client = _client(transport, tmp_path)
    image = make_image(tmp_path / "input.jpg")

    result = asyncio.run(
        client.generate(
            image,
            system_prompt="system",
            user_prompt="user",
            prompt_version="gf1-retry-none-v2.8",
        )
    )

    assert result["title"] == "Recovered title"
    assert len(transport.requests) == 2
    assert all(
        request.json_body["generationConfig"]["maxOutputTokens"] == 3072
        for request in transport.requests
    )
    assert client.adapter.adapter_identity.retry_attempts == 2


def test_gf1_does_not_retry_http_429(
    tmp_path: Path,
    make_image,
) -> None:
    transport = FakeHTTPTransport(
        [
            HTTPResponse(
                429,
                {"error": {"code": 429, "message": "quota exhausted"}},
            ),
            _gemini_success(
                {
                    "title": "must not be consumed",
                    "caption": "must not be consumed",
                    "caption_en": "must not be consumed",
                }
            ),
        ]
    )
    client = _client(transport, tmp_path)
    image = make_image(tmp_path / "input.jpg")

    with pytest.raises(ProviderHTTPError):
        asyncio.run(
            client.generate(
                image,
                system_prompt="system",
                user_prompt="user",
                prompt_version="gf1-retry-none-v2.8",
            )
        )

    assert len(transport.requests) == 1


def test_schema_or_business_contract_failure_is_not_hidden_by_transport_retry(
    tmp_path: Path,
    make_image,
) -> None:
    transport = FakeHTTPTransport(
        [
            _gemini_success(
                {
                    "title": "Incomplete payload",
                    "caption": "Missing caption_en",
                }
            ),
            _gemini_success(
                {
                    "title": "must not be consumed",
                    "caption": "must not be consumed",
                    "caption_en": "must not be consumed",
                }
            ),
        ]
    )
    client = _client(transport, tmp_path)
    image = make_image(tmp_path / "input.jpg")

    with pytest.raises(ValueError, match="writing fields only"):
        asyncio.run(
            client.generate(
                image,
                system_prompt="system",
                user_prompt="user",
                prompt_version="gf1-retry-none-v2.8",
            )
        )

    assert len(transport.requests) == 1


def test_gf1_persists_raw_protocol_error_response_for_finish_reason_review(
    tmp_path: Path,
    make_image,
) -> None:
    response = HTTPResponse(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "hidden reasoning"},
                            {"text": '{"title":"partial"'},
                        ]
                    },
                    "finishReason": "MAX_TOKENS",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 20,
                "totalTokenCount": 30,
            },
            "modelVersion": "fake-gemini-version",
            "responseId": "fake-gemini-response",
        },
    )
    transport = FakeHTTPTransport([response])
    client = _client(transport, tmp_path)
    image = make_image(tmp_path / "input.jpg")

    with pytest.raises(ProviderProtocolError, match="no admissible final text"):
        asyncio.run(
            client.generate(
                image,
                system_prompt="system",
                user_prompt="user",
                prompt_version="gf1-retry-none-v2.8",
            )
        )

    raw_files = list((tmp_path / "prepared" / "raw-responses").glob("*.response.bin"))
    assert len(raw_files) == 1
    raw = json.loads(raw_files[0].read_bytes())
    candidate = raw["candidates"][0]
    assert candidate["finishReason"] == "MAX_TOKENS"
    assert candidate["content"]["parts"][0]["thought"] is True
    assert raw["usageMetadata"]["totalTokenCount"] == 30
