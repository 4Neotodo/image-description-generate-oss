from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import socket
from dataclasses import replace
from types import SimpleNamespace

import pytest

from imgdesc.gemini_adapter import (
    GeminiAdapterConfig,
    GeminiGenerateContentAdapter,
)
from imgdesc.kimi_coding_plan_adapter import (
    KIMI_CODING_PLAN_MODEL_IDS,
    KimiCodingPlanAdapter,
    KimiCodingPlanConfig,
)
from imgdesc.imaging import (
    image_encoder_identity,
    image_preparation_policy_identity,
    prepared_image_sync,
)
from imgdesc.pipeline import PipelineRunner, ProviderBudgetError, RunOptions
from imgdesc.prompts import build_prompt
from imgdesc.provider_adapter_common import lazy_environment_secret
from imgdesc.provider_http import FakeHTTPTransport, HTTPResponse
from imgdesc.providers import (
    ProviderHTTPError,
    ProviderProtocolError,
    ProviderTimeoutError,
    VisionRequest,
)


def _vision_request(tmp_path, make_image, *, stage="single"):
    source_path = make_image(tmp_path / "source" / f"{stage}.jpg")
    asset_id = "sha256:" + hashlib.sha256(source_path.read_bytes()).hexdigest()
    image_path = tmp_path / "prepared" / f"{stage}.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with prepared_image_sync(
        source_path,
        asset_id,
        temp_root=tmp_path / "preparation-temp",
    ) as prepared:
        image_path.write_bytes(prepared.path.read_bytes())
    image_sha256 = "sha256:" + hashlib.sha256(image_path.read_bytes()).hexdigest()
    prompt_stage = stage
    probe_context = None
    if stage == "gen":
        probe_context = {
            "schema_version": "imgdesc-probe-v0.1",
            "landmark_state": "none",
            "confidence": "low",
            "confidence_raw": None,
            "landmark": "",
            "visual_evidence": ["none"],
            "competing_candidates": [],
            "abstain": True,
        }
    prompt = build_prompt(
        stage=prompt_stage,
        asset_id=asset_id,
        probe_context=probe_context,
    )
    return VisionRequest(
        asset_id=asset_id,
        image_path=image_path,
        source_path=source_path,
        stage=stage,
        mode="two_stage" if stage in {"probe", "gen"} else "single_call",
        prompt_version=prompt.version,
        system_prompt=prompt.system,
        user_prompt=prompt.user,
        probe_context=probe_context,
        source_sha256=asset_id,
        image_sha256=image_sha256,
        media_mime="image/jpeg",
        upload_byte_length=image_path.stat().st_size,
        image_preparation_profile=image_preparation_policy_identity(),
        image_encoder_identity=image_encoder_identity(),
        sample_manifest_sha256="sha256:" + "a" * 64,
        concurrency_profile={"global": 4, "probe": 2, "gen": 2, "batch_size": 25},
        retry_attempts=2,
        runtime_retry_attempts_max=2,
    )


def _gemini_success(payload):
    return HTTPResponse(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "internal"},
                            {"text": json.dumps(payload, ensure_ascii=False)},
                        ]
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 34,
                "totalTokenCount": 46,
            },
            "modelVersion": "gemini-3.6-flash-001",
            "responseId": "gemini-response-1",
        },
    )


def _kimi_success(payload):
    return HTTPResponse(
        200,
        {
            "id": "msg_test_1",
            "model": "k3",
            "content": [
                {"type": "thinking", "thinking": "internal"},
                {"type": "text", "text": json.dumps(payload, ensure_ascii=False)},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 20, "output_tokens": 30},
        },
    )


def test_gemini_generate_content_request_and_response_contract(
    tmp_path, make_image, final_payload
):
    request = _vision_request(tmp_path, make_image)
    transport = FakeHTTPTransport([_gemini_success(final_payload())])
    adapter = GeminiGenerateContentAdapter(
        config=GeminiAdapterConfig(),
        transport=transport,
        api_key_resolver=lambda: "test-gemini-placeholder",
    )

    response = asyncio.run(adapter.request(request))

    assert len(transport.requests) == 1
    sent = transport.requests[0]
    assert sent.method == "POST"
    assert sent.url == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.6-flash:generateContent"
    )
    assert sent.headers == {
        "content-type": "application/json",
        "user-agent": "image-description-generate/IMG1R2",
        "x-goog-api-key": "test-gemini-placeholder",
    }
    inline = sent.json_body["contents"][0]["parts"][0]["inlineData"]
    assert inline["mimeType"] == "image/jpeg"
    assert base64.b64decode(inline["data"]) == request.image_path.read_bytes()
    assert sent.json_body["contents"][0]["parts"][1] == {"text": request.user_prompt}
    generation = sent.json_body["generationConfig"]
    assert generation["responseMimeType"] == "application/json"
    assert generation["responseJsonSchema"]["additionalProperties"] is False
    assert not {"temperature", "topP", "topK"}.intersection(generation)

    assert response.parsed_payload["title"] == "测试标题"
    assert response.finish_reason == "STOP"
    assert response.usage_metadata["totalTokenCount"] == 46
    assert response.model_version == "gemini-3.6-flash-001"
    assert response.response_id == "gemini-response-1"
    identity = response.request_identity.to_dict()
    assert identity["provider"] == "gemini"
    assert identity["protocol"] == "google_generate_content"
    assert identity["api_primitive"] == "generateContent"
    assert identity["structured_output_mode"] == "native_schema"
    serialized_identity = json.dumps(identity, ensure_ascii=False)
    assert "test-gemini-placeholder" not in serialized_identity
    assert inline["data"] not in serialized_identity
    evidence = response.evidence_record(
        asset_id=request.asset_id,
        stage=request.stage,
        attempt=1,
        schema_validation_status="passed",
    )
    assert {
        "request_identity",
        "provider",
        "protocol",
        "asset_id",
        "stage",
        "attempt",
        "started_at",
        "finished_at",
        "latency_ms",
        "http_status",
        "finish_reason",
        "usage_metadata",
        "model_version",
        "response_id",
        "schema_validation_status",
        "error_class",
        "error_signature",
        "provider_error_identity",
    }.issubset(evidence)
    assert "raw_text_or_structured_value" not in evidence


def test_kimi_anthropic_messages_request_endpoint_headers_and_response(
    tmp_path, make_image, final_payload
):
    request = _vision_request(tmp_path, make_image)
    config = KimiCodingPlanConfig(model_id="k3")
    transport = FakeHTTPTransport([_kimi_success(final_payload())])
    adapter = KimiCodingPlanAdapter(
        config=config,
        transport=transport,
        api_key_resolver=lambda: "test-kimi-placeholder",
    )

    response = asyncio.run(adapter.request(request))

    assert config.base_url == "https://api.kimi.com/coding"
    assert not config.base_url.endswith("/")
    assert config.endpoint == "https://api.kimi.com/coding/v1/messages"
    assert "//v1/messages" not in config.endpoint
    assert "/coding/v1/v1/messages" not in config.endpoint
    assert "/chat/completions" not in config.endpoint
    sent = transport.requests[0]
    assert sent.url == config.endpoint
    assert sent.headers == {
        "content-type": "application/json",
        "x-api-key": "test-kimi-placeholder",
        "anthropic-version": "2023-06-01",
        "user-agent": "image-description-generate/IMG1R2",
    }
    assert "claude" not in sent.headers["user-agent"].lower()
    assert "kimi code" not in sent.headers["user-agent"].lower()
    assert set(sent.json_body) == {"model", "max_tokens", "system", "messages", "stream"}
    assert "chat/completions" not in json.dumps(sent.json_body)
    blocks = sent.json_body["messages"][0]["content"]
    assert blocks[0]["type"] == "image"
    assert blocks[0]["source"]["type"] == "base64"
    assert blocks[0]["source"]["media_type"] == "image/jpeg"
    assert base64.b64decode(blocks[0]["source"]["data"]) == request.image_path.read_bytes()
    assert blocks[1]["type"] == "text"
    assert "JSON Schema" in blocks[1]["text"]
    assert response.parsed_payload["caption_en"].startswith("An English")
    assert response.finish_reason == "end_turn"
    assert response.usage_metadata == {"input_tokens": 20, "output_tokens": 30}
    assert response.model_version == "k3"
    assert response.response_id == "msg_test_1"
    assert response.request_identity.fields["structured_output_mode"] == "prompt_json_strict"


@pytest.mark.parametrize("stage", ["probe", "single", "gen"])
def test_both_adapters_use_the_stage_specific_tracked_schema(
    tmp_path, make_image, final_payload, probe_payload, stage
):
    request = _vision_request(tmp_path, make_image, stage=stage)
    payload = probe_payload if stage == "probe" else final_payload()
    gemini_transport = FakeHTTPTransport([_gemini_success(payload)])
    gemini = GeminiGenerateContentAdapter(
        config=GeminiAdapterConfig(),
        transport=gemini_transport,
        api_key_resolver=lambda: "test-placeholder",
    )
    kimi_transport = FakeHTTPTransport([_kimi_success(payload)])
    kimi = KimiCodingPlanAdapter(
        config=KimiCodingPlanConfig(model_id="k3"),
        transport=kimi_transport,
        api_key_resolver=lambda: "test-placeholder",
    )
    gemini_response = asyncio.run(gemini.request(request))
    kimi_response = asyncio.run(kimi.request(request))
    gemini_schema = gemini_transport.requests[0].json_body["generationConfig"][
        "responseJsonSchema"
    ]
    kimi_text = kimi_transport.requests[0].json_body["messages"][0]["content"][1]["text"]
    if stage == "probe":
        assert "title" not in gemini_schema["properties"]
        assert "imgdesc-probe-v0.1" in kimi_text
        assert gemini_response.request_identity.fields["response_schema_version"] == (
            "imgdesc-probe-v0.1"
        )
    else:
        assert "title" in gemini_schema["properties"]
        assert "photosite-p1-contract-v0.1" in kimi_text
        assert gemini_response.request_identity.fields["response_schema_version"] == (
            "photosite-p1-contract-v0.1"
        )
    assert kimi_response.request_identity.fields["stage"] == stage


@pytest.mark.parametrize("model_id", sorted(KIMI_CODING_PLAN_MODEL_IDS))
def test_kimi_candidate_models_keep_exact_nondefault_endpoint(model_id):
    config = KimiCodingPlanConfig(model_id=model_id)
    assert config.endpoint == "https://api.kimi.com/coding/v1/messages"
    assert config.lifecycle_status == "experimental_non_default"


def test_kimi_rejects_trailing_slash_and_wrong_messages_path():
    with pytest.raises(ValueError, match="must not end with a slash"):
        KimiCodingPlanConfig(model_id="k3", base_url="https://api.kimi.com/coding/")
    with pytest.raises(ValueError, match="must be /v1/messages"):
        KimiCodingPlanConfig(model_id="k3", messages_path="/v1/v1/messages")
    with pytest.raises(ValueError, match="truthful project identity"):
        KimiCodingPlanConfig(model_id="k3", user_agent="Claude Code/1.0")
    with pytest.raises(ValueError, match="truthful project identity"):
        KimiCodingPlanConfig(model_id="k3", user_agent="Kimi Code CLI/1.0")


@pytest.mark.parametrize("status,retryable", [(400, False), (401, False), (403, False), (404, False), (429, True), (500, True)])
def test_kimi_http_errors_fail_closed_and_preserve_retry_classification(
    tmp_path, make_image, status, retryable
):
    request = _vision_request(tmp_path, make_image)
    body = {"error": {"type": "bad_request", "message": "secret-body-value"}}
    transport = FakeHTTPTransport([HTTPResponse(status, body)])
    adapter = KimiCodingPlanAdapter(
        config=KimiCodingPlanConfig(model_id="k3"),
        transport=transport,
        api_key_resolver=lambda: "test-kimi-placeholder",
    )
    with pytest.raises(ProviderHTTPError) as caught:
        asyncio.run(adapter.request(request))
    assert caught.value.status_code == status
    assert caught.value.retryable is retryable
    evidence = caught.value.evidence_record(asset_id=request.asset_id, stage="single", attempt=1)
    serialized = json.dumps(evidence, ensure_ascii=False)
    assert "test-kimi-placeholder" not in serialized
    assert "secret-body-value" not in serialized


@pytest.mark.parametrize("status,retryable", [(400, False), (429, True), (503, True)])
def test_gemini_http_errors_fail_closed_and_preserve_retry_classification(
    tmp_path, make_image, status, retryable
):
    request = _vision_request(tmp_path, make_image)
    adapter = GeminiGenerateContentAdapter(
        config=GeminiAdapterConfig(),
        transport=FakeHTTPTransport(
            [HTTPResponse(status, {"error": {"status": "FAILED", "message": "private"}})]
        ),
        api_key_resolver=lambda: "test-placeholder",
    )
    with pytest.raises(ProviderHTTPError) as caught:
        asyncio.run(adapter.request(request))
    assert caught.value.status_code == status
    assert caught.value.retryable is retryable
    assert "private" not in json.dumps(caught.value.provider_error_identity)


@pytest.mark.parametrize("provider", ["gemini", "kimi_coding_plan"])
def test_both_adapters_map_transport_timeout_without_retrying_in_adapter(
    tmp_path, make_image, provider
):
    request = _vision_request(tmp_path, make_image)
    transport = FakeHTTPTransport([TimeoutError("must stay local")])
    if provider == "gemini":
        adapter = GeminiGenerateContentAdapter(
            config=GeminiAdapterConfig(),
            transport=transport,
            api_key_resolver=lambda: "test-placeholder",
        )
    else:
        adapter = KimiCodingPlanAdapter(
            config=KimiCodingPlanConfig(model_id="k3"),
            transport=transport,
            api_key_resolver=lambda: "test-placeholder",
        )
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(adapter.request(request))
    assert len(transport.requests) == 1


@pytest.mark.parametrize(
    "body,error_match",
    [
        ({"id": "msg", "model": "k3", "content": [{"type": "thinking"}], "stop_reason": "end_turn"}, "final text"),
        ({"id": "msg", "model": "k3", "content": [{"type": "text", "text": ""}], "stop_reason": "end_turn"}, "final text"),
        (
            {
                "id": "msg",
                "model": "k3",
                "content": [{"type": "text", "text": "not-json"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
            "strict JSON",
        ),
    ],
)
def test_kimi_missing_text_empty_and_invalid_final_json_fail_closed(
    tmp_path, make_image, body, error_match
):
    adapter = KimiCodingPlanAdapter(
        config=KimiCodingPlanConfig(model_id="k3"),
        transport=FakeHTTPTransport([HTTPResponse(200, body)]),
        api_key_resolver=lambda: "test-placeholder",
    )
    with pytest.raises(ProviderProtocolError, match=error_match):
        asyncio.run(adapter.request(_vision_request(tmp_path, make_image)))


def test_kimi_response_model_must_match_explicit_request(
    tmp_path, make_image, final_payload
):
    response = _kimi_success(final_payload())
    body = dict(response.body)
    body["model"] = "k3-256k"
    adapter = KimiCodingPlanAdapter(
        config=KimiCodingPlanConfig(model_id="k3"),
        transport=FakeHTTPTransport([HTTPResponse(200, body)]),
        api_key_resolver=lambda: "test-placeholder",
    )
    with pytest.raises(ProviderProtocolError):
        asyncio.run(adapter.request(_vision_request(tmp_path, make_image)))


@pytest.mark.parametrize(
    "response",
    [
        HTTPResponse(200, None),
        HTTPResponse(200, ""),
        HTTPResponse(200, "not-json"),
        HTTPResponse(200, []),
    ],
)
def test_both_adapters_reject_empty_or_illegal_http_json(
    tmp_path, make_image, response
):
    request = _vision_request(tmp_path, make_image)
    adapters = [
        GeminiGenerateContentAdapter(
            config=GeminiAdapterConfig(),
            transport=FakeHTTPTransport([response]),
            api_key_resolver=lambda: "test-placeholder",
        ),
        KimiCodingPlanAdapter(
            config=KimiCodingPlanConfig(model_id="k3"),
            transport=FakeHTTPTransport([response]),
            api_key_resolver=lambda: "test-placeholder",
        ),
    ]
    for adapter in adapters:
        with pytest.raises(ProviderProtocolError):
            asyncio.run(adapter.request(request))


def test_gemini_blocked_no_candidate_and_empty_content_fail_closed(
    tmp_path, make_image
):
    request = _vision_request(tmp_path, make_image)
    responses = [
        HTTPResponse(200, {"promptFeedback": {"blockReason": "SAFETY"}}),
        HTTPResponse(200, {"candidates": []}),
        HTTPResponse(
            200,
            {
                "candidates": [{"content": {"parts": []}, "finishReason": "STOP"}],
                "modelVersion": "gemini-3.6-flash-001",
                "responseId": "id",
            },
        ),
    ]
    for response in responses:
        adapter = GeminiGenerateContentAdapter(
            config=GeminiAdapterConfig(),
            transport=FakeHTTPTransport([response]),
            api_key_resolver=lambda: "test-placeholder",
        )
        with pytest.raises(ProviderProtocolError):
            asyncio.run(adapter.request(request))


def test_request_identity_is_canonical_sensitive_and_provider_specific(
    tmp_path, make_image
):
    request = _vision_request(tmp_path, make_image)
    gemini = GeminiGenerateContentAdapter(
        config=GeminiAdapterConfig(),
        transport=FakeHTTPTransport([]),
        api_key_resolver=lambda: "unused",
    )
    kimi = KimiCodingPlanAdapter(
        config=KimiCodingPlanConfig(model_id="k3"),
        transport=FakeHTTPTransport([]),
        api_key_resolver=lambda: "unused",
    )
    first = gemini.build_request_identity(request)
    second = gemini.build_request_identity(request)
    changed_prompt = gemini.build_request_identity(
        replace(request, user_prompt=request.user_prompt + "changed")
    )
    changed_retry = gemini.build_request_identity(replace(request, retry_attempts=3))
    changed_concurrency = gemini.build_request_identity(
        replace(request, concurrency_profile={"global": 1, "probe": 1, "gen": 1})
    )
    assert first.identity_sha256 == second.identity_sha256
    assert changed_prompt.identity_sha256 != first.identity_sha256
    assert changed_retry.identity_sha256 != first.identity_sha256
    assert changed_concurrency.identity_sha256 != first.identity_sha256
    assert kimi.build_request_identity(request).identity_sha256 != first.identity_sha256
    required = {
        "identity_version",
        "provider",
        "protocol",
        "api_primitive",
        "base_url",
        "resolved_endpoint",
        "adapter_version",
        "model_id",
        "mode",
        "stage",
        "prompt_version",
        "prompt_sha256",
        "request_schema_version",
        "request_schema_sha256",
        "response_schema_version",
        "response_schema_sha256",
        "structured_output_mode",
        "image_preparation_profile",
        "image_encoder_identity",
        "source_sha256",
        "upload_derivative_sha256",
        "upload_media_mime",
        "upload_byte_length",
        "image_sha256",
        "media_mime",
        "thinking_config",
        "max_output_tokens",
        "timeout_seconds",
        "retry_attempts",
        "runtime_retry_attempts_max",
        "effective_retry_attempts",
        "concurrency_profile",
        "sample_manifest_sha256",
        "non_secret_header_identity",
    }
    assert required.issubset(first.fields)


def test_real_adapter_rejects_source_path_before_secret_resolution(
    tmp_path, make_image
):
    request = _vision_request(tmp_path, make_image)
    assert request.source_path is not None
    source_request = replace(
        request,
        image_path=request.source_path,
        image_sha256=request.source_sha256,
        upload_byte_length=request.source_path.stat().st_size,
    )
    transport = FakeHTTPTransport([])

    def forbidden_secret():
        raise AssertionError("source passthrough reached secret resolution")

    adapter = GeminiGenerateContentAdapter(
        config=GeminiAdapterConfig(),
        transport=transport,
        api_key_resolver=forbidden_secret,
    )
    with pytest.raises(ValueError, match="must not be the source path"):
        asyncio.run(adapter.request(source_request))
    assert transport.requests == []


def test_fake_transport_does_not_use_socket_and_real_pipeline_remains_killed(
    tmp_path, make_image, final_payload, monkeypatch
):
    def forbidden_socket(*_args, **_kwargs):
        raise AssertionError("external network connection attempted")

    monkeypatch.setattr(socket, "create_connection", forbidden_socket)
    request = _vision_request(tmp_path, make_image)
    secret_reads = 0

    def fake_secret():
        nonlocal secret_reads
        secret_reads += 1
        return "test-placeholder"

    adapter = GeminiGenerateContentAdapter(
        config=GeminiAdapterConfig(),
        transport=FakeHTTPTransport([_gemini_success(final_payload())]),
        api_key_resolver=fake_secret,
    )
    asyncio.run(adapter.request(request))
    assert secret_reads == 1  # 只读取注入的测试占位符，不读取真实环境变量

    blocked_secret_reads = 0

    def must_not_read():
        nonlocal blocked_secret_reads
        blocked_secret_reads += 1
        raise AssertionError("real API key must not be read")

    blocked = KimiCodingPlanAdapter(
        config=KimiCodingPlanConfig(model_id="k3"),
        transport=FakeHTTPTransport([]),
        api_key_resolver=must_not_read,
    )
    with pytest.raises(ProviderBudgetError, match="disabled"):
        PipelineRunner(blocked, RunOptions(processed_dir=None))
    assert blocked_secret_reads == 0


def test_lazy_environment_secret_constructor_does_not_read_environment(monkeypatch):
    class ExplodingEnvironment:
        def get(self, *_args, **_kwargs):
            raise AssertionError("environment API key was read")

    import imgdesc.provider_adapter_common as common

    monkeypatch.setattr(
        common, "os", SimpleNamespace(environ=ExplodingEnvironment())
    )
    resolver = lazy_environment_secret("KIMI_CODING_API_KEY")
    assert callable(resolver)


@pytest.mark.parametrize("finish_reason", ["MAX_TOKENS", "SAFETY", "OTHER"])
def test_gemini_non_stop_finish_reasons_fail_closed(
    tmp_path, make_image, final_payload, finish_reason
):
    response = _gemini_success(final_payload())
    response.body["candidates"][0]["finishReason"] = finish_reason
    adapter = GeminiGenerateContentAdapter(
        config=GeminiAdapterConfig(),
        transport=FakeHTTPTransport([response]),
        api_key_resolver=lambda: "test-placeholder",
    )
    with pytest.raises(ProviderProtocolError, match="admissible"):
        asyncio.run(adapter.request(_vision_request(tmp_path, make_image)))


@pytest.mark.parametrize(
    "stop_reason", ["max_tokens", "tool_use", "stop_sequence", "pause_turn"]
)
def test_kimi_non_end_turn_stop_reasons_fail_closed(
    tmp_path, make_image, final_payload, stop_reason
):
    response = _kimi_success(final_payload())
    response.body["stop_reason"] = stop_reason
    adapter = KimiCodingPlanAdapter(
        config=KimiCodingPlanConfig(model_id="k3"),
        transport=FakeHTTPTransport([response]),
        api_key_resolver=lambda: "test-placeholder",
    )
    with pytest.raises(ProviderProtocolError, match="incomplete"):
        asyncio.run(adapter.request(_vision_request(tmp_path, make_image)))
