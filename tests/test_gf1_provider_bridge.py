from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable

import pytest

from imgdesc.gf1_prompts import RetryPromptAuthority
from imgdesc.gf1_provider_compat import build_adapter_client
from imgdesc.gf1_workflow import run, run_main_workflow
from imgdesc.call_budget import PersistentCallBudget
from imgdesc.provider_http import FakeHTTPTransport, HTTPRequest, HTTPResponse
from imgdesc.state import StateStore
from polish_processor import PolishProcessor


REPO = Path(__file__).resolve().parents[1]


def _gemini_success(payload: dict[str, Any]) -> HTTPResponse:
    return HTTPResponse(
        200,
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "not returned"},
                            {"text": json.dumps(payload, ensure_ascii=False)},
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


def _kimi_success(payload: dict[str, Any]) -> HTTPResponse:
    return HTTPResponse(
        200,
        {
            "id": "fake-kimi-response",
            "model": "k3",
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, ensure_ascii=False),
                }
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )


PROVIDERS: list[tuple[str, str, Callable[[dict[str, Any]], HTTPResponse]]] = [
    ("gemini", "gemini-3.6-flash", _gemini_success),
    ("kimi_coding_plan", "k3", _kimi_success),
]


def _client(
    provider: str,
    model: str,
    transport: FakeHTTPTransport,
    tmp_path: Path,
):
    return build_adapter_client(
        models_path=REPO / "models.yaml",
        provider=provider,
        model_id=model,
        transport=transport,
        secret_resolver=lambda: "fixture-secret-not-from-environment",
        send_authorized=False,
        temp_root=tmp_path / "prepared",
        run_id=f"fake-{provider}",
    )


def test_injected_network_transport_cannot_bypass_persistent_budget_gate() -> None:
    class NetworkMarkedTransport:
        identity = {"transport_version": "fixture", "network_enabled": True}

        async def send(self, _request):
            raise AssertionError("budget preflight should reject before transport use")

    with pytest.raises(ValueError, match="requires a call budget"):
        build_adapter_client(
            models_path=REPO / "models.yaml",
            provider="gemini",
            model_id="gemini-3.6-flash",
            transport=NetworkMarkedTransport(),
            secret_resolver=lambda: "fixture-secret-not-from-environment",
            send_authorized=True,
        )


@pytest.mark.parametrize(("provider", "model", "response"), PROVIDERS)
def test_fake_provider_probe_and_gen_e2e_are_image_bearing_and_gcv_free(
    tmp_path: Path,
    make_image,
    provider: str,
    model: str,
    response: Callable[[dict[str, Any]], HTTPResponse],
) -> None:
    transport = FakeHTTPTransport(
        [
            response(
                {
                    "detected_landmarks": [
                        {"name": "Fixture Landmark", "confidence": 0.91}
                    ]
                }
            ),
            response(
                {
                    "title": "Fixture Title",
                    "caption": "Fixture Chinese caption.",
                    "caption_en": "Fixture English caption.",
                }
            ),
        ]
    )
    client = _client(provider, model, transport, tmp_path)
    input_dir = tmp_path / "pics_ready"
    make_image(input_dir / "fixture.jpg")

    result = run(
        run_main_workflow(
            input_dir=input_dir,
            processed_dir=tmp_path / "processed",
            output_path=tmp_path / "output_file-1" / "z_fake.xlsx",
            client=client,
            retry_prompts=RetryPromptAuthority(REPO),
        )
    )

    assert result["success_count"] == 1
    assert result["records"][0]["route_auto"] == "single"
    assert result["records"][0]["landmark"] == "Fixture Landmark"
    assert len(transport.requests) == 2
    assert [call["stage"] for call in client.calls] == ["probe", "gen"]
    assert all(call["image_attached"] for call in client.calls)
    if provider == "gemini":
        for request in transport.requests:
            parts = request.json_body["contents"][0]["parts"]
            assert "inlineData" in parts[0]
        assert set(
            transport.requests[0].json_body["generationConfig"]["responseJsonSchema"]
            ["properties"]
        ) == {"detected_landmarks"}
        assert set(
            transport.requests[1].json_body["generationConfig"]["responseJsonSchema"]
            ["properties"]
        ) == {"title", "caption", "caption_en"}
    else:
        for request in transport.requests:
            content = request.json_body["messages"][0]["content"]
            assert content[0]["type"] == "image"
            assert content[-1]["type"] == "text"


def test_k3_4_2_concurrency_closes_budget_raw_evidence_and_identity(
    tmp_path: Path,
    make_image,
) -> None:
    class ConcurrentNetworkTransport:
        identity = {"transport_version": "fixture-network", "network_enabled": True}

        def __init__(self) -> None:
            self.requests: list[HTTPRequest] = []
            self.active = {"probe": 0, "gen": 0}
            self.maximum = {"probe": 0, "gen": 0}

        async def send(self, request: HTTPRequest) -> HTTPResponse:
            self.requests.append(request)
            self.active[request.stage] += 1
            self.maximum[request.stage] = max(
                self.maximum[request.stage], self.active[request.stage]
            )
            await asyncio.sleep(0.01 if request.stage == "probe" else 0.015)
            self.active[request.stage] -= 1
            payload = (
                {"detected_landmarks": []}
                if request.stage == "probe"
                else {
                    "title": "Concurrent fixture",
                    "caption": "Concurrent Chinese caption.",
                    "caption_en": "Concurrent English caption.",
                }
            )
            return _kimi_success(payload)

    run_id = "gf1-k3-concurrency-fixture"
    state_path = tmp_path / "state.sqlite3"
    transport = ConcurrentNetworkTransport()
    raw_root = tmp_path / "runtime"
    profile = {"global": 6, "probe": 4, "gen": 2, "batch_size": 4}
    with StateStore(state_path) as state:
        state.configure_call_budget(
            run_id,
            budget_total=8,
            evaluation_plan_sha256="sha256:" + "a" * 64,
        )
        client = build_adapter_client(
            models_path=REPO / "models.yaml",
            provider="kimi_coding_plan",
            model_id="k3",
            transport=transport,
            secret_resolver=lambda: "fixture-secret-not-from-environment",
            send_authorized=True,
            budget=PersistentCallBudget(state),
            temp_root=raw_root,
            run_id=run_id,
            concurrency_profile=profile,
        )
        identities: list[dict[str, Any]] = []
        original_identity = client.adapter.build_request_identity

        def capture_identity(request):
            identity = original_identity(request)
            identities.append(dict(identity.fields))
            return identity

        client.adapter.build_request_identity = capture_identity
        input_dir = tmp_path / "pics_ready"
        for index in range(4):
            make_image(
                input_dir / f"fixture-{index}.jpg",
                color=(40 + index, 60, 80),
            )
        result = run(
            run_main_workflow(
                input_dir=input_dir,
                processed_dir=tmp_path / "processed",
                output_path=tmp_path / "output_file-1" / "z_k3_concurrent.xlsx",
                client=client,
                retry_prompts=RetryPromptAuthority(REPO),
                probe_concurrency=4,
                gen_concurrency=2,
            )
        )
        summary = state.call_budget_summary(run_id)
        reservations = state.connection.execute(
            """
            SELECT asset_id, stage, attempt, status
            FROM provider_call_reservations
            WHERE run_id = ? ORDER BY asset_id, stage, attempt
            """,
            (run_id,),
        ).fetchall()

    raw_files = sorted((raw_root / "raw-responses").glob("*.response.bin"))
    assert result["success_count"] == 4
    assert transport.maximum == {"probe": 4, "gen": 2}
    assert summary["budget_used"] == 8
    assert summary["budget_reserved"] == 0
    assert summary["budget_remaining"] == 0
    assert summary["calls_by_stage"] == {"gen": 4, "probe": 4}
    assert len(reservations) == 8
    assert len({(row["asset_id"], row["stage"], row["attempt"]) for row in reservations}) == 8
    assert {row["status"] for row in reservations} == {"used"}
    assert len(raw_files) == 8
    assert len({path.name for path in raw_files}) == 8
    assert len(identities) == 8
    assert all(identity["concurrency_profile"] == profile for identity in identities)


@pytest.mark.parametrize(("provider", "model", "response"), PROVIDERS)
def test_text_only_polish_fake_e2e_contains_no_image_payload(
    tmp_path: Path,
    provider: str,
    model: str,
    response: Callable[[dict[str, Any]], HTTPResponse],
) -> None:
    transport = FakeHTTPTransport(
        [
            response(
                {
                    "title": "Polished title",
                    "caption": "Polished Chinese caption.",
                    "caption_en": "Polished English caption.",
                }
            )
        ]
    )
    client = _client(provider, model, transport, tmp_path)
    processor = PolishProcessor(
        client,
        concurrency=1,
        prompts_dir=str(REPO / "polish_prompts"),
        max_attempts=4,
    )

    result = run(
        processor.process_records(
            [
                {
                    "title": "Original title",
                    "caption": "Original Chinese caption.",
                    "caption_en": "Original English caption.",
                    "route_auto": "none",
                    "polish_prompt": "N-1-标准多样性版",
                }
            ]
        )
    )

    assert result[0]["r_title"] == "Polished title"
    assert result[0]["polish_attempts"] == 1
    assert client.calls == [
        {
            "stage": "polish",
            "asset_id": client.calls[0]["asset_id"],
            "image_attached": False,
            "provider": client.provider,
            "model": client.model,
        }
    ]
    request = transport.requests[0]
    if provider == "gemini":
        parts = request.json_body["contents"][0]["parts"]
        assert parts == [{"text": parts[0]["text"]}]
        assert "inlineData" not in json.dumps(request.json_body)
    else:
        content = request.json_body["messages"][0]["content"]
        assert [part["type"] for part in content] == ["text"]
        assert '"type": "image"' not in json.dumps(request.json_body)


def test_polish_preserves_bounded_same_provider_retry_semantics(tmp_path: Path) -> None:
    first = {
        "title": "First title",
        "caption": "Only one paragraph.",
        "caption_en": "Only one paragraph.",
    }
    second = {
        "title": "Second title",
        "caption": "First paragraph.\nSecond paragraph.",
        "caption_en": "First paragraph.\nSecond paragraph.",
    }
    transport = FakeHTTPTransport([_gemini_success(first), _gemini_success(second)])
    client = _client("gemini", "gemini-3.6-flash", transport, tmp_path)
    processor = PolishProcessor(
        client,
        concurrency=1,
        prompts_dir=str(REPO / "polish_prompts"),
        max_attempts=4,
    )

    result = run(
        processor.process_records(
            [
                {
                    "title": "Original title",
                    "caption": "Original caption.",
                    "caption_en": "Original English caption.",
                    "route_auto": "single",
                    "polish_prompt": "S-1-标准多样性版",
                }
            ]
        )
    )

    assert result[0]["r_title"] == "Second title"
    assert result[0]["polish_attempts"] == 2
    assert len(transport.requests) == 2
    assert {call["provider"] for call in client.calls} == {"gemini"}
