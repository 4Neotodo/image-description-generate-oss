from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace

import pytest

import imgdesc.pipeline as pipeline_module
from imgdesc.manifest import inventory
from imgdesc.pipeline import (
    PipelineRunner,
    RunOptions,
    make_run_id,
    make_run_identity_payload,
)
from imgdesc.provider_identity import (
    REQUEST_IDENTITY_VERSION,
    RESPONSE_EVIDENCE_VERSION,
    RequestIdentity,
    sha256_canonical,
)
from imgdesc.providers import MockVisionProvider
from imgdesc.response_evidence import (
    RAW_RESPONSE_EVIDENCE_VERSION,
    RawResponseEvidenceError,
    RawResponseEvidenceWriter,
)
from imgdesc.state import StateError, StateStore


def test_raw_response_file_and_sqlite_evidence_identity_close(tmp_path, make_image):
    body = b'{"provider":"fake","result":true}'
    run_id = "run-evidence-test"
    asset_id = "sha256:" + hashlib.sha256(b"asset").hexdigest()
    writer = RawResponseEvidenceWriter(tmp_path / "raw-responses")
    raw = writer.write(
        run_id=run_id,
        asset_id=asset_id,
        stage="single",
        attempt=1,
        body=body,
    )
    assert raw["raw_response_evidence_version"] == RAW_RESPONSE_EVIDENCE_VERSION
    assert raw["raw_response_relative_path"].startswith(
        f"{run_id}__{asset_id.removeprefix('sha256:')}__single__attempt-001"
    )
    assert raw["raw_response_byte_length"] == len(body)
    assert raw["raw_response_sha256"] == "sha256:" + hashlib.sha256(body).hexdigest()
    assert (writer.root / raw["raw_response_relative_path"]).read_bytes() == body
    assert writer.write(
        run_id=run_id,
        asset_id=asset_id,
        stage="single",
        attempt=1,
        body=body,
    ) == raw
    with pytest.raises(RawResponseEvidenceError, match="different bytes"):
        writer.write(
            run_id=run_id,
            asset_id=asset_id,
            stage="single",
            attempt=1,
            body=b"different",
        )

    image = make_image(tmp_path / "inputs" / "sample.jpg")
    manifest = inventory(image.parent)
    asset_id = manifest.assets[0].asset_id
    identity_fields = {
        "identity_version": REQUEST_IDENTITY_VERSION,
        "asset_id": asset_id,
    }
    identity = RequestIdentity(
        fields=identity_fields,
        identity_sha256=sha256_canonical(identity_fields),
    )
    evidence = {
        "evidence_version": RESPONSE_EVIDENCE_VERSION,
        "request_identity": identity.to_dict(),
        "provider": "fake",
        "protocol": "offline_fake",
        "asset_id": asset_id,
        "stage": "single",
        "attempt": 1,
        "started_at": "2026-08-06T00:00:00+00:00",
        "finished_at": "2026-08-06T00:00:01+00:00",
        "latency_ms": 1,
        "http_status": 200,
        "finish_reason": "STOP",
        "usage_metadata": {"input": 1, "output": 1},
        "model_version": "fake-v1",
        "response_id": "response-1",
        "schema_validation_status": "passed",
        "error_class": "",
        "error_signature": "",
        "provider_error_identity": {},
        "transport_attempted": True,
        **writer.write(
            run_id="run-state-evidence",
            asset_id=asset_id,
            stage="single",
            attempt=1,
            body=body,
        ),
    }
    with StateStore(tmp_path / "state.sqlite3") as state:
        state.create_run(
            run_id="run-state-evidence",
            manifest_id=manifest.manifest_id,
            manifest_root=manifest.root,
            mode="single_call",
            provider="fake",
            model="fake-v1",
            prompt_version="test",
            run_identity={"test": True},
            forced=False,
        )
        state.seed_assets("run-state-evidence", manifest)
        state.record_provider_evidence("run-state-evidence", evidence)
        stored = state.provider_evidence(
            "run-state-evidence", asset_id=asset_id
        )[0]
    assert stored["raw_response_sha256"] == evidence["raw_response_sha256"]
    assert stored["request_identity"] == identity.to_dict()


def test_raw_evidence_write_failure_is_explicit(tmp_path):
    blocked_root = tmp_path / "not-a-directory"
    blocked_root.write_text("occupied", encoding="utf-8")
    writer = RawResponseEvidenceWriter(blocked_root)
    with pytest.raises(RawResponseEvidenceError, match="persisted"):
        writer.write(
            run_id="run-write-failure",
            asset_id="sha256:" + ("d" * 64),
            stage="single",
            attempt=1,
            body=b"{}",
        )


def test_run_identity_tracks_prompt_schema_transport_factory_and_plan(
    tmp_path, make_image, monkeypatch
):
    image = make_image(tmp_path / "inputs" / "sample.jpg")
    manifest = inventory(image.parent)
    provider = MockVisionProvider()
    baseline_options = RunOptions(processed_dir=None)
    baseline = make_run_id(manifest, provider, baseline_options)
    payload = make_run_identity_payload(manifest, provider, baseline_options)
    assert payload["run_identity_version"] == "imgdesc-run-identity-v0.3"
    assert payload["prompt_sha256_by_stage"]["single"].startswith("sha256:")
    assert payload["response_schema_sha256_by_stage"]["single"].startswith("sha256:")
    assert payload["request_schema_sha256"].startswith("sha256:")
    assert payload["transport_identity"]["network_enabled"] is False

    original_prompt_hashes = pipeline_module.prompt_sha256_by_stage

    def changed_prompt_hashes():
        values = original_prompt_hashes()
        values["single"] = "sha256:" + ("1" * 64)
        return values

    monkeypatch.setattr(
        pipeline_module, "prompt_sha256_by_stage", changed_prompt_hashes
    )
    assert make_run_id(manifest, provider, baseline_options) != baseline
    monkeypatch.setattr(
        pipeline_module, "prompt_sha256_by_stage", original_prompt_hashes
    )

    original_schema_identity = pipeline_module.stage_schema_identity

    def changed_schema_identity(stage):
        version, digest, schema = original_schema_identity(stage)
        return version, "sha256:" + ("2" * 64), schema

    monkeypatch.setattr(
        pipeline_module, "stage_schema_identity", changed_schema_identity
    )
    assert make_run_id(manifest, provider, baseline_options) != baseline
    monkeypatch.setattr(
        pipeline_module, "stage_schema_identity", original_schema_identity
    )

    provider.adapter_identity = replace(
        provider.adapter_identity,
        transport_identity={"transport_version": "changed"},
    )
    transport_changed = make_run_id(manifest, provider, baseline_options)
    assert transport_changed != baseline
    provider.adapter_identity = replace(
        provider.adapter_identity,
        provider_factory_config_sha256="sha256:" + ("3" * 64),
    )
    assert make_run_id(manifest, provider, baseline_options) != transport_changed

    first_plan = RunOptions(
        processed_dir=None,
        evaluation_plan_sha256="sha256:" + ("4" * 64),
    )
    second_plan = replace(
        first_plan, evaluation_plan_sha256="sha256:" + ("5" * 64)
    )
    assert make_run_id(manifest, provider, first_plan) != make_run_id(
        manifest, provider, second_plan
    )


def test_resume_fails_closed_when_prompt_content_changes_without_version(
    tmp_path, make_image, monkeypatch
):
    image = make_image(tmp_path / "inputs" / "sample.jpg")
    manifest = inventory(image.parent)
    options = RunOptions(processed_dir=None)
    provider = MockVisionProvider()
    state_path = tmp_path / "resume.sqlite3"
    with StateStore(state_path) as state:
        summary = asyncio.run(PipelineRunner(provider, options).run(manifest, state))

    original = pipeline_module.prompt_sha256_by_stage

    def changed():
        values = original()
        values["single"] = "sha256:" + ("9" * 64)
        return values

    monkeypatch.setattr(pipeline_module, "prompt_sha256_by_stage", changed)
    with StateStore(state_path) as state:
        with pytest.raises(StateError, match="run identity mismatch"):
            asyncio.run(
                PipelineRunner(MockVisionProvider(), options).run(
                    manifest, state, resume_run_id=summary["run_id"]
                )
            )
