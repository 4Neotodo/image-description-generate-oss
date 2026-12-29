from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from imgdesc.manifest import inventory, sha256_file
from imgdesc.pipeline import (
    PipelineError,
    PipelineRunner,
    ProviderBudgetError,
    RunOptions,
    make_run_id,
)
from imgdesc.providers import (
    CapabilityError,
    MockVisionProvider,
    ProviderCapabilities,
    ProviderHTTPError,
)
from imgdesc.state import StateError, StateStore


def _create_manifest(tmp_path, make_image, count=3, *, large=False):
    root = tmp_path / "input"
    size = (2100, 12) if large else (32, 24)
    for index in range(count):
        make_image(
            root / f"image-{index}.jpg",
            color=((index * 71) % 256, (index * 113 + 17) % 256, (index * 43 + 91) % 256),
            size=size,
        )
    return inventory(root)


def _factory(final_payload, probe_payload):
    def factory(request):
        if request.stage == "probe":
            return dict(probe_payload)
        return final_payload(title=f"标题-{request.asset_id[-8:]}")

    return factory


def test_out_of_order_completion_is_bound_to_asset_id(tmp_path, make_image, final_payload, probe_payload):
    manifest = _create_manifest(tmp_path, make_image, 4)
    delays = {
        (asset.asset_id, "single"): delay
        for asset, delay in zip(manifest.assets, [0.04, 0.01, 0.03, 0.0], strict=True)
    }
    provider = MockVisionProvider(_factory(final_payload, probe_payload), delays=delays)
    options = RunOptions(concurrency=4, processed_dir=tmp_path / "processed")
    state_path = tmp_path / "state.sqlite3"
    with StateStore(state_path) as state:
        summary = asyncio.run(PipelineRunner(provider, options).run(manifest, state))
        rows = state.asset_rows(summary["run_id"])
    assert summary["counts"] == {"review_required": 4}
    assert {row["asset_id"] for row in rows} == {
        row["result"]["asset_id"] for row in rows
    }
    for row in rows:
        assert row["result"]["title"].endswith(row["asset_id"][-8:])


def test_two_stage_semaphores_are_real_limits(tmp_path, make_image, final_payload, probe_payload):
    manifest = _create_manifest(tmp_path, make_image, 8)
    delays = {}
    for asset in manifest.assets:
        delays[(asset.asset_id, "probe")] = 0.02
        delays[(asset.asset_id, "gen")] = 0.02
    provider = MockVisionProvider(_factory(final_payload, probe_payload), delays=delays)
    options = RunOptions(
        mode="two_stage",
        concurrency=6,
        probe_concurrency=2,
        gen_concurrency=3,
        processed_dir=None,
    )
    with StateStore(tmp_path / "state.sqlite3") as state:
        summary = asyncio.run(PipelineRunner(provider, options).run(manifest, state))
    assert summary["counts"] == {"review_required": 8}
    assert 1 < provider.max_active_by_stage["probe"] <= 2
    assert 1 < provider.max_active_by_stage["gen"] <= 3


def test_single_asset_failure_does_not_abort_batch(tmp_path, make_image, final_payload, probe_payload):
    manifest = _create_manifest(tmp_path, make_image, 3)
    failed_id = manifest.assets[1].asset_id
    provider = MockVisionProvider(
        _factory(final_payload, probe_payload),
        failure_plan={(failed_id, "single"): [ProviderHTTPError(400)]},
    )
    with StateStore(tmp_path / "state.sqlite3") as state:
        summary = asyncio.run(
            PipelineRunner(provider, RunOptions(processed_dir=None)).run(manifest, state)
        )
        rows = {row["asset_id"]: row for row in state.asset_rows(summary["run_id"])}
    assert summary["counts"] == {"failed": 1, "review_required": 2}
    assert rows[failed_id]["error_code"] == "PROVIDER_ERROR"


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_transient_http_errors_obey_fixed_retry_budget(
    tmp_path, make_image, final_payload, probe_payload, status
):
    manifest = _create_manifest(tmp_path, make_image, 1)
    asset_id = manifest.assets[0].asset_id
    provider = MockVisionProvider(
        _factory(final_payload, probe_payload),
        failure_plan={(asset_id, "single"): [ProviderHTTPError(status)]},
    )
    with StateStore(tmp_path / f"state-{status}.sqlite3") as state:
        summary = asyncio.run(
            PipelineRunner(
                provider, RunOptions(retry_attempts=2, processed_dir=None)
            ).run(manifest, state)
        )
        evidence = state.provider_evidence(summary["run_id"], asset_id=asset_id)
    assert summary["counts"] == {"review_required": 1}
    assert provider.calls.count((asset_id, "single")) == 2
    assert [item["attempt"] for item in evidence] == [1, 2]
    assert evidence[0]["schema_validation_status"] == "not_run"
    assert evidence[1]["schema_validation_status"] == "passed"


def test_retry_budget_exhaustion_is_explicit_failure(tmp_path, make_image, final_payload, probe_payload):
    manifest = _create_manifest(tmp_path, make_image, 1)
    asset_id = manifest.assets[0].asset_id
    provider = MockVisionProvider(
        _factory(final_payload, probe_payload),
        failure_plan={
            (asset_id, "single"): [ProviderHTTPError(429), ProviderHTTPError(429)]
        },
    )
    with StateStore(tmp_path / "state.sqlite3") as state:
        summary = asyncio.run(
            PipelineRunner(
                provider, RunOptions(retry_attempts=2, processed_dir=None)
            ).run(manifest, state)
        )
    assert summary["counts"] == {"failed": 1}
    assert provider.calls.count((asset_id, "single")) == 2


@pytest.mark.parametrize(
    "invalid_payload",
    [
        "```json\n{}\n```",
        "说明文字\n{}",
        '{"schema_version":"photosite-p1-contract-v0.1"',
        {"schema_version": "photosite-p1-contract-v0.1"},
    ],
)
def test_pipeline_schema_failures_are_isolated_and_create_no_output(
    tmp_path, make_image, invalid_payload
):
    manifest = _create_manifest(tmp_path, make_image, 1)
    provider = MockVisionProvider(lambda _request: invalid_payload)
    processed = tmp_path / "processed"
    with StateStore(tmp_path / "state.sqlite3") as state:
        summary = asyncio.run(
            PipelineRunner(provider, RunOptions(processed_dir=processed)).run(manifest, state)
        )
        row = state.asset_rows(summary["run_id"])[0]
        evidence = state.provider_evidence(summary["run_id"], asset_id=row["asset_id"])
    assert summary["counts"] == {"failed": 1}
    assert row["error_code"] == "SCHEMA_ERROR"
    assert evidence[0]["schema_validation_status"] == "failed"
    assert evidence[0]["error_class"] == "ContractError"
    assert not processed.exists() or list(processed.iterdir()) == []


def test_resume_skips_completed_assets_after_cancellation(
    tmp_path, make_image, final_payload, probe_payload
):
    manifest = _create_manifest(tmp_path, make_image, 3, large=True)
    cancelled_id = manifest.assets[1].asset_id
    first_provider = MockVisionProvider(
        _factory(final_payload, probe_payload),
        failure_plan={(cancelled_id, "single"): [asyncio.CancelledError()]},
    )
    options = RunOptions(
        concurrency=1,
        batch_size=3,
        temp_root=tmp_path / "temp",
        processed_dir=tmp_path / "processed",
    )
    run_id = make_run_id(manifest, first_provider, options)
    state_path = tmp_path / "state.sqlite3"
    with StateStore(state_path) as state:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(PipelineRunner(first_provider, options).run(manifest, state))
        completed_before = state.completed_asset_ids(run_id)
        assert completed_before
        assert state.get_run(run_id)["status"] == "interrupted"

        resumed_provider = MockVisionProvider(_factory(final_payload, probe_payload))
        summary = asyncio.run(
            PipelineRunner(resumed_provider, options).run(
                manifest, state, resume_run_id=run_id
            )
        )
        resumed_ids = {asset_id for asset_id, _stage in resumed_provider.calls}
    assert completed_before.isdisjoint(resumed_ids)
    assert summary["counts"] == {"review_required": 3}
    assert list((tmp_path / "temp").iterdir()) == []


def test_same_manifest_rerun_is_idempotent_and_force_gets_new_identity(
    tmp_path, make_image, final_payload, probe_payload
):
    manifest = _create_manifest(tmp_path, make_image, 2)
    state_path = tmp_path / "state.sqlite3"
    options = RunOptions(processed_dir=tmp_path / "processed")
    first_provider = MockVisionProvider(_factory(final_payload, probe_payload))
    with StateStore(state_path) as state:
        first = asyncio.run(PipelineRunner(first_provider, options).run(manifest, state))
        output_names = sorted(path.name for path in (tmp_path / "processed").iterdir())

        second_provider = MockVisionProvider(_factory(final_payload, probe_payload))
        second = asyncio.run(PipelineRunner(second_provider, options).run(manifest, state))
        assert second["run_id"] == first["run_id"]
        assert second["reused_run"] is True
        assert second_provider.calls == []
        assert sorted(path.name for path in (tmp_path / "processed").iterdir()) == output_names

        forced_provider = MockVisionProvider(_factory(final_payload, probe_payload))
        forced = asyncio.run(
            PipelineRunner(
                forced_provider,
                RunOptions(force=True, processed_dir=tmp_path / "processed"),
            ).run(manifest, state)
        )
    assert forced["run_id"] != first["run_id"]


def test_run_identity_changes_with_retry_or_concurrency_profile(
    tmp_path, make_image
):
    manifest = _create_manifest(tmp_path, make_image, 1)
    provider = MockVisionProvider()
    baseline = make_run_id(manifest, provider, RunOptions(processed_dir=None))
    changed_retry = make_run_id(
        manifest, provider, RunOptions(retry_attempts=3, processed_dir=None)
    )
    changed_concurrency = make_run_id(
        manifest, provider, RunOptions(concurrency=1, processed_dir=None)
    )
    assert len({baseline, changed_retry, changed_concurrency}) == 3


def test_explicit_resume_rejects_retry_or_concurrency_identity_drift(
    tmp_path, make_image, final_payload, probe_payload
):
    manifest = _create_manifest(tmp_path, make_image, 1)
    state_path = tmp_path / "state.sqlite3"
    baseline_options = RunOptions(processed_dir=None)
    first_provider = MockVisionProvider(_factory(final_payload, probe_payload))
    with StateStore(state_path) as state:
        first = asyncio.run(
            PipelineRunner(first_provider, baseline_options).run(manifest, state)
        )
        for changed_options in (
            RunOptions(retry_attempts=3, processed_dir=None),
            RunOptions(concurrency=1, processed_dir=None),
        ):
            with pytest.raises(StateError, match="run identity mismatch"):
                asyncio.run(
                    PipelineRunner(
                        MockVisionProvider(_factory(final_payload, probe_payload)),
                        changed_options,
                    ).run(manifest, state, resume_run_id=first["run_id"])
                )


def test_invalid_image_fails_without_mock_call(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    (root / "broken.jpg").write_bytes(b"broken")
    manifest = inventory(root)
    provider = MockVisionProvider()
    with StateStore(tmp_path / "state.sqlite3") as state:
        summary = asyncio.run(
            PipelineRunner(provider, RunOptions(processed_dir=None)).run(manifest, state)
        )
    assert summary["counts"] == {"failed": 1}
    assert provider.calls == []


def test_source_hash_and_temp_cleanup_hold_on_success_and_failure(
    tmp_path, make_image, final_payload, probe_payload
):
    manifest = _create_manifest(tmp_path, make_image, 2, large=True)
    hashes_before = {
        asset.primary_path: sha256_file(Path(manifest.root) / asset.primary_path)
        for asset in manifest.assets
    }
    failed_id = manifest.assets[1].asset_id
    provider = MockVisionProvider(
        _factory(final_payload, probe_payload),
        failure_plan={(failed_id, "single"): [ProviderHTTPError(400)]},
    )
    temp_root = tmp_path / "temp"
    with StateStore(tmp_path / "state.sqlite3") as state:
        asyncio.run(
            PipelineRunner(
                provider,
                RunOptions(temp_root=temp_root, processed_dir=tmp_path / "processed"),
            ).run(manifest, state)
        )
    assert list(temp_root.iterdir()) == []
    assert hashes_before == {
        asset.primary_path: sha256_file(Path(manifest.root) / asset.primary_path)
        for asset in manifest.assets
    }
    assert not list((tmp_path / "processed").glob("*.tmp"))


def test_capability_preflight_and_real_budget_fail_closed(tmp_path):
    class NoVisionProvider:
        name = "bad"
        model = "bad"
        is_mock = True
        capabilities = ProviderCapabilities(False, True, True)

        async def request(self, request):  # pragma: no cover
            raise AssertionError(request)

    with pytest.raises(CapabilityError, match="vision"):
        PipelineRunner(NoVisionProvider(), RunOptions(processed_dir=None))
    with pytest.raises(ProviderBudgetError, match="call-budget 0"):
        RunOptions(call_budget=1).validate()


def test_pipeline_rejects_derived_outputs_inside_read_only_input(
    tmp_path, make_image
):
    manifest = _create_manifest(tmp_path, make_image, 1)
    with StateStore(tmp_path / "state.sqlite3") as state:
        with pytest.raises(PipelineError, match="outside the read-only input root"):
            asyncio.run(
                PipelineRunner(
                    MockVisionProvider(),
                    RunOptions(processed_dir=Path(manifest.root) / "derived"),
                ).run(manifest, state)
            )


@pytest.mark.parametrize("mode, expected_stages", [("single_call", {"single"}), ("two_stage", {"probe", "gen"})])
def test_both_modes_share_final_result_contract(
    tmp_path, make_image, final_payload, probe_payload, mode, expected_stages
):
    manifest = _create_manifest(tmp_path / mode, make_image, 1)
    provider = MockVisionProvider(_factory(final_payload, probe_payload))
    with StateStore(tmp_path / f"{mode}.sqlite3") as state:
        summary = asyncio.run(
            PipelineRunner(provider, RunOptions(mode=mode, processed_dir=None)).run(
                manifest, state
            )
        )
        result = state.asset_rows(summary["run_id"])[0]["result"]
    assert {stage for _asset, stage in provider.calls} == expected_stages
    assert {"title", "caption", "caption_en", "asset_id"}.issubset(result)
    assert all(request.prompt_version == "imgdesc-gcv-free-v0.1" for request in provider.requests)
    assert all("完整 JSON" in request.system_prompt for request in provider.requests)
    assert all("本地资产身份" in request.user_prompt for request in provider.requests)


def test_model_confidence_never_claims_human_approval(
    tmp_path, make_image, final_payload, probe_payload
):
    manifest = _create_manifest(tmp_path, make_image, 1)
    provider = MockVisionProvider(_factory(final_payload, probe_payload))
    with StateStore(tmp_path / "state.sqlite3") as state:
        summary = asyncio.run(
            PipelineRunner(provider, RunOptions(processed_dir=None)).run(manifest, state)
        )
        row = state.asset_rows(summary["run_id"])[0]
        evidence = state.provider_evidence(summary["run_id"], asset_id=row["asset_id"])
    assert row["result"]["model_confidence"] == "high"
    assert row["result"]["model_landmark"] == "测试地标"
    assert row["result"]["ok?"] == "INCOMPLETE"
    assert row["result"]["status"] == "REVIEW_REQUIRED"
    assert row["status"] == "review_required"
    assert len(evidence) == 1
    assert evidence[0]["schema_validation_status"] == "passed"
    assert evidence[0]["request_identity"]["identity_version"] == "imgdesc-request-identity-v0.3"
