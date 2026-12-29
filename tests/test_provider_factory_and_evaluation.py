from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

import imgdesc.provider_adapter_common as provider_common
import imgdesc.evaluation as evaluation_module
from imgdesc.cli import main
from imgdesc.contracts import stage_schema_identity
from imgdesc.evaluation import (
    EvaluationAuthorizationError,
    EvaluationPlanError,
    preflight_evaluation_plan,
    run_evaluation_plan,
)
from imgdesc.imaging import (
    image_encoder_identity,
    image_preparation_policy_identity,
    prepared_image_sync,
)
from imgdesc.manifest import (
    inventory,
    load_manifest,
    resolve_asset_path,
    save_manifest,
)
from imgdesc.prompts import PROMPT_VERSION, prompt_sha256_by_stage
from imgdesc.provider_factory import (
    ProviderFactoryError,
    build_provider_adapter,
    create_real_http_transport,
    load_provider_factory_spec,
)
from imgdesc.provider_http import FakeHTTPTransport

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = REPO_ROOT / "models.yaml"


def _sha(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _plan(
    root: Path,
    manifest_path: Path,
    *,
    now: datetime,
    source_commit: str,
    task_id: str = "test-evaluation-plan",
    provider: str = "gemini",
    model_id: str = "gemini-3.6-flash",
) -> dict:
    spec = load_provider_factory_spec(
        MODELS_PATH, provider=provider, model_id=model_id
    )
    adapter = build_provider_adapter(
        spec,
        transport=create_real_http_transport(spec),
        effective_retry_attempts=1,
    )
    manifest = load_manifest(manifest_path)
    asset = manifest.assets[0]
    with prepared_image_sync(
        resolve_asset_path(manifest, asset),
        asset.asset_id,
        temp_root=root / ".tmp" / task_id / "prepared-images",
    ) as prepared:
        upload_record = prepared.identity_record(
            asset_id=asset.asset_id,
            source_sha256=asset.asset_id,
        )
    provider_prompt_identity = getattr(adapter, "prompt_sha256_by_stage", None)
    prompt_hashes = (
        provider_prompt_identity()
        if callable(provider_prompt_identity)
        else prompt_sha256_by_stage()
    )
    return {
        "plan_version": "imgdesc-evaluation-plan-v0.2",
        "task_id": task_id,
        "source_commit": source_commit,
        "created_at": (now - timedelta(minutes=1)).isoformat(),
        "expires_at": (now + timedelta(hours=1)).isoformat(),
        "provider": provider,
        "protocol": spec.protocol,
        "model_id": model_id,
        "mode": "single_call",
        "stage_plan": ["single"],
        "sample_manifest_path": _relative(root, manifest_path),
        "sample_manifest_sha256": _sha(manifest_path),
        "asset_id_allowlist": [asset.asset_id],
        "upload_derivatives": [upload_record],
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256_by_stage": {"single": prompt_hashes["single"]},
        "response_schema_sha256_by_stage": {
            "single": stage_schema_identity("single")[1]
        },
        "request_schema_sha256": adapter.adapter_identity.request_schema_sha256,
        "image_preparation_profile": image_preparation_policy_identity(),
        "base_url": spec.base_url,
        "resolved_endpoint": spec.resolved_endpoint,
        "non_secret_header_identity": dict(
            adapter.adapter_identity.non_secret_header_identity
        ),
        "provider_factory_config_sha256": spec.config_identity_sha256,
        "transport_identity": dict(adapter.adapter_identity.transport_identity),
        "call_budget": 1,
        "runtime_retry_attempts_max": spec.retry_attempts,
        "effective_retry_attempts": 1,
        "concurrency_profile": {
            "global": 1,
            "probe": 1,
            "gen": 1,
            "batch_size": 1,
        },
        "key_env_name": spec.key_env_name,
        "raw_evidence_dir": f".tmp/{task_id}/raw-responses",
        "state_db_path": f".tmp/{task_id}/evaluation-state.sqlite3",
        "network_authorized": False,
        "human_authorization_reference": "",
        "stop_conditions": [
            "budget_exhausted",
            "identity_mismatch",
            "evidence_write_failure",
            "non_admissible_finish_reason",
            "authorization_revoked",
        ],
    }


def _manifest(root: Path, make_image) -> Path:
    image = make_image(root / "inputs" / "sample.jpg")
    manifest = inventory(image.parent)
    path = root / "evidence" / "manifest.json"
    save_manifest(manifest, path)
    return path


def _write_plan(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def test_factory_is_deterministic_and_never_reads_secret(monkeypatch):
    class ExplodingEnvironment(dict):
        def get(self, *_args, **_kwargs):
            raise AssertionError("factory read an API key")

    monkeypatch.setattr(provider_common.os, "environ", ExplodingEnvironment())
    cases = [
        (
            "gemini",
            "gemini-3.6-flash",
            "google_generate_content",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent",
        ),
        (
            "gemini",
            "gemini-3.5-flash-lite",
            "google_generate_content",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
        ),
        (
            "kimi_coding_plan",
            "k3",
            "anthropic_messages_compatible",
            "https://api.kimi.com/coding/v1/messages",
        ),
        (
            "kimi_coding_plan",
            "k3-256k",
            "anthropic_messages_compatible",
            "https://api.kimi.com/coding/v1/messages",
        ),
        (
            "kimi_coding_plan",
            "kimi-for-coding",
            "anthropic_messages_compatible",
            "https://api.kimi.com/coding/v1/messages",
        ),
        (
            "kimi_coding_plan",
            "kimi-for-coding-highspeed",
            "anthropic_messages_compatible",
            "https://api.kimi.com/coding/v1/messages",
        ),
    ]
    for provider, model_id, protocol, endpoint in cases:
        first = load_provider_factory_spec(
            MODELS_PATH, provider=provider, model_id=model_id
        )
        second = load_provider_factory_spec(
            MODELS_PATH, provider=provider, model_id=model_id
        )
        assert first == second
        adapter = build_provider_adapter(
            first, transport=FakeHTTPTransport([])
        )
        assert adapter.protocol == protocol
        assert adapter.adapter_identity.resolved_endpoint == endpoint
        assert (
            adapter.adapter_identity.provider_factory_config_sha256
            == first.config_identity_sha256
        )


def test_factory_fails_closed_on_config_conflict(tmp_path):
    data = yaml.safe_load(MODELS_PATH.read_text(encoding="utf-8"))
    data["models"]["gemini_3_6_flash"]["resolved_endpoint"] = (
        "https://example.invalid/wrong"
    )
    changed = tmp_path / "models.yaml"
    changed.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ProviderFactoryError, match="endpoint"):
        load_provider_factory_spec(
            changed, provider="gemini", model_id="gemini-3.6-flash"
        )


def test_factory_effective_retry_is_bounded_and_explicit_in_identity():
    spec = load_provider_factory_spec(
        MODELS_PATH, provider="gemini", model_id="gemini-3.6-flash"
    )
    adapter = build_provider_adapter(
        spec,
        transport=FakeHTTPTransport([]),
        effective_retry_attempts=1,
    )
    identity = adapter.adapter_identity
    assert spec.retry_attempts == 2
    assert identity.runtime_retry_attempts_max == 2
    assert identity.retry_attempts == 1
    assert identity.run_identity_payload()["runtime_retry_attempts_max"] == 2
    assert identity.run_identity_payload()["effective_retry_attempts"] == 1
    for invalid in (0, 3):
        with pytest.raises(ProviderFactoryError, match="runtime maximum"):
            build_provider_adapter(
                spec,
                transport=FakeHTTPTransport([]),
                effective_retry_attempts=invalid,
            )


def test_synthetic_one_image_one_call_plan_is_not_authorized(tmp_path, make_image):
    # Public repository does not retain private historical smoke plan artifacts.
    manifest_path = _manifest(tmp_path, make_image)
    template = _plan(
        tmp_path, manifest_path,
        now=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        source_commit="a" * 40,
        task_id="synthetic-disabled-plan",
    )
    template["upload_derivatives"] = []
    spec = load_provider_factory_spec(
        MODELS_PATH, provider="gemini", model_id="gemini-3.6-flash"
    )
    adapter = build_provider_adapter(
        spec,
        transport=create_real_http_transport(spec),
        effective_retry_attempts=1,
    )
    assert template["provider"] == "gemini"
    assert template["protocol"] == "google_generate_content"
    assert template["model_id"] == "gemini-3.6-flash"
    assert template["mode"] == "single_call"
    assert template["stage_plan"] == ["single"]
    assert len(template["asset_id_allowlist"]) == 1
    assert template["effective_retry_attempts"] == 1
    assert template["runtime_retry_attempts_max"] == spec.retry_attempts == 2
    assert template["call_budget"] == 1
    assert template["concurrency_profile"] == {
        "global": 1,
        "probe": 1,
        "gen": 1,
        "batch_size": 1,
    }
    assert template["network_authorized"] is False
    assert template["human_authorization_reference"] == ""
    assert template["upload_derivatives"] == []
    assert template["image_preparation_profile"] == image_preparation_policy_identity()
    assert template["base_url"] == spec.base_url
    assert template["resolved_endpoint"] == spec.resolved_endpoint
    assert template["request_schema_sha256"] == (
        adapter.adapter_identity.request_schema_sha256
    )
    assert template["prompt_sha256_by_stage"] == {
        "single": prompt_sha256_by_stage()["single"]
    }
    assert template["response_schema_sha256_by_stage"] == {
        "single": stage_schema_identity("single")[1]
    }
    assert template["non_secret_header_identity"] == dict(
        adapter.adapter_identity.non_secret_header_identity
    )
    assert template["provider_factory_config_sha256"] == spec.config_identity_sha256
    assert template["transport_identity"] == dict(
        adapter.adapter_identity.transport_identity
    )
    assert "kimi" not in json.dumps(template, ensure_ascii=False).lower()


def test_disabled_plan_preflight_and_eval_run_are_zero_key_zero_socket(
    tmp_path, make_image, monkeypatch
):
    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    source_commit = "a" * 40
    manifest_path = _manifest(tmp_path, make_image)
    plan_path = _write_plan(
        tmp_path / "plan.json",
        _plan(tmp_path, manifest_path, now=now, source_commit=source_commit),
    )

    original_environment = provider_common.os.environ

    class GuardedEnvironment(dict):
        def get(self, key, *args, **kwargs):
            if key in {"GEMINI_API_KEY", "KIMI_CODING_API_KEY"}:
                raise AssertionError("preflight read an API key")
            return original_environment.get(key, *args, **kwargs)

    def forbidden_socket(*_args, **_kwargs):
        raise AssertionError("preflight opened a socket")

    monkeypatch.setattr(provider_common.os, "environ", GuardedEnvironment())
    monkeypatch.setattr(socket, "create_connection", forbidden_socket)
    preflight = preflight_evaluation_plan(
        plan_path,
        models_path=MODELS_PATH,
        repository_root=tmp_path,
        expected_source_commit=source_commit,
        now=now,
    )
    assert preflight.runnable is False
    assert preflight.report()["provider_calls_used"] == 0
    assert preflight.report()["api_key_reads_used"] == 0
    assert preflight.report()["external_network_calls_used"] == 0
    assert preflight.report()["runtime_retry_attempts_max"] == 2
    assert preflight.report()["effective_retry_attempts"] == 1
    assert preflight.report()["worst_case_calls_per_asset"] == 1
    assert preflight.report()["maximum_complete_assets"] == 1
    assert preflight.report()["image_encoder_identity"] == image_encoder_identity()
    assert preflight.report()["metadata_stripping_result"] == "passed"
    assert preflight.report()["upload_identity_result"] == "passed"
    with pytest.raises(EvaluationAuthorizationError, match="disabled"):
        asyncio.run(
            run_evaluation_plan(
                plan_path,
                models_path=MODELS_PATH,
                repository_root=tmp_path,
                expected_source_commit=source_commit,
                now=now,
            )
        )


def test_upload_identity_mismatch_fails_before_key_or_socket(
    tmp_path, make_image, monkeypatch
):
    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    source_commit = "a" * 40
    manifest_path = _manifest(tmp_path, make_image)
    plan = _plan(tmp_path, manifest_path, now=now, source_commit=source_commit)
    plan["upload_derivatives"][0]["upload_derivative_sha256"] = (
        "sha256:" + "0" * 64
    )
    plan_path = _write_plan(tmp_path / "wrong-upload.json", plan)

    class GuardedEnvironment(dict):
        def get(self, key, *_args, **_kwargs):
            if key in {"GEMINI_API_KEY", "KIMI_CODING_API_KEY"}:
                raise AssertionError("preflight read an API key")
            return ""

    def forbidden_socket(*_args, **_kwargs):
        raise AssertionError("preflight opened a socket")

    monkeypatch.setattr(provider_common.os, "environ", GuardedEnvironment())
    monkeypatch.setattr(socket, "create_connection", forbidden_socket)
    with pytest.raises(EvaluationPlanError, match="upload derivative identity"):
        preflight_evaluation_plan(
            plan_path,
            models_path=MODELS_PATH,
            repository_root=tmp_path,
            expected_source_commit=source_commit,
            now=now,
        )


def test_freeze_uploads_tool_is_atomic_zero_key_and_zero_network(
    tmp_path, make_image, monkeypatch, capsys
):
    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    source_commit = "a" * 40
    task_id = "test-freeze-upload-identities"
    manifest_path = _manifest(tmp_path, make_image)
    plan = _plan(
        tmp_path,
        manifest_path,
        now=now,
        source_commit=source_commit,
        task_id=task_id,
    )
    expected_record = copy.deepcopy(plan["upload_derivatives"][0])
    plan["upload_derivatives"] = []
    template_path = _write_plan(tmp_path / "template.json", plan)
    output_relative = Path(".tmp") / task_id / "frozen-plan.json"

    class GuardedEnvironment(dict):
        def get(self, key, *_args, **_kwargs):
            if key in {"GEMINI_API_KEY", "KIMI_CODING_API_KEY"}:
                raise AssertionError("freeze tool read an API key")
            return ""

    def forbidden_socket(*_args, **_kwargs):
        raise AssertionError("freeze tool opened a socket")

    monkeypatch.setattr(provider_common.os, "environ", GuardedEnvironment())
    monkeypatch.setattr(socket, "create_connection", forbidden_socket)
    exit_code = main(
        [
            "eval-freeze-uploads",
            "--plan-template",
            str(template_path),
            "--output",
            str(output_relative),
            "--repository-root",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    output_path = tmp_path / output_relative
    frozen = json.loads(output_path.read_text(encoding="utf-8"))
    assert frozen["upload_derivatives"] == [expected_record]
    assert report["frozen_plan"] == output_relative.as_posix()
    assert report["evaluation_plan_sha256"] == _sha(output_path)
    assert report["metadata_stripping_result"] == "passed"
    assert report["provider_calls_used"] == 0
    assert report["api_key_reads_used"] == 0
    assert report["external_network_calls_used"] == 0
    assert not list((tmp_path / ".tmp" / task_id / "prepared-images").iterdir())

    preflight = preflight_evaluation_plan(
        output_path,
        models_path=MODELS_PATH,
        repository_root=tmp_path,
        expected_source_commit=source_commit,
        now=now,
    )
    assert preflight.runnable is False


def test_kimi_plan_hashes_the_effective_schema_augmented_prompt(
    tmp_path, make_image
):
    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    source_commit = "a" * 40
    manifest_path = _manifest(tmp_path, make_image)
    plan = _plan(
        tmp_path,
        manifest_path,
        now=now,
        source_commit=source_commit,
        provider="kimi_coding_plan",
        model_id="k3",
    )
    assert plan["prompt_sha256_by_stage"]["single"] != prompt_sha256_by_stage()[
        "single"
    ]
    path = _write_plan(tmp_path / "kimi-plan.json", plan)
    preflight_evaluation_plan(
        path,
        models_path=MODELS_PATH,
        repository_root=tmp_path,
        expected_source_commit=source_commit,
        now=now,
    )

    plan["prompt_sha256_by_stage"] = {
        "single": prompt_sha256_by_stage()["single"]
    }
    path = _write_plan(tmp_path / "kimi-plan-wrong.json", plan)
    with pytest.raises(EvaluationPlanError, match="prompt content"):
        preflight_evaluation_plan(
            path,
            models_path=MODELS_PATH,
            repository_root=tmp_path,
            expected_source_commit=source_commit,
            now=now,
        )


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda plan: plan.update(source_commit="b" * 40), "source commit"),
        (
            lambda plan: plan.update(sample_manifest_sha256="sha256:" + "0" * 64),
            "manifest file SHA-256",
        ),
        (
            lambda plan: plan["prompt_sha256_by_stage"].update(
                single="sha256:" + "1" * 64
            ),
            "prompt content",
        ),
        (lambda plan: plan.update(stage_plan=["probe", "gen"]), "stage plan"),
        (
            lambda plan: plan.update(effective_retry_attempts=3),
            "effective retry",
        ),
        (
            lambda plan: plan.update(
                resolved_endpoint="https://example.invalid/wrong"
            ),
            "resolved_endpoint",
        ),
    ],
)
def test_plan_identity_conflicts_fail_closed(
    tmp_path, make_image, mutator, message
):
    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    source_commit = "a" * 40
    manifest_path = _manifest(tmp_path, make_image)
    plan = _plan(tmp_path, manifest_path, now=now, source_commit=source_commit)
    mutator(plan)
    path = _write_plan(tmp_path / "plan.json", plan)
    with pytest.raises(EvaluationPlanError, match=message):
        preflight_evaluation_plan(
            path,
            models_path=MODELS_PATH,
            repository_root=tmp_path,
            expected_source_commit=source_commit,
            now=now,
        )


def test_expired_plan_and_plan_file_changes_get_new_identity(tmp_path, make_image):
    now = datetime(2026, 8, 6, 12, 0, tzinfo=timezone.utc)
    source_commit = "a" * 40
    manifest_path = _manifest(tmp_path, make_image)
    plan = _plan(tmp_path, manifest_path, now=now, source_commit=source_commit)
    first_path = _write_plan(tmp_path / "plan-a.json", plan)
    first = preflight_evaluation_plan(
        first_path,
        models_path=MODELS_PATH,
        repository_root=tmp_path,
        expected_source_commit=source_commit,
        now=now,
    )

    changed = copy.deepcopy(plan)
    changed["stop_conditions"] = list(reversed(changed["stop_conditions"]))
    second_path = _write_plan(tmp_path / "plan-b.json", changed)
    second = preflight_evaluation_plan(
        second_path,
        models_path=MODELS_PATH,
        repository_root=tmp_path,
        expected_source_commit=source_commit,
        now=now,
    )
    assert first.plan_sha256 != second.plan_sha256

    expired = copy.deepcopy(plan)
    expired["created_at"] = (now - timedelta(hours=2)).isoformat()
    expired["expires_at"] = (now - timedelta(hours=1)).isoformat()
    expired_path = _write_plan(tmp_path / "expired.json", expired)
    with pytest.raises(EvaluationPlanError, match="time window"):
        preflight_evaluation_plan(
            expired_path,
            models_path=MODELS_PATH,
            repository_root=tmp_path,
            expected_source_commit=source_commit,
            now=now,
        )


def test_cli_exposes_preflight_and_blocks_disabled_eval_run(
    tmp_path, make_image, capsys, monkeypatch
):
    now = datetime.now(timezone.utc)
    head = "a" * 40
    monkeypatch.setattr(evaluation_module, "_current_head", lambda _root: head)
    manifest_path = _manifest(tmp_path, make_image)
    plan = _plan(
        tmp_path,
        manifest_path,
        now=now,
        source_commit=head,
        task_id="test-eval-cli",
    )
    plan_path = _write_plan(tmp_path / "cli-plan.json", plan)
    exit_code = main(
        [
            "eval-preflight",
            "--plan",
            str(plan_path),
            "--models",
            str(MODELS_PATH),
            "--repository-root",
            str(tmp_path),
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["runnable"] is False
    assert report["external_network_calls_used"] == 0

    exit_code = main(
        [
            "eval-run",
            "--plan",
            str(plan_path),
            "--models",
            str(MODELS_PATH),
            "--repository-root",
            str(tmp_path),
        ]
    )
    assert exit_code == 2
    error = json.loads(capsys.readouterr().err)
    assert error["error"] == "EvaluationAuthorizationError", error
