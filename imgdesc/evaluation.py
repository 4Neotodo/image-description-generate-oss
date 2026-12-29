"""版本化 evaluation plan、零联网 preflight 与默认禁用的真实调用 Harness。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .call_budget import PersistentCallBudget, worst_case_calls_per_asset
from .contracts import stage_schema_identity, validate_tracked_schema
from .imaging import (
    image_encoder_identity,
    image_preparation_policy_identity,
    prepared_image_sync,
)
from .manifest import Manifest, load_manifest, resolve_asset_path, sha256_file
from .pipeline import EvaluationGate, PipelineRunner, RunOptions, make_run_id
from .prompts import PROMPT_VERSION, prompt_sha256_by_stage
from .provider_factory import (
    ProviderFactorySpec,
    build_provider_adapter,
    create_real_http_transport,
    load_provider_factory_spec,
)
from .provider_http import BudgetedHTTPTransport
from .provider_identity import sha256_canonical
from .response_evidence import RawResponseEvidenceWriter
from .state import StateStore

EVALUATION_PLAN_VERSION = "imgdesc-evaluation-plan-v0.2"
EVALUATION_PLAN_SCHEMA = "evaluation-plan.schema.v0.2.json"
_REQUIRED_STOP_CONDITIONS = frozenset(
    {
        "budget_exhausted",
        "identity_mismatch",
        "evidence_write_failure",
        "non_admissible_finish_reason",
        "authorization_revoked",
    }
)
_TASK_ID = re.compile(r"^[A-Za-z0-9._-]{1,160}$")


class EvaluationPlanError(ValueError):
    pass


class EvaluationAuthorizationError(RuntimeError):
    pass


def _sha256_bytes(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def _parse_timestamp(value: str, label: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EvaluationPlanError(f"{label} is not an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise EvaluationPlanError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _relative_path(repository_root: Path, value: str, label: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise EvaluationPlanError(f"{label} must be a repository-relative path")
    resolved = (repository_root / candidate).resolve()
    try:
        resolved.relative_to(repository_root.resolve())
    except ValueError as exc:
        raise EvaluationPlanError(f"{label} escapes the repository") from exc
    return resolved


def _current_head(repository_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository_root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise EvaluationPlanError("cannot resolve repository HEAD") from exc
    head = result.stdout.strip()
    if len(head) != 40:
        raise EvaluationPlanError("repository HEAD is not a full commit SHA")
    return head


@dataclass(frozen=True)
class EvaluationPreflight:
    plan: dict[str, Any]
    plan_path: Path
    plan_sha256: str
    repository_root: Path
    manifest_path: Path
    manifest: Manifest
    raw_evidence_dir: Path
    state_db_path: Path
    provider_spec: ProviderFactorySpec
    upload_derivative_identity_by_asset: Mapping[str, Mapping[str, Any]]
    upload_derivative_identity_sha256: str
    runnable: bool
    worst_case_calls: int

    def report(self) -> dict[str, Any]:
        budget = int(self.plan["call_budget"])
        return {
            "plan_version": self.plan["plan_version"],
            "evaluation_plan_sha256": self.plan_sha256,
            "source_commit": self.plan["source_commit"],
            "provider": self.plan["provider"],
            "protocol": self.plan["protocol"],
            "model_id": self.plan["model_id"],
            "mode": self.plan["mode"],
            "asset_count": len(self.plan["asset_id_allowlist"]),
            "call_budget": budget,
            "runtime_retry_attempts_max": self.plan[
                "runtime_retry_attempts_max"
            ],
            "effective_retry_attempts": self.plan["effective_retry_attempts"],
            "worst_case_calls_per_asset": self.worst_case_calls,
            "maximum_complete_assets": budget // self.worst_case_calls,
            "network_authorized": self.plan["network_authorized"],
            "runnable": self.runnable,
            "image_preparation_profile": self.plan[
                "image_preparation_profile"
            ],
            "image_encoder_identity": image_encoder_identity(),
            "upload_derivative_identity_sha256": (
                self.upload_derivative_identity_sha256
            ),
            "metadata_stripping_result": "passed",
            "upload_identity_result": "passed",
            "provider_calls_used": 0,
            "api_key_reads_used": 0,
            "external_network_calls_used": 0,
        }


def _read_plan_object(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationPlanError(f"cannot load evaluation plan: {exc}") from exc
    if not isinstance(value, dict):
        raise EvaluationPlanError("evaluation plan root must be an object")
    return raw, value


def _load_plan_manifest(
    root: Path, plan: Mapping[str, Any]
) -> tuple[Path, Manifest, bytes, dict[str, Any]]:
    manifest_path = _relative_path(
        root, str(plan.get("sample_manifest_path", "")), "sample manifest"
    )
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = load_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        raise EvaluationPlanError(f"sample manifest is invalid: {exc}") from exc
    if _sha256_bytes(manifest_bytes) != plan.get("sample_manifest_sha256"):
        raise EvaluationPlanError("sample manifest file SHA-256 mismatch")
    manifest_assets = {asset.asset_id: asset for asset in manifest.assets}
    allowlist = list(plan.get("asset_id_allowlist", []))
    if not allowlist or any(asset_id not in manifest_assets for asset_id in allowlist):
        raise EvaluationPlanError(
            "asset allowlist is not contained in the sample manifest"
        )
    return manifest_path, manifest, manifest_bytes, manifest_assets


def _prepare_upload_derivative_records(
    manifest: Manifest,
    allowlist: list[str],
    *,
    temp_root: Path,
) -> list[dict[str, Any]]:
    manifest_assets = {asset.asset_id: asset for asset in manifest.assets}
    records: list[dict[str, Any]] = []
    for asset_id in allowlist:
        asset = manifest_assets[asset_id]
        source = resolve_asset_path(manifest, asset)
        source_before = "sha256:" + sha256_file(source)
        if source_before != asset_id:
            raise EvaluationPlanError(
                "source SHA-256 changed after sample manifest creation"
            )
        try:
            with prepared_image_sync(
                source,
                asset_id,
                temp_root=temp_root,
            ) as prepared:
                record = prepared.identity_record(
                    asset_id=asset_id,
                    source_sha256=source_before,
                )
                if not prepared.metadata_scan["metadata_free"]:
                    raise EvaluationPlanError(
                        "upload derivative metadata scan did not pass"
                    )
        except EvaluationPlanError:
            raise
        except Exception as exc:
            raise EvaluationPlanError(
                f"cannot prepare upload derivative: {type(exc).__name__}: {exc}"
            ) from exc
        if "sha256:" + sha256_file(source) != source_before:
            raise EvaluationPlanError("source image changed during upload preparation")
        records.append(record)
    if temp_root.exists() and any(temp_root.iterdir()):
        raise EvaluationPlanError("prepared image cleanup did not complete")
    return records


def _upload_identity_map(
    records: list[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for record in records:
        asset_id = str(record.get("asset_id", ""))
        if not asset_id or asset_id in output:
            raise EvaluationPlanError("upload derivative asset identities must be unique")
        output[asset_id] = dict(record)
    return output


def _require_outside_manifest_root(
    path: Path, manifest: Manifest, label: str
) -> None:
    try:
        path.resolve().relative_to(Path(manifest.root).resolve())
    except ValueError:
        return
    raise EvaluationPlanError(f"{label} must stay outside the read-only input root")


def freeze_evaluation_plan_uploads(
    plan_template_path: str | Path,
    output_path: str | Path,
    *,
    repository_root: str | Path = ".",
) -> dict[str, Any]:
    """零 key、零联网地把实际 upload bytes 身份写入一份新 plan。"""

    root = Path(repository_root).resolve()
    template = Path(plan_template_path)
    if not template.is_absolute():
        template = root / template
    _raw, plan = _read_plan_object(template.resolve())
    if plan.get("plan_version") != EVALUATION_PLAN_VERSION:
        raise EvaluationPlanError("evaluation plan template version mismatch")
    if plan.get("image_preparation_profile") != image_preparation_policy_identity():
        raise EvaluationPlanError("image preparation profile mismatch")
    _manifest_path, manifest, _manifest_bytes, _assets = _load_plan_manifest(
        root, plan
    )
    task_id = str(plan.get("task_id", ""))
    if _TASK_ID.fullmatch(task_id) is None:
        raise EvaluationPlanError("evaluation plan task_id is invalid")
    temporary_root = (root / ".tmp").resolve()
    task_root = (temporary_root / task_id).resolve()
    try:
        task_root.relative_to(temporary_root)
    except ValueError as exc:
        raise EvaluationPlanError("evaluation task directory escapes .tmp") from exc
    _require_outside_manifest_root(task_root, manifest, "evaluation task directory")

    target = Path(output_path)
    if not target.is_absolute():
        target = root / target
    target = target.resolve()
    if target == template.resolve():
        raise EvaluationPlanError("frozen plan output must not overwrite the template")
    try:
        relative_target = target.relative_to(root).as_posix()
    except ValueError as exc:
        raise EvaluationPlanError(
            "frozen plan output must stay in the repository"
        ) from exc
    try:
        target.relative_to(task_root)
    except ValueError as exc:
        raise EvaluationPlanError(
            "frozen plan output must stay in the task .tmp directory"
        ) from exc
    _require_outside_manifest_root(target, manifest, "frozen plan output")

    records = _prepare_upload_derivative_records(
        manifest,
        list(plan["asset_id_allowlist"]),
        temp_root=task_root / "prepared-images",
    )
    plan["upload_derivatives"] = records
    try:
        frozen = validate_tracked_schema(plan, EVALUATION_PLAN_SCHEMA)
    except ValueError as exc:
        raise EvaluationPlanError(f"evaluation plan schema failed: {exc}") from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(handle)
    temporary_path = Path(temporary_name)
    serialized = (
        json.dumps(frozen, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    try:
        temporary_path.write_bytes(serialized)
        os.replace(temporary_path, target)
    finally:
        temporary_path.unlink(missing_ok=True)
    identity_by_asset = _upload_identity_map(records)
    return {
        "plan_version": EVALUATION_PLAN_VERSION,
        "frozen_plan": relative_target,
        "evaluation_plan_sha256": _sha256_bytes(serialized),
        "asset_count": len(records),
        "upload_derivative_identity_sha256": sha256_canonical(
            identity_by_asset
        ),
        "metadata_stripping_result": "passed",
        "provider_calls_used": 0,
        "api_key_reads_used": 0,
        "external_network_calls_used": 0,
    }


def preflight_evaluation_plan(
    plan_path: str | Path,
    *,
    models_path: str | Path = "models.yaml",
    repository_root: str | Path = ".",
    expected_source_commit: str | None = None,
    now: datetime | None = None,
) -> EvaluationPreflight:
    root = Path(repository_root).resolve()
    source = Path(plan_path)
    if not source.is_absolute():
        source = root / source
    source = source.resolve()
    raw, value = _read_plan_object(source)
    try:
        plan = validate_tracked_schema(value, EVALUATION_PLAN_SCHEMA)
    except ValueError as exc:
        raise EvaluationPlanError(f"evaluation plan schema failed: {exc}") from exc
    plan_sha256 = _sha256_bytes(raw)

    current_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    created_at = _parse_timestamp(plan["created_at"], "created_at")
    expires_at = _parse_timestamp(plan["expires_at"], "expires_at")
    if created_at > current_time or expires_at <= current_time or expires_at <= created_at:
        raise EvaluationPlanError("evaluation plan time window is not active")

    head = expected_source_commit or _current_head(root)
    if plan["source_commit"] != head:
        raise EvaluationPlanError("evaluation plan source commit mismatch")

    manifest_path, manifest, _manifest_bytes, _manifest_assets = _load_plan_manifest(
        root, plan
    )
    allowlist = list(plan["asset_id_allowlist"])

    stages = ["single"] if plan["mode"] == "single_call" else ["probe", "gen"]
    if plan["stage_plan"] != stages:
        raise EvaluationPlanError("stage plan conflicts with evaluation mode")
    expected_schema_hashes = {
        stage: stage_schema_identity(stage)[1] for stage in stages
    }
    if plan["prompt_version"] != PROMPT_VERSION:
        raise EvaluationPlanError("prompt version mismatch")
    if plan["response_schema_sha256_by_stage"] != expected_schema_hashes:
        raise EvaluationPlanError("response schema SHA-256 mismatch")
    if plan["image_preparation_profile"] != image_preparation_policy_identity():
        raise EvaluationPlanError("image preparation profile mismatch")

    task_root = (root / ".tmp" / plan["task_id"]).resolve()
    _require_outside_manifest_root(
        task_root, manifest, "evaluation task directory"
    )
    raw_evidence_dir = _relative_path(
        root, plan["raw_evidence_dir"], "raw evidence dir"
    )
    state_db_path = _relative_path(root, plan["state_db_path"], "state database")
    try:
        raw_relative = raw_evidence_dir.relative_to(task_root)
        state_db_path.relative_to(task_root)
    except ValueError as exc:
        raise EvaluationPlanError(
            "evaluation outputs must stay in the task .tmp directory"
        ) from exc
    if raw_relative.as_posix() != "raw-responses":
        raise EvaluationPlanError(
            "raw evidence directory must be the task raw-responses dir"
        )
    if state_db_path.suffix != ".sqlite3":
        raise EvaluationPlanError("evaluation state database must use .sqlite3")

    planned_records = [dict(record) for record in plan["upload_derivatives"]]
    if [record["asset_id"] for record in planned_records] != allowlist:
        raise EvaluationPlanError(
            "upload derivative identities must follow the asset allowlist"
        )
    for record in planned_records:
        if record["source_sha256"] != record["asset_id"]:
            raise EvaluationPlanError("source_sha256 must equal asset_id")
        if record["image_preparation_profile"] != plan[
            "image_preparation_profile"
        ]:
            raise EvaluationPlanError(
                "upload derivative preparation profile mismatch"
            )
        if record["image_encoder_identity"] != image_encoder_identity():
            raise EvaluationPlanError("image encoder identity mismatch")
    planned_identity_by_asset = _upload_identity_map(planned_records)
    actual_records = _prepare_upload_derivative_records(
        manifest,
        allowlist,
        temp_root=task_root / "prepared-images",
    )
    if actual_records != planned_records:
        raise EvaluationPlanError("upload derivative identity mismatch")
    upload_identity_sha256 = sha256_canonical(planned_identity_by_asset)

    spec = load_provider_factory_spec(
        root / Path(models_path),
        provider=plan["provider"],
        model_id=plan["model_id"],
    )
    if plan["runtime_retry_attempts_max"] != spec.retry_attempts:
        raise EvaluationPlanError(
            "evaluation plan runtime retry maximum conflicts with factory"
        )
    effective_retry = plan["effective_retry_attempts"]
    if effective_retry > spec.retry_attempts:
        raise EvaluationPlanError(
            "effective retry attempts exceed the runtime maximum"
        )
    transport = create_real_http_transport(spec)
    adapter = build_provider_adapter(
        spec,
        transport=transport,
        effective_retry_attempts=effective_retry,
    )
    provider_prompt_identity = getattr(adapter, "prompt_sha256_by_stage", None)
    prompt_hashes = (
        provider_prompt_identity()
        if callable(provider_prompt_identity)
        else prompt_sha256_by_stage()
    )
    expected_prompt_hashes = {stage: prompt_hashes[stage] for stage in stages}
    if plan["prompt_sha256_by_stage"] != expected_prompt_hashes:
        raise EvaluationPlanError("prompt content SHA-256 mismatch")
    identity = adapter.adapter_identity
    identity_checks = {
        "protocol": identity.protocol,
        "base_url": identity.base_url,
        "resolved_endpoint": identity.resolved_endpoint,
        "non_secret_header_identity": dict(identity.non_secret_header_identity),
        "request_schema_sha256": identity.request_schema_sha256,
        "provider_factory_config_sha256": identity.provider_factory_config_sha256,
        "transport_identity": dict(identity.transport_identity),
        "key_env_name": spec.key_env_name,
        "runtime_retry_attempts_max": identity.runtime_retry_attempts_max,
        "effective_retry_attempts": identity.retry_attempts,
    }
    for field, expected in identity_checks.items():
        if plan[field] != expected:
            raise EvaluationPlanError(f"evaluation plan {field} conflicts with factory")

    concurrency = plan["concurrency_profile"]
    if concurrency["probe"] > concurrency["global"] or concurrency["gen"] > concurrency["global"]:
        raise EvaluationPlanError("stage concurrency exceeds global concurrency")
    worst_case = worst_case_calls_per_asset(plan["mode"], effective_retry)
    network_authorized = plan["network_authorized"]
    if 0 < plan["call_budget"] < worst_case:
        raise EvaluationPlanError(
            "call budget cannot complete one worst-case asset"
        )
    if network_authorized:
        if plan["call_budget"] < worst_case:
            raise EvaluationPlanError("authorized plan cannot complete one worst-case asset")
        if not plan["human_authorization_reference"].strip():
            raise EvaluationPlanError("authorized plan requires a human authorization reference")

    if not _REQUIRED_STOP_CONDITIONS.issubset(set(plan["stop_conditions"])):
        raise EvaluationPlanError("evaluation plan stop conditions are incomplete")

    return EvaluationPreflight(
        plan=plan,
        plan_path=source,
        plan_sha256=plan_sha256,
        repository_root=root,
        manifest_path=manifest_path,
        manifest=manifest,
        raw_evidence_dir=raw_evidence_dir,
        state_db_path=state_db_path,
        provider_spec=spec,
        upload_derivative_identity_by_asset=planned_identity_by_asset,
        upload_derivative_identity_sha256=upload_identity_sha256,
        runnable=bool(network_authorized and plan["call_budget"] > 0),
        worst_case_calls=worst_case,
    )


async def run_evaluation_plan(
    plan_path: str | Path,
    *,
    models_path: str | Path = "models.yaml",
    repository_root: str | Path = ".",
    expected_source_commit: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    preflight = preflight_evaluation_plan(
        plan_path,
        models_path=models_path,
        repository_root=repository_root,
        expected_source_commit=expected_source_commit,
        now=now,
    )
    if not preflight.runnable:
        raise EvaluationAuthorizationError(
            "evaluation run is disabled by network_authorized=false or call_budget=0"
        )

    plan = preflight.plan
    allowed = set(plan["asset_id_allowlist"])
    manifest = Manifest(
        root=preflight.manifest.root,
        assets=[asset for asset in preflight.manifest.assets if asset.asset_id in allowed],
        created_at=preflight.manifest.created_at,
        version=preflight.manifest.version,
    )
    real_transport = create_real_http_transport(preflight.provider_spec)
    with StateStore(preflight.state_db_path) as state:
        budget = PersistentCallBudget(state)
        provider = build_provider_adapter(
            preflight.provider_spec,
            transport=BudgetedHTTPTransport(real_transport, budget),
            effective_retry_attempts=plan["effective_retry_attempts"],
        )
        concurrency = plan["concurrency_profile"]
        options = RunOptions(
            mode=plan["mode"],
            concurrency=concurrency["global"],
            probe_concurrency=concurrency["probe"],
            gen_concurrency=concurrency["gen"],
            batch_size=concurrency["batch_size"],
            retry_attempts=plan["effective_retry_attempts"],
            runtime_retry_attempts_max=plan["runtime_retry_attempts_max"],
            call_budget=plan["call_budget"],
            temp_root=preflight.raw_evidence_dir.parent / "prepared-images",
            processed_dir=None,
            prompt_version=plan["prompt_version"],
            sample_manifest_sha256=plan["sample_manifest_sha256"],
            evaluation_plan_sha256=preflight.plan_sha256,
            image_preparation_profile=plan["image_preparation_profile"],
            upload_derivative_identity_by_asset=(
                preflight.upload_derivative_identity_by_asset
            ),
        )
        gate = EvaluationGate(
            evaluation_plan_sha256=preflight.plan_sha256,
            network_authorized=True,
            provider=plan["provider"],
            protocol=plan["protocol"],
            model_id=plan["model_id"],
            resolved_endpoint=plan["resolved_endpoint"],
            provider_factory_config_sha256=plan["provider_factory_config_sha256"],
            call_budget=plan["call_budget"],
            runtime_retry_attempts_max=plan["runtime_retry_attempts_max"],
            effective_retry_attempts=plan["effective_retry_attempts"],
            upload_derivative_identity_sha256=(
                preflight.upload_derivative_identity_sha256
            ),
        )
        runner = PipelineRunner(
            provider,
            options,
            evaluation_gate=gate,
            call_budget=budget,
            raw_evidence_writer=RawResponseEvidenceWriter(preflight.raw_evidence_dir),
        )
        run_id = make_run_id(manifest, provider, options)
        resume_run_id = run_id if state.get_run(run_id) is not None else None
        result = await runner.run(manifest, state, resume_run_id=resume_run_id)
    result.update(
        {
            "evaluation_plan_sha256": preflight.plan_sha256,
            "state_db": preflight.state_db_path.relative_to(
                preflight.repository_root
            ).as_posix(),
            "raw_evidence_dir": preflight.raw_evidence_dir.relative_to(
                preflight.repository_root
            ).as_posix(),
            "gcv_calls_used": 0,
        }
    )
    return result
