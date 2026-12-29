"""按 asset_id 归位的并发、错误隔离与恢复执行器。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from .call_budget import CallBudgetError, PersistentCallBudget, worst_case_calls_per_asset
from .contracts import (
    ContractError,
    stage_schema_identity,
    validate_final_output,
    validate_probe_output,
)
from .imaging import (
    ImagePreparationError,
    atomic_copy_source,
    image_encoder_identity,
    image_preparation_policy_identity,
    prepared_image,
    safe_output_name,
)
from .manifest import AssetEntry, Manifest, ManifestError, resolve_asset_path, sha256_file
from .providers import (
    CapabilityError,
    ProviderError,
    ProviderHTTPError,
    ProviderTimeoutError,
    ProviderResponse,
    TransientProviderError,
    VisionProvider,
    VisionRequest,
)
from .provider_identity import (
    RESPONSE_EVIDENCE_VERSION,
    error_signature,
    sha256_canonical,
)
from .provider_http import BudgetedHTTPTransport
from .prompts import PROMPT_VERSION, build_prompt, prompt_sha256_by_stage
from .response_evidence import RawResponseEvidenceError, RawResponseEvidenceWriter
from .state import CALL_BUDGET_VERSION, StateError, StateStore

MODES = frozenset({"single_call", "two_stage"})
RUN_IDENTITY_VERSION = "imgdesc-run-identity-v0.3"


class PipelineError(RuntimeError):
    pass


class ProviderBudgetError(PipelineError):
    pass


@dataclass(frozen=True)
class RunOptions:
    mode: str = "single_call"
    concurrency: int = 4
    probe_concurrency: int = 2
    gen_concurrency: int = 2
    batch_size: int = 25
    retry_attempts: int = 2
    runtime_retry_attempts_max: int | None = None
    call_budget: int = 0
    force: bool = False
    temp_root: Path | None = None
    processed_dir: Path | None = Path("processed")
    prompt_version: str = PROMPT_VERSION
    sample_manifest_sha256: str = ""
    evaluation_plan_sha256: str = ""
    image_preparation_profile: str = image_preparation_policy_identity()
    upload_derivative_identity_by_asset: Mapping[
        str, Mapping[str, Any]
    ] = field(default_factory=dict)

    def validate(self) -> None:
        if self.mode not in MODES:
            raise PipelineError(f"unsupported mode: {self.mode}")
        for name in (
            "concurrency",
            "probe_concurrency",
            "gen_concurrency",
            "batch_size",
            "retry_attempts",
        ):
            if getattr(self, name) < 1:
                raise PipelineError(f"{name} must be positive")
        if self.call_budget < 0:
            raise ProviderBudgetError("call budget must not be negative")
        runtime_retry_max = (
            self.retry_attempts
            if self.runtime_retry_attempts_max is None
            else self.runtime_retry_attempts_max
        )
        if runtime_retry_max < 1 or self.retry_attempts > runtime_retry_max:
            raise PipelineError(
                "effective retry attempts must be within the runtime maximum"
            )
        if self.call_budget != 0 and not self.evaluation_plan_sha256:
            raise ProviderBudgetError(
                "ordinary IMG1 task mode requires --call-budget 0"
            )
        if self.prompt_version != PROMPT_VERSION:
            raise PipelineError(f"unsupported prompt version: {self.prompt_version}")
        if not self.image_preparation_profile:
            raise PipelineError("image preparation profile must not be empty")


@dataclass(frozen=True)
class EvaluationGate:
    evaluation_plan_sha256: str
    network_authorized: bool
    provider: str
    protocol: str
    model_id: str
    resolved_endpoint: str
    provider_factory_config_sha256: str
    call_budget: int
    runtime_retry_attempts_max: int
    effective_retry_attempts: int
    upload_derivative_identity_sha256: str


def make_run_identity_payload(
    manifest: Manifest, provider: VisionProvider, options: RunOptions
) -> dict[str, Any]:
    adapter_identity = getattr(provider, "adapter_identity", None)
    stages = ("single",) if options.mode == "single_call" else ("probe", "gen")
    provider_prompt_identity = getattr(provider, "prompt_sha256_by_stage", None)
    prompt_hashes = (
        provider_prompt_identity()
        if callable(provider_prompt_identity)
        else prompt_sha256_by_stage()
    )
    response_schema_hashes = {
        stage: stage_schema_identity(stage)[1] for stage in stages
    }
    adapter_payload = (
        adapter_identity.run_identity_payload() if adapter_identity is not None else {}
    )
    return {
        "run_identity_version": RUN_IDENTITY_VERSION,
        "manifest_id": manifest.manifest_id,
        "sample_manifest_sha256": options.sample_manifest_sha256 or manifest.manifest_id,
        "mode": options.mode,
        "provider": provider.name,
        "model": provider.model,
        "prompt_version": options.prompt_version,
        "prompt_sha256_by_stage": {stage: prompt_hashes[stage] for stage in stages},
        "response_schema_sha256_by_stage": response_schema_hashes,
        "request_schema_sha256": adapter_payload.get("request_schema_sha256", ""),
        "image_preparation_profile": options.image_preparation_profile,
        "image_encoder_identity": image_encoder_identity(),
        "retry_attempts": options.retry_attempts,
        "runtime_retry_attempts_max": (
            options.retry_attempts
            if options.runtime_retry_attempts_max is None
            else options.runtime_retry_attempts_max
        ),
        "effective_retry_attempts": options.retry_attempts,
        "upload_derivative_identity_sha256": sha256_canonical(
            {
                asset_id: dict(identity)
                for asset_id, identity in sorted(
                    options.upload_derivative_identity_by_asset.items()
                )
            }
        ),
        "concurrency_profile": {
            "global": options.concurrency,
            "probe": options.probe_concurrency,
            "gen": options.gen_concurrency,
            "batch_size": options.batch_size,
        },
        "adapter_identity": adapter_payload,
        "transport_identity": adapter_payload.get("transport_identity", {}),
        "provider_factory_config_sha256": adapter_payload.get(
            "provider_factory_config_sha256", ""
        ),
        "evaluation_plan_sha256": options.evaluation_plan_sha256,
        "call_budget_version": CALL_BUDGET_VERSION if options.call_budget else "",
        "call_budget_total": options.call_budget,
    }


def make_run_id(manifest: Manifest, provider: VisionProvider, options: RunOptions) -> str:
    payload = make_run_identity_payload(manifest, provider, options)
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    if options.force:
        return f"run-{digest}-{uuid.uuid4().hex[:8]}"
    return f"run-{digest}"


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


class PipelineRunner:
    def __init__(
        self,
        provider: VisionProvider,
        options: RunOptions,
        *,
        evaluation_gate: EvaluationGate | None = None,
        call_budget: PersistentCallBudget | None = None,
        raw_evidence_writer: RawResponseEvidenceWriter | None = None,
    ) -> None:
        options.validate()
        if provider.is_mock:
            if options.call_budget != 0 or evaluation_gate is not None:
                raise ProviderBudgetError("mock execution requires zero call budget")
            if call_budget is not None or raw_evidence_writer is not None:
                raise ProviderBudgetError("mock execution must not use evaluation resources")
        else:
            identity = provider.adapter_identity
            transport = getattr(provider, "transport", None)
            if evaluation_gate is None or not evaluation_gate.network_authorized:
                raise ProviderBudgetError(
                    "real Provider adapters are disabled without an authorized evaluation plan"
                )
            if options.call_budget < 1 or options.call_budget != evaluation_gate.call_budget:
                raise ProviderBudgetError("evaluation call budget identity mismatch")
            if options.evaluation_plan_sha256 != evaluation_gate.evaluation_plan_sha256:
                raise ProviderBudgetError("evaluation plan SHA-256 mismatch")
            runtime_retry_max = (
                options.retry_attempts
                if options.runtime_retry_attempts_max is None
                else options.runtime_retry_attempts_max
            )
            upload_identity_sha256 = sha256_canonical(
                {
                    asset_id: dict(upload_identity)
                    for asset_id, upload_identity in sorted(
                        options.upload_derivative_identity_by_asset.items()
                    )
                }
            )
            if (
                runtime_retry_max != evaluation_gate.runtime_retry_attempts_max
                or options.retry_attempts != evaluation_gate.effective_retry_attempts
                or identity.runtime_retry_attempts_max != runtime_retry_max
                or identity.retry_attempts != options.retry_attempts
            ):
                raise ProviderBudgetError("evaluation retry identity mismatch")
            if (
                not options.upload_derivative_identity_by_asset
                or upload_identity_sha256
                != evaluation_gate.upload_derivative_identity_sha256
            ):
                raise ProviderBudgetError("evaluation upload derivative identity mismatch")
            if options.image_preparation_profile != image_preparation_policy_identity():
                raise ProviderBudgetError("real Provider requires the upload-safe profile")
            if (
                provider.name != evaluation_gate.provider
                or provider.protocol != evaluation_gate.protocol
                or provider.model != evaluation_gate.model_id
                or identity.resolved_endpoint != evaluation_gate.resolved_endpoint
                or identity.provider_factory_config_sha256
                != evaluation_gate.provider_factory_config_sha256
            ):
                raise ProviderBudgetError("evaluation Provider identity mismatch")
            if not isinstance(transport, BudgetedHTTPTransport):
                raise ProviderBudgetError("real Provider transport must be budget wrapped")
            if call_budget is None or raw_evidence_writer is None:
                raise ProviderBudgetError(
                    "real Provider execution requires persistent budget and raw evidence"
                )
        if not provider.capabilities.supports_vision:
            raise CapabilityError("provider does not support vision")
        if not provider.capabilities.supports_structured_output:
            raise CapabilityError("provider does not support structured output")
        if provider.capabilities.structured_output_mode == "none":
            raise CapabilityError("provider does not declare a structured output mode")
        self.provider = provider
        self.options = options
        self.evaluation_gate = evaluation_gate
        self.call_budget = call_budget
        self.raw_evidence_writer = raw_evidence_writer
        self._global_sem = asyncio.Semaphore(options.concurrency)
        self._probe_sem = asyncio.Semaphore(options.probe_concurrency)
        self._gen_sem = asyncio.Semaphore(options.gen_concurrency)

    async def run(
        self,
        manifest: Manifest,
        state: StateStore,
        *,
        resume_run_id: str | None = None,
    ) -> dict[str, Any]:
        input_root = Path(manifest.root).resolve()
        for label, path in (
            ("processed_dir", self.options.processed_dir),
            ("temp_root", self.options.temp_root),
        ):
            if path is not None and _is_within(path, input_root):
                raise PipelineError(f"{label} must be outside the read-only input root")
        run_id = resume_run_id or make_run_id(manifest, self.provider, self.options)
        run_identity = make_run_identity_payload(manifest, self.provider, self.options)
        existing = state.get_run(run_id)

        if resume_run_id is not None:
            if existing is None:
                raise StateError(f"cannot resume unknown run: {run_id}")
            if existing["manifest_id"] != manifest.manifest_id:
                raise StateError("resume manifest identity mismatch")
            if existing["manifest_root"] and Path(existing["manifest_root"]).resolve() != input_root:
                raise StateError("resume manifest root mismatch")
            if existing["mode"] != self.options.mode:
                raise StateError("resume mode mismatch")
            if existing["provider"] != self.provider.name or existing["model"] != self.provider.model:
                raise StateError("resume provider/model mismatch")
            if existing["prompt_version"] != self.options.prompt_version:
                raise StateError("resume prompt version mismatch")
            if existing.get("run_identity_json"):
                try:
                    stored_identity = json.loads(existing["run_identity_json"])
                except json.JSONDecodeError as exc:
                    raise StateError("stored run identity is invalid") from exc
                if stored_identity != run_identity:
                    raise StateError("resume run identity mismatch")
            state.mark_run(run_id, "running")
        elif existing is not None:
            if self.call_budget is not None:
                state.configure_call_budget(
                    run_id,
                    budget_total=self.options.call_budget,
                    evaluation_plan_sha256=self.options.evaluation_plan_sha256,
                )
            summary = state.summary(run_id)
            summary["reused_run"] = True
            summary["mock_calls_this_execution"] = 0
            if self.call_budget is not None:
                summary["call_budget"] = self.call_budget.summary(run_id)
                summary["provider_calls_this_execution"] = 0
            return summary
        else:
            state.create_run(
                run_id=run_id,
                manifest_id=manifest.manifest_id,
                manifest_root=str(input_root),
                mode=self.options.mode,
                provider=self.provider.name,
                model=self.provider.model,
                prompt_version=self.options.prompt_version,
                run_identity=run_identity,
                forced=self.options.force,
            )
            state.seed_assets(run_id, manifest)

        if self.call_budget is not None:
            state.configure_call_budget(
                run_id,
                budget_total=self.options.call_budget,
                evaluation_plan_sha256=self.options.evaluation_plan_sha256,
            )

        completed = state.completed_asset_ids(run_id)
        candidates: list[AssetEntry] = []
        for asset in manifest.assets:
            if asset.asset_id in completed:
                continue
            if not asset.valid_image:
                state.record_failure(
                    run_id,
                    asset.asset_id,
                    code="INVALID_IMAGE",
                    message=asset.inventory_error or "Pillow validation failed",
                )
                continue
            candidates.append(asset)

        calls_before = len(getattr(self.provider, "calls", []))
        provider_calls_before = (
            self.call_budget.summary(run_id)["budget_used"]
            if self.call_budget is not None
            else 0
        )
        try:
            start = 0
            while start < len(candidates):
                batch_limit = self.options.batch_size
                if self.call_budget is not None:
                    budget_summary = self.call_budget.summary(run_id)
                    worst_case = worst_case_calls_per_asset(
                        self.options.mode, self.options.retry_attempts
                    )
                    capacity = budget_summary["budget_remaining"] // worst_case
                    if capacity < 1:
                        break
                    batch_limit = min(batch_limit, capacity)
                batch = candidates[start : start + batch_limit]
                await asyncio.gather(
                    *(self._process_asset(run_id, manifest, asset, state) for asset in batch)
                )
                start += len(batch)
        except asyncio.CancelledError:
            state.mark_run(run_id, "interrupted")
            raise

        counts = state.summary(run_id)["counts"]
        unfinished = sum(counts.get(key, 0) for key in ("pending", "running"))
        failed = counts.get("failed", 0)
        state.mark_run(run_id, "completed" if not unfinished and not failed else "partial")
        summary = state.summary(run_id)
        summary["reused_run"] = False
        summary["mock_calls_this_execution"] = len(getattr(self.provider, "calls", [])) - calls_before
        if self.call_budget is not None:
            budget_summary = self.call_budget.summary(run_id)
            summary["call_budget"] = budget_summary
            summary["provider_calls_this_execution"] = (
                budget_summary["budget_used"] - provider_calls_before
            )
        return summary

    async def _process_asset(
        self,
        run_id: str,
        manifest: Manifest,
        asset: AssetEntry,
        state: StateStore,
    ) -> None:
        state.mark_running(run_id, asset.asset_id)
        try:
            source = resolve_asset_path(manifest, asset)
            if not source.is_file():
                raise ManifestError(f"source file missing: {asset.primary_path}")
            expected_digest = asset.asset_id.removeprefix("sha256:")
            if sha256_file(source) != expected_digest:
                raise ManifestError("source content changed after inventory")

            async with self._global_sem:
                async with prepared_image(
                    source,
                    asset.asset_id,
                    temp_root=self.options.temp_root,
                ) as provider_image:
                    if provider_image.path.resolve() == source.resolve():
                        raise ImagePreparationError(
                            "Provider upload path must not be the source path"
                        )
                    if provider_image.profile != self.options.image_preparation_profile:
                        raise ImagePreparationError(
                            "prepared image profile conflicts with run identity"
                        )
                    upload_identity = provider_image.identity_record(
                        asset_id=asset.asset_id,
                        source_sha256=asset.asset_id,
                    )
                    if not self.provider.is_mock:
                        expected_upload_identity = (
                            self.options.upload_derivative_identity_by_asset.get(
                                asset.asset_id
                            )
                        )
                        if (
                            expected_upload_identity is None
                            or dict(expected_upload_identity) != upload_identity
                        ):
                            raise ImagePreparationError(
                                "upload derivative identity conflicts with evaluation plan"
                            )
                    request_metadata = {
                        "source_path": source,
                        "source_sha256": asset.asset_id,
                        "image_sha256": provider_image.sha256,
                        "media_mime": provider_image.media_mime,
                        "upload_byte_length": provider_image.byte_length,
                        "image_preparation_profile": provider_image.profile,
                        "image_encoder_identity": dict(
                            provider_image.encoder_identity
                        ),
                        "sample_manifest_sha256": (
                            self.options.sample_manifest_sha256 or manifest.manifest_id
                        ),
                        "concurrency_profile": {
                            "global": self.options.concurrency,
                            "probe": self.options.probe_concurrency,
                            "gen": self.options.gen_concurrency,
                            "batch_size": self.options.batch_size,
                        },
                        "retry_attempts": self.options.retry_attempts,
                        "runtime_retry_attempts_max": (
                            self.options.retry_attempts
                            if self.options.runtime_retry_attempts_max is None
                            else self.options.runtime_retry_attempts_max
                        ),
                    }
                    if self.options.mode == "single_call":
                        prompt = build_prompt(stage="single", asset_id=asset.asset_id)
                        final, final_response, final_attempt = await self._call_provider(
                            VisionRequest(
                                asset_id=asset.asset_id,
                                image_path=provider_image.path,
                                stage="single",
                                mode=self.options.mode,
                                prompt_version=prompt.version,
                                system_prompt=prompt.system,
                                user_prompt=prompt.user,
                                **request_metadata,
                            ),
                            self._gen_sem,
                            state,
                            run_id,
                            validate_final_output,
                        )
                    else:
                        probe_prompt = build_prompt(stage="probe", asset_id=asset.asset_id)
                        probe, _probe_response, _probe_attempt = await self._call_provider(
                            VisionRequest(
                                asset_id=asset.asset_id,
                                image_path=provider_image.path,
                                stage="probe",
                                mode=self.options.mode,
                                prompt_version=probe_prompt.version,
                                system_prompt=probe_prompt.system,
                                user_prompt=probe_prompt.user,
                                **request_metadata,
                            ),
                            self._probe_sem,
                            state,
                            run_id,
                            validate_probe_output,
                        )
                        gen_prompt = build_prompt(
                            stage="gen", asset_id=asset.asset_id, probe_context=probe
                        )
                        final, final_response, final_attempt = await self._call_provider(
                            VisionRequest(
                                asset_id=asset.asset_id,
                                image_path=provider_image.path,
                                stage="gen",
                                mode=self.options.mode,
                                prompt_version=gen_prompt.version,
                                system_prompt=gen_prompt.system,
                                user_prompt=gen_prompt.user,
                                probe_context=probe,
                                **request_metadata,
                            ),
                            self._gen_sem,
                            state,
                            run_id,
                            validate_final_output,
                        )

            if sha256_file(source) != expected_digest:
                raise ManifestError("source content changed during processing")

            new_filename = safe_output_name(
                final["title"], asset.asset_id, source.suffix
            )
            processed_path = ""
            if self.options.processed_dir is not None:
                destination = self.options.processed_dir / new_filename
                atomic_copy_source(source, destination)
                processed_path = str(destination)

            result = {
                "contract_version": final["schema_version"],
                "asset_id": asset.asset_id,
                "original_filename": Path(asset.primary_path).name,
                "aliases": asset.aliases,
                "new_filename": new_filename,
                "title": final["title"],
                "caption": final["caption"],
                "caption_en": final["caption_en"],
                "landmark": final["landmark"],
                "model_landmark_state": final["landmark_state"],
                "model_landmark": final["landmark"],
                "model_confidence": final["confidence"],
                "model_confidence_raw": final["confidence_raw"],
                "model_abstain": final["abstain"],
                "model_competing_candidates": final["competing_candidates"],
                "labels": "",
                "place_full": "",
                "ok?": "INCOMPLETE",
                "status": "REVIEW_REQUIRED",
                "error_msg": "",
                "route": final["landmark_state"],
                "confidence": final["confidence"],
                "confidence_raw": final["confidence_raw"],
                "visual_evidence": final["visual_evidence"],
                "competing_candidates": final["competing_candidates"],
                "abstain": final["abstain"],
                "run_id": run_id,
                "mode": self.options.mode,
                "prompt_version": self.options.prompt_version,
                "request_identity": final_response.request_identity.to_dict(),
                "response_evidence": final_response.evidence_record(
                    asset_id=asset.asset_id,
                    stage=final_response.request_identity.fields["stage"],
                    attempt=final_attempt,
                    schema_validation_status="passed",
                ),
            }
            state.record_result(
                run_id,
                asset.asset_id,
                result,
                status="review_required",
                processed_path=processed_path,
            )
        except ContractError as exc:
            state.record_failure(
                run_id, asset.asset_id, code="SCHEMA_ERROR", message=str(exc)
            )
        except ProviderBudgetError as exc:
            state.record_failure(
                run_id,
                asset.asset_id,
                code="BUDGET_EXHAUSTED",
                message=str(exc),
            )
        except (ManifestError, ImagePreparationError, OSError) as exc:
            state.record_failure(
                run_id,
                asset.asset_id,
                code="SOURCE_OR_IMAGE_ERROR",
                message=f"{type(exc).__name__}: {exc}",
            )
        except ProviderError as exc:
            state.record_failure(
                run_id,
                asset.asset_id,
                code="PROVIDER_ERROR",
                message=f"{type(exc).__name__}: {exc}",
            )
        except Exception as exc:  # 单图未知异常仍需隔离并显式落盘
            state.record_failure(
                run_id,
                asset.asset_id,
                code="UNEXPECTED_ERROR",
                message=f"{type(exc).__name__}: {exc}",
            )

    async def _call_provider(
        self,
        request: VisionRequest,
        semaphore: asyncio.Semaphore,
        state: StateStore,
        run_id: str,
        validator: Callable[[Any], dict[str, Any]],
    ) -> tuple[dict[str, Any], ProviderResponse, int]:
        last_error: ProviderError | None = None
        for logical_attempt in range(1, self.options.retry_attempts + 1):
            attempt = state.next_provider_attempt(run_id, request.asset_id, request.stage)
            attempt_request = replace(
                request,
                run_id=run_id,
                call_attempt=attempt,
            )
            try:
                async with semaphore:
                    response = await self.provider.request(attempt_request)
                if not isinstance(response, ProviderResponse):
                    raise ProviderError("provider did not return the response evidence envelope")
                raw_fields: dict[str, Any] = {}
                if self.raw_evidence_writer is not None:
                    try:
                        raw_fields = self.raw_evidence_writer.write(
                            run_id=run_id,
                            asset_id=request.asset_id,
                            stage=request.stage,
                            attempt=attempt,
                            body=response.raw_response_bytes,
                        )
                    except RawResponseEvidenceError as exc:
                        evidence = response.evidence_record(
                            asset_id=request.asset_id,
                            stage=request.stage,
                            attempt=attempt,
                            schema_validation_status="failed",
                            validation_error="raw response evidence write failed",
                        )
                        evidence.update(
                            {
                                "error_class": type(exc).__name__,
                                "error_signature": error_signature(
                                    type(exc).__name__, {"write_status": "failed"}
                                ),
                                "raw_response_relative_path": "",
                                "raw_response_byte_length": 0,
                                "raw_response_sha256": "",
                                "raw_response_write_status": "write_failed",
                            }
                        )
                        state.record_provider_evidence(run_id, evidence)
                        raise
                try:
                    validated = validator(response.parsed_payload)
                except ContractError as exc:
                    evidence = response.evidence_record(
                        asset_id=request.asset_id,
                        stage=request.stage,
                        attempt=attempt,
                        schema_validation_status="failed",
                        validation_error=str(exc),
                    )
                    evidence.update(raw_fields)
                    state.record_provider_evidence(
                        run_id,
                        evidence,
                    )
                    raise
                evidence = response.evidence_record(
                    asset_id=request.asset_id,
                    stage=request.stage,
                    attempt=attempt,
                    schema_validation_status="passed",
                )
                evidence.update(raw_fields)
                state.record_provider_evidence(
                    run_id,
                    evidence,
                )
                return validated, response, attempt
            except CallBudgetError as exc:
                raise ProviderBudgetError("provider call budget stopped before send") from exc
            except ProviderHTTPError as exc:
                self._record_provider_failure(state, run_id, attempt_request, attempt, exc)
                if not exc.retryable:
                    raise
                last_error = exc
            except (TransientProviderError, ProviderTimeoutError) as exc:
                self._record_provider_failure(state, run_id, attempt_request, attempt, exc)
                last_error = exc
            except ProviderError as exc:
                self._record_provider_failure(state, run_id, attempt_request, attempt, exc)
                raise
            except (ContractError, RawResponseEvidenceError):
                raise
            except Exception as exc:
                if self.call_budget is not None:
                    state.record_failed_before_send(
                        run_id=run_id,
                        asset_id=request.asset_id,
                        stage=request.stage,
                        attempt=attempt,
                        error_class=type(exc).__name__,
                        error_identity={"transport_attempted": False},
                    )
                raise
            if logical_attempt < self.options.retry_attempts:
                await asyncio.sleep(0)
        assert last_error is not None
        raise last_error

    def _record_provider_failure(
        self,
        state: StateStore,
        run_id: str,
        request: VisionRequest,
        attempt: int,
        error: ProviderError,
    ) -> None:
        evidence = error.evidence_record(
            asset_id=request.asset_id,
            stage=request.stage,
            attempt=attempt,
        )
        if self.call_budget is not None and not error.transport_attempted:
            state.record_failed_before_send(
                run_id=run_id,
                asset_id=request.asset_id,
                stage=request.stage,
                attempt=attempt,
                error_class=type(error).__name__,
                error_identity=dict(error.provider_error_identity),
            )
        if evidence is None:
            now = datetime.now(timezone.utc).isoformat()
            provider_error_identity = {
                "error_type": type(error).__name__,
                "http_status": getattr(error, "status_code", None),
            }
            identity = self.provider.build_request_identity(request)
            evidence = {
                "evidence_version": RESPONSE_EVIDENCE_VERSION,
                "request_identity": identity.to_dict(),
                "provider": self.provider.name,
                "protocol": self.provider.protocol,
                "asset_id": request.asset_id,
                "stage": request.stage,
                "attempt": attempt,
                "started_at": now,
                "finished_at": now,
                "latency_ms": 0,
                "http_status": getattr(error, "status_code", None),
                "finish_reason": "",
                "usage_metadata": {},
                "model_version": self.provider.model,
                "response_id": "",
                "schema_validation_status": "not_run",
                "error_class": type(error).__name__,
                "error_signature": error_signature(
                    type(error).__name__, provider_error_identity
                ),
                "provider_error_identity": provider_error_identity,
                "transport_attempted": False,
                "raw_response_relative_path": "",
                "raw_response_byte_length": 0,
                "raw_response_sha256": "",
                "raw_response_write_status": "not_available",
            }
        if (
            self.raw_evidence_writer is not None
            and error.transport_attempted
            and error.http_status is not None
        ):
            try:
                evidence.update(
                    self.raw_evidence_writer.write(
                        run_id=run_id,
                        asset_id=request.asset_id,
                        stage=request.stage,
                        attempt=attempt,
                        body=error.raw_response_bytes,
                    )
                )
            except RawResponseEvidenceError:
                evidence.update(
                    {
                        "raw_response_relative_path": "",
                        "raw_response_byte_length": 0,
                        "raw_response_sha256": "",
                        "raw_response_write_status": "write_failed",
                    }
                )
        state.record_provider_evidence(run_id, evidence)
