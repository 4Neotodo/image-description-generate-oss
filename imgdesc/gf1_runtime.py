"""Explicit, persistent Provider-call gate for GF1 command entry points."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .call_budget import PersistentCallBudget
from .codex_cli_adapter import CodexCLIAdapter
from .gf1_provider_compat import AdapterGF1Client, build_adapter_client
from .provider_factory import (
    ProviderFactoryError,
    ProviderFactorySpec,
    load_provider_factory_spec,
    load_workflow_concurrency,
    load_workflow_stage_model_selection,
)
from .provider_identity import sha256_canonical
from .state import StateError, StateStore


@dataclass(frozen=True)
class GF1ModelSelection:
    workflow_stage: str
    selection_source: str
    factory_spec: ProviderFactorySpec
    selection_config_identity_sha256: str = ""

    @property
    def model_key(self) -> str:
        return self.factory_spec.model_key

    @property
    def provider(self) -> str:
        return self.factory_spec.provider

    @property
    def model_id(self) -> str:
        return self.factory_spec.model_id

    def identity_payload(self) -> dict[str, Any]:
        return {
            "stage": self.workflow_stage,
            "selection_source": self.selection_source,
            "model_key": self.model_key,
            "provider": self.provider,
            "model_id": self.model_id,
            "lifecycle_status": self.factory_spec.lifecycle_status,
            "selection_role": list(self.factory_spec.selection_role),
            "provider_factory_config_sha256": (
                self.factory_spec.config_identity_sha256
            ),
            "selection_config_identity_sha256": (
                self.selection_config_identity_sha256
            ),
        }


def resolve_gf1_model_selection(
    *,
    models_path: str | Path,
    stage: str,
    model_key: str | None,
    provider: str | None,
    model_id: str | None,
) -> GF1ModelSelection:
    """Resolve one stage default or explicit override without reading secrets."""

    normalized_stage = str(stage or "").strip().casefold()
    normalized_model_key = str(model_key or "").strip()
    normalized_provider = str(provider or "").strip()
    normalized_model_id = str(model_id or "").strip()
    if normalized_model_key and (normalized_provider or normalized_model_id):
        raise ProviderFactoryError(
            "--model-key cannot be combined with --provider/--model-id"
        )
    if bool(normalized_provider) != bool(normalized_model_id):
        raise ProviderFactoryError(
            "--provider and --model-id must be provided together or both omitted"
        )
    if normalized_provider:
        spec = load_provider_factory_spec(
            models_path,
            provider=normalized_provider,
            model_id=normalized_model_id,
        )
        configured = load_workflow_stage_model_selection(
            models_path,
            stage=normalized_stage,
            model_key=spec.model_key,
        )
        return GF1ModelSelection(
            workflow_stage=normalized_stage,
            selection_source="explicit_provider_model",
            factory_spec=spec,
            selection_config_identity_sha256=configured.config_identity_sha256,
        )
    configured = load_workflow_stage_model_selection(
        models_path,
        stage=normalized_stage,
        model_key=normalized_model_key or None,
    )
    return GF1ModelSelection(
        workflow_stage=normalized_stage,
        selection_source=(
            "explicit_model_key" if normalized_model_key else "configured_stage_default"
        ),
        factory_spec=configured.factory_spec,
        selection_config_identity_sha256=configured.config_identity_sha256,
    )


def resolve_gf1_concurrency(
    *,
    models_path: str | Path,
    model_selection: GF1ModelSelection,
    probe_concurrency: int | None = None,
    gen_concurrency: int | None = None,
    concurrency: int | None = None,
    batch_size: int = 1,
) -> dict[str, int]:
    """Resolve CLI-over-config concurrency and record the actual request profile."""

    configured = load_workflow_concurrency(
        models_path,
        stage=model_selection.workflow_stage,
        model_key=model_selection.model_key,
    )
    if batch_size < 1:
        raise ProviderFactoryError("batch_size must be positive")
    if model_selection.workflow_stage == "polish":
        value = configured["concurrency"] if concurrency is None else concurrency
        if value < 1:
            raise ProviderFactoryError("--concurrency must be positive")
        return {
            "global": value,
            "probe": 0,
            "gen": value,
            "batch_size": batch_size,
        }
    if concurrency is not None:
        raise ProviderFactoryError("--concurrency is only valid for polish")
    probe = configured["probe"] if probe_concurrency is None else probe_concurrency
    gen = configured["gen"] if gen_concurrency is None else gen_concurrency
    if probe < 1 or gen < 1:
        raise ProviderFactoryError("Probe and Gen concurrency must be positive")
    return {
        "global": probe + gen,
        "probe": probe,
        "gen": gen,
        "batch_size": batch_size,
    }


class GF1Runtime:
    def __init__(
        self,
        *,
        state: StateStore,
        client: AdapterGF1Client,
        run_id: str,
    ) -> None:
        self.state = state
        self.client = client
        self.run_id = run_id

    def close(self) -> None:
        self.state.close()

    def __enter__(self) -> "GF1Runtime":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def build_persistent_runtime(
    *,
    models_path: str | Path,
    model_selection: GF1ModelSelection,
    run_id: str,
    state_db: str | Path,
    call_budget: int,
    input_identity: Mapping[str, Any],
    mode: str,
    prompt_version: str,
    concurrency_profile: Mapping[str, int] | None = None,
    temp_root: str | Path | None = None,
) -> GF1Runtime:
    if not run_id.strip():
        raise ValueError("an explicit non-empty run_id is required")
    if call_budget < 1:
        raise ValueError("authorized Provider execution requires a positive call budget")
    resolved_concurrency_profile = dict(
        concurrency_profile
        or {"global": 1, "probe": 1, "gen": 1, "batch_size": 1}
    )
    manifest_id = sha256_canonical(dict(input_identity))
    selection_identity = model_selection.identity_payload()
    provider = model_selection.provider
    model_id = model_selection.model_id
    run_identity = {
        "input_identity": dict(input_identity),
        **selection_identity,
        "mode": mode,
        "prompt_version": prompt_version,
        "concurrency_profile": resolved_concurrency_profile,
    }
    state = StateStore(state_db)
    existing = state.get_run(run_id)
    if existing is None:
        state.create_run(
            run_id=run_id,
            manifest_id=manifest_id,
            manifest_root=str(input_identity.get("root", "gf1")),
            mode=mode,
            provider=provider,
            model=model_id,
            prompt_version=prompt_version,
            run_identity=run_identity,
            forced=False,
        )
    else:
        try:
            existing_identity = json.loads(existing["run_identity_json"])
        except (TypeError, json.JSONDecodeError) as exc:
            state.close()
            raise StateError("existing GF1 run identity is not valid JSON") from exc
        if not isinstance(existing_identity, Mapping):
            state.close()
            raise StateError("existing GF1 run identity is not a mapping")
        if (
            existing["manifest_id"] != manifest_id
            or existing["provider"] != provider
            or existing["model"] != model_id
            or existing["mode"] != mode
            or existing["prompt_version"] != prompt_version
            or dict(existing_identity) != run_identity
        ):
            state.close()
            raise StateError("existing GF1 run identity does not match this command")
    plan_identity = sha256_canonical(
        {
            "run_id": run_id,
            "manifest_id": manifest_id,
            "provider": provider,
            "model_id": model_id,
            "selection": selection_identity,
            "mode": mode,
            "prompt_version": prompt_version,
            "concurrency_profile": resolved_concurrency_profile,
            "call_budget": call_budget,
        }
    )
    state.configure_call_budget(
        run_id,
        budget_total=call_budget,
        evaluation_plan_sha256=plan_identity,
    )
    budget = PersistentCallBudget(state)
    if provider == "codex_cli":
        adapter = CodexCLIAdapter(
            model_selection.factory_spec,
            budget=budget,
            temp_root=temp_root,
            run_id=run_id,
        )
        client = AdapterGF1Client(
            adapter,
            send_authorized=True,
            temp_root=temp_root,
            run_id=run_id,
            concurrency_profile=resolved_concurrency_profile,
        )
    else:
        client = build_adapter_client(
            models_path=models_path,
            provider=provider,
            model_id=model_id,
            send_authorized=True,
            budget=budget,
            temp_root=temp_root,
            run_id=run_id,
            concurrency_profile=resolved_concurrency_profile,
        )
    return GF1Runtime(state=state, client=client, run_id=run_id)
