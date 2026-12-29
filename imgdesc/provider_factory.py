"""models.yaml 到 adapter/transport/lazy-secret 的唯一确定性 factory。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
import yaml

from .gemini_adapter import GeminiAdapterConfig, GeminiGenerateContentAdapter
from .kimi_coding_plan_adapter import KimiCodingPlanAdapter, KimiCodingPlanConfig
from .provider_adapter_common import SecretResolver, lazy_environment_secret
from .provider_http import HTTPTransport, RealHTTPTransport, RealHTTPTransportConfig
from .provider_identity import sha256_canonical

PROVIDER_FACTORY_VERSION = "imgdesc-provider-factory-v0.2"
_HTTP_PROVIDERS = frozenset({"gemini", "kimi_coding_plan"})
_SUPPORTED_PROVIDERS = frozenset({*_HTTP_PROVIDERS, "codex_cli"})


class ProviderFactoryError(ValueError):
    pass


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ProviderFactoryError(f"{label} must be a mapping")
    return dict(value)


@dataclass(frozen=True)
class ProviderFactorySpec:
    model_key: str
    provider: str
    protocol: str
    api_primitive: str
    model_id: str
    base_url: str
    resolved_endpoint: str
    structured_output_mode: str
    lifecycle_status: str
    selection_role: tuple[str, ...]
    key_env_name: str
    max_output_tokens: int
    timeout_seconds: float
    retry_attempts: int
    user_agent: str
    thinking_config: Mapping[str, Any] | None
    messages_path: str
    anthropic_version: str
    transport_config: RealHTTPTransportConfig | None
    config_identity_sha256: str
    auth_display: str = ""
    reasoning_effort: str = ""

    def identity_payload(self) -> dict[str, Any]:
        payload = {
            "factory_version": PROVIDER_FACTORY_VERSION,
            "model_key": self.model_key,
            "provider": self.provider,
            "protocol": self.protocol,
            "api_primitive": self.api_primitive,
            "model_id": self.model_id,
            "base_url": self.base_url,
            "resolved_endpoint": self.resolved_endpoint,
            "structured_output_mode": self.structured_output_mode,
            "lifecycle_status": self.lifecycle_status,
            "selection_role": list(self.selection_role),
            "key_env_name": self.key_env_name,
            "max_output_tokens": self.max_output_tokens,
            "timeout_seconds": self.timeout_seconds,
            "retry_attempts": self.retry_attempts,
            "runtime_retry_attempts_max": self.retry_attempts,
            "user_agent": self.user_agent,
            "thinking_config": dict(self.thinking_config or {}),
            "messages_path": self.messages_path,
            "anthropic_version": self.anthropic_version,
            "transport_identity": (
                self.transport_config.identity_payload()
                if self.transport_config is not None
                else {}
            ),
        }
        if self.auth_display:
            payload["auth_display"] = self.auth_display
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        return payload


@dataclass(frozen=True)
class ConfiguredModelSelection:
    """One model selected by the product-role contract in models.yaml."""

    role: str
    model_key: str
    provider: str
    model_id: str
    lifecycle_status: str
    selection_role: tuple[str, ...]
    config_identity_sha256: str
    factory_spec: ProviderFactorySpec

    def identity_payload(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "model_key": self.model_key,
            "provider": self.provider,
            "model_id": self.model_id,
            "lifecycle_status": self.lifecycle_status,
            "selection_role": list(self.selection_role),
            "config_identity_sha256": self.config_identity_sha256,
        }


def _load_models_root(models_path: str | Path) -> dict[str, Any]:
    try:
        return _mapping(
            yaml.safe_load(Path(models_path).read_text(encoding="utf-8")),
            "models.yaml root",
        )
    except (OSError, yaml.YAMLError) as exc:
        raise ProviderFactoryError(f"cannot load model config: {exc}") from exc


def _validated_provider_selection(root: Mapping[str, Any]) -> dict[str, Any]:
    selection = _mapping(root.get("provider_selection"), "provider_selection")
    required_selection = {
        "explicit_only": True,
        "automatic_fallback": False,
        "parallel_dual_provider_calls": False,
        "response_merging": False,
    }
    if any(selection.get(key) is not value for key, value in required_selection.items()):
        raise ProviderFactoryError("provider selection safety gates are not frozen")
    return selection


_WORKFLOW_STAGES = ("main", "retry", "polish")
_WORKFLOW_SELECTION_ROLES = frozenset(
    {
        "main_default",
        "retry_default",
        "polish_default",
        "explicit_main_alternative",
        "auxiliary_comparison",
    }
)


def _selection_roles(model: Mapping[str, Any]) -> tuple[str, ...]:
    raw = model.get("selection_role", [])
    if raw is None or raw == "" or raw == []:
        return ()
    values = [raw] if isinstance(raw, str) else raw
    if not isinstance(values, list) or not values:
        raise ProviderFactoryError("model selection_role must be a non-empty list")
    roles: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ProviderFactoryError("model selection roles must be non-empty strings")
        role = value.strip()
        if role not in _WORKFLOW_SELECTION_ROLES:
            raise ProviderFactoryError(f"model selection role is not recognized: {role}")
        roles.append(role)
    if len(set(roles)) != len(roles):
        raise ProviderFactoryError("model selection roles must not contain duplicates")
    return tuple(roles)


def _configured_model_keys(root: Mapping[str, Any]) -> tuple[str, ...]:
    selection = _validated_provider_selection(root)
    default_key = selection.get("default_model_key")
    comparisons = selection.get("comparison_model_keys")
    if not isinstance(default_key, str) or not default_key.strip():
        raise ProviderFactoryError("default_model_key must be one non-empty model key")
    if not isinstance(comparisons, list) or not comparisons:
        raise ProviderFactoryError("comparison_model_keys must be a non-empty list")
    keys = [default_key.strip()]
    for value in comparisons:
        if not isinstance(value, str) or not value.strip():
            raise ProviderFactoryError("comparison model keys must be non-empty strings")
        keys.append(value.strip())
    if len(set(keys)) != len(keys):
        raise ProviderFactoryError("configured model keys must not contain duplicates")
    return tuple(keys)


def _transport_config(data: Mapping[str, Any]) -> RealHTTPTransportConfig:
    expected_version = data.get("transport_version")
    if expected_version != "imgdesc-real-http-transport-v0.1":
        raise ProviderFactoryError("real HTTP transport version mismatch")
    if data.get("client") != "httpx":
        raise ProviderFactoryError("real HTTP transport client must be httpx")
    try:
        return RealHTTPTransportConfig(
            connect_timeout_seconds=float(data["connect_timeout_seconds"]),
            read_timeout_seconds=float(data["read_timeout_seconds"]),
            write_timeout_seconds=float(data["write_timeout_seconds"]),
            pool_timeout_seconds=float(data["pool_timeout_seconds"]),
            total_timeout_seconds=float(data["total_timeout_seconds"]),
            max_response_bytes=int(data["max_response_bytes"]),
            tls_verify=data["tls_verify"],
            follow_redirects=data["follow_redirects"],
            trust_env=data["trust_env"],
            allow_loopback_http=data["allow_loopback_http"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderFactoryError(f"invalid real HTTP transport config: {exc}") from exc


def _provider_transport_config(
    root: Mapping[str, Any], *, provider: str
) -> RealHTTPTransportConfig:
    data = _mapping(root.get("real_http_transport"), "real_http_transport")
    raw_overrides = root.get("provider_transport_overrides", {})
    overrides = _mapping(raw_overrides, "provider_transport_overrides")
    unknown_providers = set(overrides) - _HTTP_PROVIDERS
    if unknown_providers:
        raise ProviderFactoryError(
            "provider transport overrides contain unsupported providers"
        )
    if provider in overrides:
        provider_override = _mapping(
            overrides[provider], f"provider_transport_overrides.{provider}"
        )
        allowed_override_fields = {
            "connect_timeout_seconds",
            "read_timeout_seconds",
            "write_timeout_seconds",
            "pool_timeout_seconds",
            "total_timeout_seconds",
        }
        if set(provider_override) - allowed_override_fields:
            raise ProviderFactoryError(
                "provider transport override may only change timeout fields"
            )
        data.update(provider_override)
    return _transport_config(data)


def _codex_cli_factory_spec(
    *,
    model_key: str,
    model: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> ProviderFactorySpec:
    """Validate the non-HTTP, cached-ChatGPT-login Codex CLI contract."""

    protocol = str(runtime.get("protocol", ""))
    api_primitive = str(runtime.get("api_primitive", ""))
    auth = str(runtime.get("auth", ""))
    if protocol != "codex_exec" or api_primitive != "exec":
        raise ProviderFactoryError("Codex CLI runtime identity is incomplete")
    if auth != "codex_cached_chatgpt_login":
        raise ProviderFactoryError("Codex CLI auth must use cached ChatGPT login")
    if model.get("protocol") != protocol or model.get("api_primitive") != api_primitive:
        raise ProviderFactoryError("Codex CLI model and runtime identity disagree")
    if model.get("auth") != auth:
        raise ProviderFactoryError("Codex CLI model auth identity disagrees")
    forbidden_http_fields = {
        "api_key_env_candidate",
        "base_url",
        "endpoint",
        "resolved_endpoint",
    }
    if forbidden_http_fields.intersection(model):
        raise ProviderFactoryError("Codex CLI model must not declare HTTP/key fields")

    model_id = str(model.get("model_id", ""))
    reasoning_effort = str(model.get("reasoning_effort", ""))
    if not model_id or reasoning_effort not in {
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }:
        raise ProviderFactoryError("Codex CLI model/reasoning identity is invalid")
    lifecycle_status = str(model.get("lifecycle_status", ""))
    if lifecycle_status != "experimental_explicit_only":
        raise ProviderFactoryError("Codex CLI lifecycle must remain explicit-only")
    selection_role = _selection_roles(model)
    if selection_role:
        raise ProviderFactoryError("Codex CLI models must not declare default roles")
    if model.get("structured_output_mode") != "native_schema":
        raise ProviderFactoryError("Codex CLI structured output mode is invalid")
    capabilities = _mapping(model.get("capabilities"), "model capabilities")
    if (
        capabilities.get("supports_vision") is not True
        or capabilities.get("supports_structured_output") is not True
        or capabilities.get("supports_retry") is not False
    ):
        raise ProviderFactoryError("Codex CLI model capabilities are incomplete")

    fixed_runtime = {
        "session": "ephemeral",
        "sandbox": "read-only",
        "approval_policy": "never",
        "ignore_user_config": True,
        "ignore_rules": True,
        "skip_git_repo_check": True,
    }
    if any(runtime.get(key) != value for key, value in fixed_runtime.items()):
        raise ProviderFactoryError("Codex CLI fixed safety flags are not frozen")
    try:
        timeout_seconds = float(runtime["timeout_seconds"])
        retry_attempts = int(runtime["retry_attempts"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderFactoryError(f"Codex CLI runtime limits are invalid: {exc}") from exc
    if timeout_seconds != 180.0 or retry_attempts != 1:
        raise ProviderFactoryError("Codex CLI runtime must freeze 180s and one attempt")

    identity_payload = {
        "factory_version": PROVIDER_FACTORY_VERSION,
        "model_key": model_key,
        "model": dict(model),
        "runtime": dict(runtime),
        "transport": {
            "kind": "codex_cli_subprocess",
            "http_url": False,
            "auth_cache_parsing": False,
        },
    }
    return ProviderFactorySpec(
        model_key=model_key,
        provider="codex_cli",
        protocol=protocol,
        api_primitive=api_primitive,
        model_id=model_id,
        base_url="",
        resolved_endpoint="",
        structured_output_mode="native_schema",
        lifecycle_status=lifecycle_status,
        selection_role=selection_role,
        key_env_name="",
        max_output_tokens=0,
        timeout_seconds=timeout_seconds,
        retry_attempts=retry_attempts,
        user_agent="",
        thinking_config={"reasoning_effort": reasoning_effort},
        messages_path="",
        anthropic_version="",
        transport_config=None,
        config_identity_sha256=sha256_canonical(identity_payload),
        auth_display="Codex ChatGPT login",
        reasoning_effort=reasoning_effort,
    )


def load_provider_factory_spec(
    models_path: str | Path,
    *,
    provider: str,
    model_id: str,
) -> ProviderFactorySpec:
    if provider not in _SUPPORTED_PROVIDERS:
        raise ProviderFactoryError(f"unsupported evaluation provider: {provider}")
    root = _load_models_root(models_path)
    _validated_provider_selection(root)

    runtimes = _mapping(root.get("provider_runtime"), "provider_runtime")
    runtime = _mapping(runtimes.get(provider), f"provider_runtime.{provider}")
    models = _mapping(root.get("models"), "models")
    matches = [
        (key, _mapping(value, f"models.{key}"))
        for key, value in models.items()
        if isinstance(value, Mapping)
        and value.get("provider") == provider
        and value.get("model_id") == model_id
    ]
    if len(matches) != 1:
        raise ProviderFactoryError("provider/model must resolve to exactly one model config")
    model_key, model = matches[0]

    if provider == "codex_cli":
        return _codex_cli_factory_spec(
            model_key=model_key,
            model=model,
            runtime=runtime,
        )

    protocol = str(runtime.get("protocol", ""))
    api_primitive = str(runtime.get("api_primitive", ""))
    base_url = str(runtime.get("base_url", ""))
    if model.get("protocol") != protocol or model.get("base_url") != base_url:
        raise ProviderFactoryError("model and runtime provider identity disagree")
    if model.get("api_primitive", api_primitive) != api_primitive:
        raise ProviderFactoryError("model and runtime API primitive disagree")
    if not base_url or base_url.endswith("/"):
        raise ProviderFactoryError("provider base_url must be explicit without trailing slash")

    if provider == "gemini":
        resolved_endpoint = f"{base_url}/models/{model_id}:generateContent"
        allowed_lifecycle = {
            "primary_candidate_not_smoke_verified",
            "conditional_cost_candidate_not_smoke_verified",
        }
        messages_path = ""
        anthropic_version = ""
        expected_output_mode = "native_schema"
    else:
        messages_path = str(runtime.get("messages_path", ""))
        anthropic_version = str(runtime.get("anthropic_version", ""))
        if messages_path != "/v1/messages" or not anthropic_version:
            raise ProviderFactoryError("Kimi Messages runtime identity is incomplete")
        resolved_endpoint = base_url.rstrip("/") + messages_path
        allowed_lifecycle = {"experimental_non_default"}
        expected_output_mode = "prompt_json_strict"

    if model.get("resolved_endpoint") != resolved_endpoint:
        raise ProviderFactoryError("configured resolved endpoint is not deterministic")
    lifecycle_status = str(model.get("lifecycle_status", ""))
    if lifecycle_status not in allowed_lifecycle:
        raise ProviderFactoryError("model lifecycle is not eligible for evaluation")
    selection_role = _selection_roles(model)
    if model.get("structured_output_mode") != expected_output_mode:
        raise ProviderFactoryError("structured output mode conflicts with provider contract")
    capabilities = _mapping(model.get("capabilities"), "model capabilities")
    if any(
        capabilities.get(key) is not True
        for key in ("supports_vision", "supports_structured_output", "supports_retry")
    ):
        raise ProviderFactoryError("evaluation model capabilities are incomplete")

    key_env_name = str(runtime.get("key_env_name", ""))
    if model.get("api_key_env_candidate") != key_env_name or not key_env_name:
        raise ProviderFactoryError("lazy secret identity conflicts with model config")
    try:
        max_output_tokens = int(runtime["max_output_tokens"])
        timeout_seconds = float(runtime["timeout_seconds"])
        retry_attempts = int(runtime["retry_attempts"])
        user_agent = str(runtime["user_agent"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProviderFactoryError(f"provider runtime limits are invalid: {exc}") from exc
    if max_output_tokens < 1 or timeout_seconds <= 0 or retry_attempts < 1:
        raise ProviderFactoryError("provider runtime limits must be positive")

    transport = _provider_transport_config(root, provider=provider)
    identity_payload = {
        "factory_version": PROVIDER_FACTORY_VERSION,
        "model_key": model_key,
        # Product selection role is hashed by load_configured_model_selection.
        # Excluding it here keeps the adapter/runtime identity stable because
        # no transport, model, schema, or retry behavior changed.
        "model": {key: value for key, value in model.items() if key != "selection_role"},
        "runtime": runtime,
        "transport": transport.identity_payload(),
    }
    return ProviderFactorySpec(
        model_key=model_key,
        provider=provider,
        protocol=protocol,
        api_primitive=api_primitive,
        model_id=model_id,
        base_url=base_url,
        resolved_endpoint=resolved_endpoint,
        structured_output_mode=expected_output_mode,
        lifecycle_status=lifecycle_status,
        selection_role=selection_role,
        key_env_name=key_env_name,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
        retry_attempts=retry_attempts,
        user_agent=user_agent,
        thinking_config=(
            _mapping(runtime["thinking_config"], "thinking_config")
            if runtime.get("thinking_config") is not None
            else None
        ),
        messages_path=messages_path,
        anthropic_version=anthropic_version,
        transport_config=transport,
        config_identity_sha256=sha256_canonical(identity_payload),
    )


def load_provider_factory_spec_by_key(
    models_path: str | Path,
    *,
    model_key: str,
) -> ProviderFactorySpec:
    """Resolve one exact models.yaml key without reading its API key."""

    key = str(model_key or "").strip()
    if not key:
        raise ProviderFactoryError("model_key must be a non-empty models.yaml key")
    root = _load_models_root(models_path)
    _validated_provider_selection(root)
    models = _mapping(root.get("models"), "models")
    model = _mapping(models.get(key), f"models.{key}")
    provider = str(model.get("provider", ""))
    model_id = str(model.get("model_id", ""))
    if provider not in _SUPPORTED_PROVIDERS or not model_id:
        raise ProviderFactoryError("model key is not an eligible GF1 Provider model")
    spec = load_provider_factory_spec(
        models_path,
        provider=provider,
        model_id=model_id,
    )
    if spec.model_key != key:
        raise ProviderFactoryError("model key does not resolve uniquely")
    return spec


def load_workflow_stage_model_selection(
    models_path: str | Path,
    *,
    stage: str,
    model_key: str | None = None,
) -> ConfiguredModelSelection:
    """Resolve a stage default or an eligible explicit stage alternative."""

    normalized_stage = str(stage or "").strip().casefold()
    if normalized_stage not in _WORKFLOW_STAGES:
        raise ProviderFactoryError("workflow stage must be main, retry, or polish")
    root = _load_models_root(models_path)
    defaults = _mapping(
        root.get("workflow_stage_defaults"),
        "workflow_stage_defaults",
    )
    if set(defaults) != set(_WORKFLOW_STAGES):
        raise ProviderFactoryError("workflow_stage_defaults must define main/retry/polish")
    default_keys: dict[str, str] = {}
    for name in _WORKFLOW_STAGES:
        value = defaults.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ProviderFactoryError(f"workflow stage {name} default must be a model key")
        default_keys[name] = value.strip()

    concurrency = _mapping(root.get("workflow_concurrency"), "workflow_concurrency")
    if set(concurrency) != set(_WORKFLOW_STAGES):
        raise ProviderFactoryError("workflow_concurrency must define main/retry/polish")
    stage_models = _mapping(
        concurrency.get(normalized_stage),
        f"workflow_concurrency.{normalized_stage}",
    )
    default_key = default_keys[normalized_stage]
    if default_key not in stage_models:
        raise ProviderFactoryError("workflow stage default lacks a concurrency profile")
    selected_key = str(model_key).strip() if model_key is not None else default_key
    if not selected_key or selected_key not in stage_models:
        raise ProviderFactoryError(
            f"model key is not an eligible explicit alternative for {normalized_stage}"
        )
    spec = load_provider_factory_spec_by_key(models_path, model_key=selected_key)
    required_default_role = f"{normalized_stage}_default"
    if selected_key == default_key and required_default_role not in spec.selection_role:
        raise ProviderFactoryError(
            f"workflow stage default {selected_key} must declare {required_default_role}"
        )
    selection_identity = sha256_canonical(
        {
            "selection_contract_version": "imgdesc-workflow-stage-selection-v0.1",
            "workflow_stage_defaults": defaults,
            "workflow_concurrency": concurrency,
            "stage": normalized_stage,
            "selected_model_key": selected_key,
            "provider_factory_config_sha256": spec.config_identity_sha256,
        }
    )
    return ConfiguredModelSelection(
        role=normalized_stage,
        model_key=spec.model_key,
        provider=spec.provider,
        model_id=spec.model_id,
        lifecycle_status=spec.lifecycle_status,
        selection_role=spec.selection_role,
        config_identity_sha256=selection_identity,
        factory_spec=spec,
    )


def load_workflow_concurrency(
    models_path: str | Path,
    *,
    stage: str,
    model_key: str,
) -> dict[str, int]:
    """Load and validate one eligible stage/model concurrency profile."""

    normalized_stage = str(stage or "").strip().casefold()
    if normalized_stage not in _WORKFLOW_STAGES:
        raise ProviderFactoryError("workflow stage must be main, retry, or polish")
    root = _load_models_root(models_path)
    concurrency = _mapping(root.get("workflow_concurrency"), "workflow_concurrency")
    stage_models = _mapping(
        concurrency.get(normalized_stage),
        f"workflow_concurrency.{normalized_stage}",
    )
    profile = _mapping(
        stage_models.get(model_key),
        f"workflow_concurrency.{normalized_stage}.{model_key}",
    )
    expected = {"concurrency"} if normalized_stage == "polish" else {"probe", "gen"}
    if set(profile) != expected:
        raise ProviderFactoryError(
            f"{normalized_stage} concurrency profile must define {sorted(expected)}"
        )
    output: dict[str, int] = {}
    for name in sorted(expected):
        value = profile.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ProviderFactoryError("workflow concurrency values must be positive integers")
        output[name] = value
    return output


def workflow_model_display_rows(models_path: str | Path) -> list[dict[str, Any]]:
    """Return the secret-free stage/model display used by ``manage.py models``."""

    root = _load_models_root(models_path)
    defaults = _mapping(root.get("workflow_stage_defaults"), "workflow_stage_defaults")
    concurrency = _mapping(root.get("workflow_concurrency"), "workflow_concurrency")
    rows: list[dict[str, Any]] = []
    for stage in _WORKFLOW_STAGES:
        stage_models = _mapping(concurrency.get(stage), f"workflow_concurrency.{stage}")
        default_key = str(defaults.get(stage, "")).strip()
        if default_key not in stage_models:
            raise ProviderFactoryError(f"workflow stage {stage} default is not eligible")
        alternatives = sorted(key for key in stage_models if key != default_key)
        for model_key in [default_key, *alternatives]:
            spec = load_provider_factory_spec_by_key(
                models_path,
                model_key=model_key,
            )
            rows.append(
                {
                    "stage": stage,
                    "is_default": model_key == default_key,
                    "model_key": model_key,
                    "provider": spec.provider,
                    "model_id": spec.model_id,
                    "auth": spec.auth_display or (
                        f"environment:{spec.key_env_name}"
                        if spec.key_env_name
                        else ""
                    ),
                    "lifecycle_status": spec.lifecycle_status,
                    "reasoning_effort": spec.reasoning_effort,
                    "selection_role": list(spec.selection_role),
                    "key_env_name": spec.key_env_name,
                    "eligible_explicit_alternatives": (
                        alternatives if model_key == default_key else []
                    ),
                    "concurrency": load_workflow_concurrency(
                        models_path,
                        stage=stage,
                        model_key=model_key,
                    ),
                }
            )
    return rows


def load_configured_model_selection(
    models_path: str | Path,
    *,
    role: str,
    model_key: str | None = None,
) -> ConfiguredModelSelection:
    """Resolve a configured default or explicit member of the comparison set.

    This validates the complete configured selection set without resolving any
    API key. Explicit provider/model factory loading remains available through
    ``load_provider_factory_spec``.
    """

    if role not in {"default", "comparison"}:
        raise ProviderFactoryError("configured model role must be default or comparison")
    root = _load_models_root(models_path)
    selection = _validated_provider_selection(root)
    models = _mapping(root.get("models"), "models")

    configured_keys = list(_configured_model_keys(root))
    default_key = configured_keys[0]
    comparison_keys = configured_keys[1:]

    # The public model configuration does not embed private evaluation records.
    specs: dict[str, ProviderFactorySpec] = {}
    configured_models: dict[str, dict[str, Any]] = {}
    for configured_key in configured_keys:
        model = _mapping(models.get(configured_key), f"models.{configured_key}")
        provider = str(model.get("provider", ""))
        model_id = str(model.get("model_id", ""))
        if provider not in _SUPPORTED_PROVIDERS:
            raise ProviderFactoryError(
                f"configured selection uses unsupported provider: {provider or '<empty>'}"
            )
        if not model_id:
            raise ProviderFactoryError("configured selection model_id must be explicit")
        spec = load_provider_factory_spec(
            models_path,
            provider=provider,
            model_id=model_id,
        )
        if spec.model_key != configured_key:
            raise ProviderFactoryError("configured model key does not resolve uniquely")
        expected_role = (
            "one workflow default role"
            if configured_key == default_key
            else "auxiliary_comparison"
        )
        role_valid = (
            any(role.endswith("_default") for role in spec.selection_role)
            if configured_key == default_key
            else "auxiliary_comparison" in spec.selection_role
        )
        if not role_valid:
            raise ProviderFactoryError(
                f"configured model {configured_key} must declare {expected_role}"
            )
        specs[configured_key] = spec
        configured_models[configured_key] = model

    if role == "default":
        if model_key is not None and model_key != default_key:
            raise ProviderFactoryError("requested default model key conflicts with config")
        selected_key = default_key
    else:
        if model_key is None:
            if len(comparison_keys) != 1:
                raise ProviderFactoryError(
                    "multiple comparison models require an explicit configured model key"
                )
            selected_key = comparison_keys[0]
        else:
            selected_key = model_key
            if selected_key not in comparison_keys:
                raise ProviderFactoryError(
                    "requested model key is not in the configured comparison set"
                )

    selection_identity = sha256_canonical(
        {
            "selection_contract_version": "imgdesc-model-selection-v0.1",
            "provider_selection": selection,
            "configured_models": configured_models,
            "provider_factory_config_sha256_by_model_key": {
                key: specs[key].config_identity_sha256 for key in configured_keys
            },
        }
    )
    spec = specs[selected_key]
    return ConfiguredModelSelection(
        role=role,
        model_key=spec.model_key,
        provider=spec.provider,
        model_id=spec.model_id,
        lifecycle_status=spec.lifecycle_status,
        selection_role=spec.selection_role,
        config_identity_sha256=selection_identity,
        factory_spec=spec,
    )


def create_real_http_transport(
    spec: ProviderFactorySpec,
    *,
    client_transport: httpx.AsyncBaseTransport | None = None,
) -> RealHTTPTransport:
    if spec.provider not in _HTTP_PROVIDERS or spec.transport_config is None:
        raise ProviderFactoryError("provider does not use the real HTTP transport")
    return RealHTTPTransport(spec.transport_config, client_transport=client_transport)


def build_provider_adapter(
    spec: ProviderFactorySpec,
    *,
    transport: HTTPTransport,
    secret_resolver: SecretResolver | None = None,
    effective_retry_attempts: int | None = None,
) -> GeminiGenerateContentAdapter | KimiCodingPlanAdapter:
    if spec.provider not in _HTTP_PROVIDERS:
        raise ProviderFactoryError("provider does not use an HTTP adapter")
    effective_retry = (
        spec.retry_attempts
        if effective_retry_attempts is None
        else effective_retry_attempts
    )
    if (
        isinstance(effective_retry, bool)
        or not isinstance(effective_retry, int)
        or effective_retry < 1
        or effective_retry > spec.retry_attempts
    ):
        raise ProviderFactoryError(
            "effective retry attempts must be within the runtime maximum"
        )
    resolver = secret_resolver or lazy_environment_secret(spec.key_env_name)
    if spec.provider == "gemini":
        adapter: GeminiGenerateContentAdapter | KimiCodingPlanAdapter = (
            GeminiGenerateContentAdapter(
                config=GeminiAdapterConfig(
                    model_id=spec.model_id,
                    base_url=spec.base_url,
                    max_output_tokens=spec.max_output_tokens,
                    timeout_seconds=spec.timeout_seconds,
                    retry_attempts=effective_retry,
                    thinking_config=spec.thinking_config,
                    user_agent=spec.user_agent,
                ),
                transport=transport,
                api_key_resolver=resolver,
            )
        )
    elif spec.provider == "kimi_coding_plan":
        adapter = KimiCodingPlanAdapter(
            config=KimiCodingPlanConfig(
                model_id=spec.model_id,
                base_url=spec.base_url,
                messages_path=spec.messages_path,
                anthropic_version=spec.anthropic_version,
                max_output_tokens=spec.max_output_tokens,
                timeout_seconds=spec.timeout_seconds,
                retry_attempts=effective_retry,
                thinking_config=spec.thinking_config,
                user_agent=spec.user_agent,
                lifecycle_status=spec.lifecycle_status,
            ),
            transport=transport,
            api_key_resolver=resolver,
        )
    else:  # load_provider_factory_spec 已阻断
        raise ProviderFactoryError("unsupported provider")

    identity = adapter.adapter_identity
    if (
        identity.provider != spec.provider
        or identity.protocol != spec.protocol
        or identity.api_primitive != spec.api_primitive
        or identity.model_id != spec.model_id
        or identity.base_url != spec.base_url
        or identity.resolved_endpoint != spec.resolved_endpoint
        or identity.structured_output_mode != spec.structured_output_mode
    ):
        raise ProviderFactoryError("constructed adapter identity conflicts with factory spec")
    adapter.adapter_identity = replace(
        identity,
        runtime_retry_attempts_max=spec.retry_attempts,
        provider_factory_config_sha256=spec.config_identity_sha256,
    )
    return adapter
