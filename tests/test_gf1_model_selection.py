from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from openpyxl import Workbook

import img_desc_main
import img_desc_polish
import img_desc_polish_review
import img_desc_retry
import imgdesc.gf1_runtime as gf1_runtime
import imgdesc.provider_adapter_common as provider_common
import manage
from imgdesc.gf1_runtime import (
    build_persistent_runtime,
    resolve_gf1_concurrency,
    resolve_gf1_model_selection,
)
from imgdesc.provider_factory import (
    ProviderFactoryError,
    load_configured_model_selection,
    load_provider_factory_spec,
)


REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models.yaml"
PROMPT_SHA256 = {
    "prompts_retry_probe.yaml": (
        "e14c354b3da43aefc2a2e743397816460b54692c753165f8b68bafd391948ee6"
    ),
    "prompts_retry_none.yaml": (
        "eff9127528103a20aa5c3b6df2a9a968c577cebc7b7f87f9416c62a3d6ce1f2b"
    ),
    "prompts_retry_single.yaml": (
        "faad480d47b1abc8e26df565c008684dff9148e770a438d617a3ac8089ef8fb9"
    ),
    "prompts_retry_multi.yaml": (
        "a91e02d540110383704edb8936a0b0c259032d3aee0c33c87e1dcf0678960bdc"
    ),
}


class FakeRuntime:
    client = object()

    def __enter__(self) -> "FakeRuntime":
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _write_workbook(path: Path, row: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    headers = list(row)
    sheet.append(headers)
    sheet.append([row[name] for name in headers])
    workbook.save(path)
    workbook.close()
    return path


def _write_models(path: Path, mutate) -> Path:
    data = yaml.safe_load(MODELS.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_models_yaml_freezes_stage_defaults_roles_concurrency_and_timeouts() -> None:
    data = yaml.safe_load(MODELS.read_text(encoding="utf-8"))
    selection = data["provider_selection"]

    assert selection["default_model_key"] == "kimi_coding_plan_k3"
    assert selection["comparison_model_keys"] == ["gemini_3_6_flash"]
    assert selection["automatic_fallback"] is False
    assert selection["parallel_dual_provider_calls"] is False
    assert selection["response_merging"] is False
    assert data["workflow_stage_defaults"] == {
        "main": "gemini_3_6_flash",
        "retry": "kimi_coding_plan_k3",
        "polish": "kimi_coding_plan_k3",
    }
    assert data["workflow_concurrency"]["main"]["gemini_3_6_flash"] == {
        "probe": 1,
        "gen": 1,
    }
    assert data["workflow_concurrency"]["retry"]["kimi_coding_plan_k3"] == {
        "probe": 4,
        "gen": 2,
    }
    assert data["workflow_concurrency"]["polish"]["kimi_coding_plan_k3"] == {
        "concurrency": 4,
    }
    for model_key in (
        "codex_cli_gpt_5_6_terra_high",
        "codex_cli_gpt_5_6_sol_medium",
    ):
        assert data["workflow_concurrency"]["main"][model_key] == {
            "probe": 10,
            "gen": 10,
        }
        assert data["workflow_concurrency"]["retry"][model_key] == {
            "probe": 10,
            "gen": 10,
        }
        assert data["workflow_concurrency"]["polish"][model_key] == {
            "concurrency": 10,
        }
    assert data["models"]["kimi_coding_plan_k3"]["selection_role"] == [
        "retry_default",
        "polish_default",
        "explicit_main_alternative",
    ]
    assert data["models"]["gemini_3_6_flash"]["selection_role"] == [
        "main_default",
        "auxiliary_comparison",
    ]
    assert data["provider_runtime"]["gemini"]["timeout_seconds"] == 60.0
    assert data["provider_runtime"]["kimi_coding_plan"]["timeout_seconds"] == 120.0
    assert data["provider_runtime"]["codex_cli"] == {
        "protocol": "codex_exec",
        "api_primitive": "exec",
        "auth": "codex_cached_chatgpt_login",
        "session": "ephemeral",
        "sandbox": "read-only",
        "approval_policy": "never",
        "ignore_user_config": True,
        "ignore_rules": True,
        "skip_git_repo_check": True,
        "timeout_seconds": 180.0,
        "retry_attempts": 1,
    }
    assert data["real_http_transport"]["read_timeout_seconds"] == 120.0
    assert data["real_http_transport"]["total_timeout_seconds"] == 130.0
    assert data["provider_transport_overrides"]["gemini"] == {
        "read_timeout_seconds": 60.0,
        "total_timeout_seconds": 75.0,
    }


def test_configured_factory_selection_is_deterministic_and_zero_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ExplodingEnvironment(dict):
        def get(self, *_args, **_kwargs):
            raise AssertionError("configured selection read an API key")

    monkeypatch.setattr(provider_common.os, "environ", ExplodingEnvironment())
    default = load_configured_model_selection(MODELS, role="default")
    comparison = load_configured_model_selection(MODELS, role="comparison")
    repeated = load_configured_model_selection(MODELS, role="default")

    assert default == repeated
    assert default.model_key == "kimi_coding_plan_k3"
    assert default.provider == "kimi_coding_plan"
    assert default.model_id == "k3"
    assert default.lifecycle_status == "experimental_non_default"
    assert default.selection_role == (
        "retry_default",
        "polish_default",
        "explicit_main_alternative",
    )
    assert comparison.model_key == "gemini_3_6_flash"
    assert comparison.provider == "gemini"
    assert comparison.model_id == "gemini-3.6-flash"
    assert comparison.selection_role == ("main_default", "auxiliary_comparison")
    assert default.config_identity_sha256 == comparison.config_identity_sha256
    assert default.config_identity_sha256.startswith("sha256:")
    assert len(default.config_identity_sha256) == len("sha256:") + 64


@pytest.mark.parametrize(
    "case",
    [
        "duplicate",
        "overlap",
        "missing",
        "runtime",
        "capability",
        "wrong_role",
        "kimi_api",
    ],
)
def test_configured_selection_fails_closed_on_invalid_role_set(
    tmp_path: Path,
    case: str,
) -> None:
    def mutate(data: dict[str, Any]) -> None:
        selection = data["provider_selection"]
        if case == "duplicate":
            selection["comparison_model_keys"] = [
                "gemini_3_6_flash",
                "gemini_3_6_flash",
            ]
        elif case == "overlap":
            selection["comparison_model_keys"] = ["kimi_coding_plan_k3"]
        elif case == "missing":
            selection["default_model_key"] = "missing_model"
        elif case == "runtime":
            del data["provider_runtime"]["kimi_coding_plan"]
        elif case == "capability":
            data["models"]["kimi_coding_plan_k3"]["capabilities"][
                "supports_vision"
            ] = False
        elif case == "wrong_role":
            data["models"]["kimi_coding_plan_k3"]["selection_role"] = [
                "auxiliary_comparison"
            ]
        elif case == "kimi_api":
            selection["default_model_key"] = "kimi_k2_official"

    changed = _write_models(tmp_path / f"{case}.yaml", mutate)
    with pytest.raises(ProviderFactoryError):
        load_configured_model_selection(changed, role="default")


def test_explicit_factory_loading_remains_available() -> None:
    gemini = load_provider_factory_spec(
        MODELS,
        provider="gemini",
        model_id="gemini-3.6-flash",
    )
    k3 = load_provider_factory_spec(
        MODELS,
        provider="kimi_coding_plan",
        model_id="k3",
    )
    terra = load_provider_factory_spec(
        MODELS,
        provider="codex_cli",
        model_id="gpt-5.6-terra",
    )
    sol = load_provider_factory_spec(
        MODELS,
        provider="codex_cli",
        model_id="gpt-5.6-sol",
    )

    assert gemini.model_key == "gemini_3_6_flash"
    assert gemini.selection_role == ("main_default", "auxiliary_comparison")
    assert k3.model_key == "kimi_coding_plan_k3"
    assert k3.selection_role == (
        "retry_default",
        "polish_default",
        "explicit_main_alternative",
    )
    assert gemini.transport_config.read_timeout_seconds == 60.0
    assert gemini.transport_config.total_timeout_seconds == 75.0
    assert k3.transport_config.read_timeout_seconds == 120.0
    assert k3.transport_config.total_timeout_seconds == 130.0
    assert terra.model_key == "codex_cli_gpt_5_6_terra_high"
    assert terra.reasoning_effort == "high"
    assert terra.auth_display == "Codex ChatGPT login"
    assert terra.lifecycle_status == "experimental_explicit_only"
    assert terra.transport_config is None
    assert sol.model_key == "codex_cli_gpt_5_6_sol_medium"
    assert sol.reasoning_effort == "medium"
    assert sol.transport_config is None


def test_manage_models_displays_codex_auth_lifecycle_reasoning_and_concurrency(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert manage.show_models(str(MODELS)) == 0
    output = capsys.readouterr().out

    assert "Codex ChatGPT login" in output
    assert "experimental_explicit_only" in output
    assert "codex_cli_gpt_5_6_terra_high" in output
    assert "codex_cli_gpt_5_6_sol_medium" in output
    assert "\thigh\t" in output
    assert "\tmedium\t" in output
    assert "gen=10,probe=10" in output
    assert "concurrency=10" in output
    assert "token" not in output.casefold()


def test_cli_selection_resolves_default_and_explicit_and_rejects_partial() -> None:
    default = resolve_gf1_model_selection(
        models_path=MODELS,
        stage="main",
        model_key=None,
        provider=None,
        model_id=None,
    )
    explicit = resolve_gf1_model_selection(
        models_path=MODELS,
        stage="main",
        model_key="kimi_coding_plan_k3",
        provider=None,
        model_id=None,
    )

    assert default.identity_payload()["selection_source"] == "configured_stage_default"
    assert default.model_key == "gemini_3_6_flash"
    assert default.provider == "gemini"
    assert default.model_id == "gemini-3.6-flash"
    assert explicit.identity_payload()["selection_source"] == "explicit_model_key"
    assert explicit.model_key == "kimi_coding_plan_k3"
    with pytest.raises(ProviderFactoryError, match="provided together"):
        resolve_gf1_model_selection(
            models_path=MODELS,
            stage="main",
            model_key=None,
            provider="gemini",
            model_id=None,
        )
    with pytest.raises(ProviderFactoryError, match="provided together"):
        resolve_gf1_model_selection(
            models_path=MODELS,
            stage="main",
            model_key=None,
            provider=None,
            model_id="gemini-3.6-flash",
        )
    with pytest.raises(ProviderFactoryError, match="cannot be combined"):
        resolve_gf1_model_selection(
            models_path=MODELS,
            stage="main",
            model_key="kimi_coding_plan_k3",
            provider="gemini",
            model_id="gemini-3.6-flash",
        )


@pytest.mark.parametrize(
    ("override", "expected_source", "expected_key", "expected_provider", "expected_model"),
    [
        ([], "configured_stage_default", "gemini_3_6_flash", "gemini", "gemini-3.6-flash"),
        (
            ["--model-key", "kimi_coding_plan_k3"],
            "explicit_model_key",
            "kimi_coding_plan_k3",
            "kimi_coding_plan",
            "k3",
        ),
        (
            ["--provider", "kimi_coding_plan", "--model-id", "k3"],
            "explicit_provider_model",
            "kimi_coding_plan_k3",
            "kimi_coding_plan",
            "k3",
        ),
        (
            ["--model-key", "codex_cli_gpt_5_6_terra_high"],
            "explicit_model_key",
            "codex_cli_gpt_5_6_terra_high",
            "codex_cli",
            "gpt-5.6-terra",
        ),
    ],
)
def test_main_cli_records_default_or_explicit_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    override: list[str],
    expected_source: str,
    expected_key: str,
    expected_provider: str,
    expected_model: str,
) -> None:
    input_dir = tmp_path / "pics_ready"
    input_dir.mkdir()
    (input_dir / "fixture.jpg").write_bytes(b"offline-fixture")
    captured: dict[str, Any] = {}

    def fake_runtime(**kwargs: Any) -> FakeRuntime:
        captured.update(kwargs)
        return FakeRuntime()

    async def fake_workflow(**_kwargs: Any) -> dict[str, Any]:
        return {"failed_count": 0, "success_count": 1, "records": []}

    monkeypatch.setattr(img_desc_main, "build_persistent_runtime", fake_runtime)
    monkeypatch.setattr(img_desc_main, "run_main_workflow", fake_workflow)
    exit_code = img_desc_main.main(
        [
            "--input-dir",
            str(input_dir),
            "--output-file",
            str(tmp_path / "z_fixture.xlsx"),
            "--retry-prompts-root",
            str(REPO),
            "--models",
            str(MODELS),
            "--run-id",
            "main-selection-fixture",
            "--call-budget",
            "1",
            "--allow-provider-send",
            *override,
        ]
    )

    assert exit_code == 0
    selected = captured["model_selection"]
    assert selected.selection_source == expected_source
    assert selected.model_key == expected_key
    assert selected.provider == expected_provider
    assert selected.model_id == expected_model
    expected_concurrency = 10 if expected_provider == "codex_cli" else 1
    assert captured["concurrency_profile"] == {
        "global": expected_concurrency * 2,
        "probe": expected_concurrency,
        "gen": expected_concurrency,
        "batch_size": 1,
    }
    summary = json.loads(capsys.readouterr().out)
    assert summary["selection_source"] == expected_source
    assert summary["model_key"] == expected_key
    assert summary["provider"] == expected_provider
    assert summary["model_id"] == expected_model


@pytest.mark.parametrize(
    "partial",
    [
        ["--provider", "gemini"],
        ["--model-id", "gemini-3.6-flash"],
    ],
)
def test_main_cli_rejects_partial_model_override(
    tmp_path: Path,
    partial: list[str],
) -> None:
    with pytest.raises(SystemExit, match="provided together"):
        img_desc_main.main(
            [
                "--input-dir",
                str(tmp_path / "not-read"),
                "--models",
                str(MODELS),
                "--run-id",
                "partial-fixture",
                "--call-budget",
                "1",
                "--allow-provider-send",
                *partial,
            ]
        )


@pytest.mark.parametrize(
    "model_key",
    [None, "codex_cli_gpt_5_6_sol_medium"],
)
def test_retry_target_uses_default_or_explicit_codex_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_key: str | None,
) -> None:
    source = _write_workbook(
        tmp_path / "reviewed.xlsx",
        {
            "original_filename": "fixture.jpg",
            "asset_id": "sha256:" + "a" * 64,
            "ok?": "FALSE",
            "status": "SUCCESS",
        },
    )
    captured: dict[str, Any] = {}

    def fake_runtime(**kwargs: Any) -> FakeRuntime:
        captured.update(kwargs)
        return FakeRuntime()

    async def fake_retry_workflow(**_kwargs: Any) -> dict[str, Any]:
        return {"target_count": 1, "records": [{"status": "SUCCESS"}]}

    monkeypatch.setattr(img_desc_retry, "build_persistent_runtime", fake_runtime)
    monkeypatch.setattr(img_desc_retry, "run_retry_workflow", fake_retry_workflow)
    arguments = [
            "--input-file",
            str(source),
            "--output-file",
            str(tmp_path / "b_fixture.xlsx"),
            "--prompts-root",
            str(REPO),
            "--models",
            str(MODELS),
            "--run-id",
            "retry-selection-fixture",
            "--call-budget",
            "1",
            "--allow-provider-send",
        ]
    if model_key is not None:
        arguments.extend(["--model-key", model_key])
    exit_code = img_desc_retry.main(arguments)

    assert exit_code == 0
    selected = captured["model_selection"]
    if model_key is None:
        assert selected.selection_source == "configured_stage_default"
        assert selected.model_key == "kimi_coding_plan_k3"
        assert captured["concurrency_profile"] == {
            "global": 6,
            "probe": 4,
            "gen": 2,
            "batch_size": 1,
        }
    else:
        assert selected.selection_source == "explicit_model_key"
        assert selected.model_key == model_key
        assert selected.provider == "codex_cli"
        assert captured["concurrency_profile"] == {
            "global": 20,
            "probe": 10,
            "gen": 10,
            "batch_size": 1,
        }
    summary = json.loads(capsys.readouterr().out)
    assert summary["selection_source"] == selected.selection_source


def test_zero_target_retry_does_not_resolve_model_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _write_workbook(
        tmp_path / "reviewed.xlsx",
        {
            "original_filename": "fixture.jpg",
            "asset_id": "sha256:" + "b" * 64,
            "ok?": "TRUE",
            "status": "SUCCESS",
        },
    )

    def forbidden_selection(**_kwargs: Any):
        raise AssertionError("zero-target retry loaded the configured default")

    async def fake_retry_workflow(**_kwargs: Any) -> dict[str, Any]:
        return {"target_count": 0, "records": [{"status": "SUCCESS"}]}

    monkeypatch.setattr(
        img_desc_retry,
        "resolve_gf1_model_selection",
        forbidden_selection,
    )
    monkeypatch.setattr(img_desc_retry, "run_retry_workflow", fake_retry_workflow)
    assert (
        img_desc_retry.main(
            [
                "--input-file",
                str(source),
                "--output-file",
                str(tmp_path / "b_fixture.xlsx"),
                "--prompts-root",
                str(REPO),
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "model_key",
    [None, "codex_cli_gpt_5_6_terra_high"],
)
def test_polish_target_uses_default_or_explicit_codex_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    model_key: str | None,
) -> None:
    source = _write_workbook(
        tmp_path / "b_fixture.xlsx",
        {
            "original_filename": "fixture.jpg",
            "asset_id": "sha256:" + "c" * 64,
            "title": "Original title",
            "caption": "Original caption",
            "caption_en": "Original English caption",
            "polish_prompt": "N-1-标准多样性版",
            "polish_error": "",
        },
    )
    captured: dict[str, Any] = {}

    def fake_runtime(**kwargs: Any) -> FakeRuntime:
        captured.update(kwargs)
        return FakeRuntime()

    class FakeProcessor:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def process_records(
            self,
            records: list[dict[str, Any]],
            **_kwargs: Any,
        ) -> list[dict[str, Any]]:
            output = [dict(record) for record in records]
            output[0].update(
                {
                    "r_title": "Polished title",
                    "r_caption": "Polished caption",
                    "r_caption_en": "Polished English caption",
                    "polish_error": "",
                    "polish_attempts": 1,
                }
            )
            return output

    class FakeImageHandler:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def batch_process_images(self, _records: list[dict[str, Any]]) -> dict[str, Any]:
            return {"success_count": 1, "failure_count": 0, "errors": []}

    monkeypatch.setattr(img_desc_polish, "build_persistent_runtime", fake_runtime)
    monkeypatch.setattr(img_desc_polish, "PolishProcessor", FakeProcessor)
    monkeypatch.setattr(img_desc_polish, "ImageHandler", FakeImageHandler)
    arguments = [
            "--input-file",
            str(source),
            "--output-file",
            str(tmp_path / "r_fixture.xlsx"),
            "--output-file-2",
            str(tmp_path),
            "--output-file-3",
            str(tmp_path),
            "--processed-dir",
            str(tmp_path / "processed"),
            "--temp-dir",
            str(tmp_path / "r_processed"),
            "--prompts-dir",
            str(REPO / "polish_prompts"),
            "--models",
            str(MODELS),
            "--run-id",
            "polish-selection-fixture",
            "--call-budget",
            "1",
            "--allow-provider-send",
        ]
    if model_key is not None:
        arguments.extend(["--model-key", model_key])
    exit_code = img_desc_polish.main(arguments)

    assert exit_code == 0
    selected = captured["model_selection"]
    if model_key is None:
        assert selected.selection_source == "configured_stage_default"
        assert selected.model_key == "kimi_coding_plan_k3"
        assert captured["concurrency_profile"] == {
            "global": 4,
            "probe": 0,
            "gen": 4,
            "batch_size": 1,
        }
    else:
        assert selected.selection_source == "explicit_model_key"
        assert selected.model_key == model_key
        assert selected.provider == "codex_cli"
        assert captured["concurrency_profile"] == {
            "global": 10,
            "probe": 0,
            "gen": 10,
            "batch_size": 1,
        }
    summary = json.loads(capsys.readouterr().out)
    assert summary["selection_source"] == selected.selection_source


def test_persistent_runtime_records_selection_source_and_model_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selection = resolve_gf1_model_selection(
        models_path=MODELS,
        stage="retry",
        model_key=None,
        provider=None,
        model_id=None,
    )
    monkeypatch.setattr(
        gf1_runtime,
        "build_adapter_client",
        lambda **_kwargs: object(),
    )

    with build_persistent_runtime(
        models_path=MODELS,
        model_selection=selection,
        run_id="identity-fixture",
        state_db=tmp_path / "state.sqlite3",
        call_budget=1,
        input_identity={"root": "fixture", "assets": []},
        mode="gf1_probe_route_gen",
        prompt_version="fixture-prompt",
        concurrency_profile={"global": 6, "probe": 4, "gen": 2, "batch_size": 3},
    ) as runtime:
        identity = runtime.state.summary("identity-fixture")["run_identity"]

    assert identity["stage"] == "retry"
    assert identity["selection_source"] == "configured_stage_default"
    assert identity["model_key"] == "kimi_coding_plan_k3"
    assert identity["provider"] == "kimi_coding_plan"
    assert identity["model_id"] == "k3"
    assert identity["selection_role"] == [
        "retry_default",
        "polish_default",
        "explicit_main_alternative",
    ]
    assert identity["concurrency_profile"] == {
        "global": 6,
        "probe": 4,
        "gen": 2,
        "batch_size": 3,
    }
    assert identity["selection_config_identity_sha256"].startswith("sha256:")


def test_review_cli_has_no_model_config_or_secret_surface() -> None:
    destinations = {
        action.dest for action in img_desc_polish_review.build_parser()._actions
    }
    source = (REPO / "img_desc_polish_review.py").read_text(encoding="utf-8")

    assert {"models", "provider", "model_id", "allow_provider_send"}.isdisjoint(
        destinations
    )
    assert "provider_factory" not in source
    assert "API_KEY" not in source
    assert "os.environ" not in source


def test_active_retry_prompt_bytes_remain_frozen() -> None:
    for relative, expected in PROMPT_SHA256.items():
        assert hashlib.sha256((REPO / relative).read_bytes()).hexdigest() == expected
