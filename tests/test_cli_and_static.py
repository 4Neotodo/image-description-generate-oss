from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from imgdesc.cli import main
from imgdesc.providers import doctor_model


def test_doctor_rejects_model_without_vision():
    result = doctor_model("models.yaml", "kimi_k2_official")
    assert result["ok"] is False
    assert "supports_vision" in result["errors"][0]


def test_all_models_declare_capabilities():
    config = yaml.safe_load(Path("models.yaml").read_text(encoding="utf-8"))
    assert config["provider_selection"] == {
        "explicit_only": True,
        "automatic_fallback": False,
        "parallel_dual_provider_calls": False,
        "response_merging": False,
        "default_model_key": "kimi_coding_plan_k3",
        "comparison_model_keys": ["gemini_3_6_flash"],
    }
    models = config["models"]
    for name, config in models.items():
        assert set(config["capabilities"]) == {
            "supports_vision",
            "supports_structured_output",
            "supports_retry",
        }, name
        assert config["structured_output_mode"] in {
            "native_schema",
            "prompt_json_strict",
            "none",
        }, name


def test_models_freeze_gemini_and_kimi_candidate_contracts():
    models = yaml.safe_load(Path("models.yaml").read_text(encoding="utf-8"))["models"]
    assert models["gemini_3_6_flash"]["lifecycle_status"] == (
        "primary_candidate_not_smoke_verified"
    )
    assert models["gemini_pro"]["lifecycle_status"] == "legacy_migration_only"
    kimi = [value for value in models.values() if value["provider"] == "kimi_coding_plan"]
    assert {value["model_id"] for value in kimi} == {
        "k3",
        "k3-256k",
        "kimi-for-coding",
        "kimi-for-coding-highspeed",
    }
    assert all(value["base_url"] == "https://api.kimi.com/coding" for value in kimi)
    assert all(not value["base_url"].endswith("/") for value in kimi)
    assert all(
        value["resolved_endpoint"] == "https://api.kimi.com/coding/v1/messages"
        for value in kimi
    )
    assert all(value["lifecycle_status"] == "experimental_non_default" for value in kimi)


def test_default_import_graph_does_not_load_gcv():
    command = [
        sys.executable,
        "-c",
        (
            "import json,sys,imgdesc.cli,img_desc_main,img_desc_retry,llm_client;"
            "print(json.dumps(sorted(k for k in sys.modules if k.startswith('google.cloud') "
            "or k == 'legacy.vision_async')))"
        ),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(completed.stdout) == []


def test_default_package_and_production_requirements_are_gcv_free():
    prohibited = [
        "google.cloud",
        "google-cloud-vision",
        "vision_async",
        "LANDMARK_DETECTION",
        "LABEL_DETECTION",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "gcp-sa.json",
        ".secrets",
    ]
    package_text = "\n".join(
        path.read_text(encoding="utf-8") for path in Path("imgdesc").glob("*.py")
    )
    requirements = Path("requirements.txt").read_text(encoding="utf-8")
    for token in prohibited:
        assert token not in package_text
        assert token not in requirements


def test_cli_inventory_dry_run_and_mock_run(tmp_path, make_image, capsys):
    input_dir = tmp_path / "input"
    make_image(input_dir / "one.jpg")
    evidence = tmp_path / "evidence"
    manifest = evidence / "manifest.json"
    assert main(["inventory", "--input", str(input_dir), "--manifest", str(manifest)]) == 0
    inventory_result = json.loads(capsys.readouterr().out)
    assert inventory_result["asset_count"] == 1

    assert (
        main(
            [
                "run",
                "--manifest",
                str(manifest),
                "--evidence-dir",
                str(evidence),
                "--state-db",
                str(evidence / "state.sqlite3"),
                "--processed-dir",
                str(tmp_path / "processed"),
                "--dry-run",
                "--call-budget",
                "0",
            ]
        )
        == 0
    )
    dry_result = json.loads(capsys.readouterr().out)
    assert dry_result["provider_calls"] == 0
    assert not (evidence / "state.sqlite3").exists()

    assert (
        main(
            [
                "run",
                "--manifest",
                str(manifest),
                "--evidence-dir",
                str(evidence),
                "--state-db",
                str(evidence / "state.sqlite3"),
                "--processed-dir",
                str(tmp_path / "processed"),
                "--call-budget",
                "0",
            ]
        )
        == 0
    )
    run_result = json.loads(capsys.readouterr().out)
    assert run_result["provider_calls_used"] == 0
    assert run_result["gcv_calls_used"] == 0
    assert run_result["mock_calls_used"] == 1
    assert run_result["counts"] == {"review_required": 1}

    forbidden_review = input_dir / "review.xlsx"
    assert (
        main(
            [
                "export-review",
                "--run-id",
                run_result["run_id"],
                "--state-db",
                str(evidence / "state.sqlite3"),
                "--output",
                str(forbidden_review),
            ]
        )
        == 2
    )
    assert not forbidden_review.exists()
    assert "outside the read-only input root" in json.loads(capsys.readouterr().err)["message"]


def test_cli_refuses_nonzero_real_call_budget(tmp_path, make_image, capsys):
    input_dir = tmp_path / "input"
    make_image(input_dir / "one.jpg")
    exit_code = main(
        [
            "run",
            "--input",
            str(input_dir),
            "--evidence-dir",
            str(tmp_path / "evidence"),
            "--call-budget",
            "1",
        ]
    )
    assert exit_code == 2
    error = json.loads(capsys.readouterr().err)
    assert "call-budget 0" in error["message"]


def test_cli_mock_provider_cannot_claim_a_real_model(tmp_path, make_image, capsys):
    input_dir = tmp_path / "input"
    make_image(input_dir / "one.jpg")
    exit_code = main(
        [
            "run",
            "--input",
            str(input_dir),
            "--evidence-dir",
            str(tmp_path / "evidence"),
            "--model",
            "gemini_pro",
        ]
    )
    assert exit_code == 2
    error = json.loads(capsys.readouterr().err)
    assert "mock_vision" in error["message"]


def test_cli_exposes_explicit_real_provider_choices_but_keeps_zero_call_kill_switch(
    capsys,
):
    for provider, model in [
        ("gemini", "gemini_3_6_flash"),
        ("kimi_coding_plan", "kimi_coding_plan_k3"),
    ]:
        exit_code = main(
            [
                "run",
                "--provider",
                provider,
                "--model",
                model,
                "--call-budget",
                "0",
            ]
        )
        assert exit_code == 2
        error = json.loads(capsys.readouterr().err)
        assert "fake transports" in error["message"]


def test_cli_resume_and_force_are_mutually_exclusive(tmp_path, make_image, capsys):
    input_dir = tmp_path / "input"
    make_image(input_dir / "one.jpg")
    exit_code = main(
        [
            "run",
            "--input",
            str(input_dir),
            "--evidence-dir",
            str(tmp_path / "evidence"),
            "--resume",
            "--force",
        ]
    )
    assert exit_code == 2
    error = json.loads(capsys.readouterr().err)
    assert "mutually exclusive" in error["message"]


def test_inventory_refuses_to_write_manifest_inside_input_root(
    tmp_path, make_image, capsys
):
    input_dir = tmp_path / "input"
    make_image(input_dir / "one.jpg")
    manifest = input_dir / "manifest.json"
    exit_code = main(
        ["inventory", "--input", str(input_dir), "--manifest", str(manifest)]
    )
    assert exit_code == 2
    assert not manifest.exists()
    error = json.loads(capsys.readouterr().err)
    assert "outside the read-only input root" in error["message"]
