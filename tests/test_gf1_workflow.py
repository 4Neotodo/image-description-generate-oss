from __future__ import annotations

import asyncio
import ast
import hashlib
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

from file_manager import FileManager
from img_desc_retry import main as retry_main
from imgdesc.gf1_prompts import RetryPromptAuthority
from imgdesc.gf1_workflow import (
    MAIN_COLUMNS,
    decide_route,
    default_retry_output,
    find_review_workbook,
    retry_trigger,
    route_from_landmarks,
    run,
    run_main_workflow,
    run_retry_workflow,
    sha256_file,
    write_main_workbook,
)


REPO = Path(__file__).resolve().parents[1]


class RecordingClient:
    def __init__(self, probes: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.probes = probes or {}
        self.calls: list[dict[str, Any]] = []

    async def probe(
        self,
        image_path: Path,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {
                "stage": "probe",
                "image": image_path,
                "image_attached": image_path.is_file(),
                "prompt_version": prompt_version,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        return list(self.probes.get(image_path.stem, []))

    async def generate(
        self,
        image_path: Path,
        *,
        system_prompt: str,
        user_prompt: str,
        prompt_version: str,
    ) -> dict[str, str]:
        self.calls.append(
            {
                "stage": "gen",
                "image": image_path,
                "image_attached": image_path.is_file(),
                "prompt_version": prompt_version,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        return {
            "title": f"title-{image_path.stem}",
            "caption": "fixture caption",
            "caption_en": "fixture English caption",
            "landmark": "MALICIOUS_PROVIDER_VALUE",
            "detected_landmarks": "MALICIOUS_PROVIDER_VALUE",
            "route_auto": "none",
            "asset_id": "MALICIOUS_PROVIDER_VALUE",
            "ok?": "FALSE",
            "status": "FAILED",
        }

    async def polish(self, **_kwargs: Any) -> dict[str, str]:
        raise AssertionError("workflow fixture must not call polish")


class DelayedConcurrencyClient(RecordingClient):
    def __init__(self) -> None:
        super().__init__()
        self.active = {"probe": 0, "gen": 0}
        self.maximum = {"probe": 0, "gen": 0}
        self.probe_completed: set[str] = set()

    async def probe(self, image_path: Path, **kwargs: Any) -> list[dict[str, Any]]:
        self.active["probe"] += 1
        self.maximum["probe"] = max(self.maximum["probe"], self.active["probe"])
        self.calls.append({"stage": "probe", "image": image_path, **kwargs})
        await asyncio.sleep(0.01 + (0.003 if image_path.stem.endswith("1") else 0))
        self.active["probe"] -= 1
        self.probe_completed.add(image_path.stem)
        return []

    async def generate(self, image_path: Path, **kwargs: Any) -> dict[str, str]:
        assert image_path.stem in self.probe_completed
        self.active["gen"] += 1
        self.maximum["gen"] = max(self.maximum["gen"], self.active["gen"])
        self.calls.append({"stage": "gen", "image": image_path, **kwargs})
        await asyncio.sleep(0.012 if image_path.stem.endswith("1") else 0.004)
        self.active["gen"] -= 1
        return {
            "title": f"title-{image_path.stem}",
            "caption": "fixture caption",
            "caption_en": "fixture English caption",
        }


def _workbook_with_review_contract(path: Path, *, target: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["original_filename", "asset_id", "ok?", "status", "formula"])
    sheet.append(
        [
            "fixture.jpg",
            "sha256:" + "a" * 64,
            "FALSE" if target else "TRUE",
            "SUCCESS",
            "=1+1",
        ]
    )
    sheet.freeze_panes = "C3"
    validation = DataValidation(
        type="list", formula1='"TRUE,FALSE,INCOMPLETE"', allow_blank=True
    )
    sheet.add_data_validation(validation)
    validation.add("C2:C20")
    workbook.save(path)
    workbook.close()
    return path


@pytest.mark.parametrize(
    ("detected", "expected"),
    [
        ([], "none"),
        ([{"name": "A", "confidence": 0.9}], "single"),
        (
            [
                {"name": "A", "confidence": 0.9},
                {"name": "B", "confidence": 0.8},
            ],
            "multi",
        ),
    ],
)
def test_probe_route_contract(detected: list[dict[str, Any]], expected: str) -> None:
    route, landmarks, manual = decide_route([], detected, threshold=0.6)
    assert route == expected
    assert manual is False
    assert route_from_landmarks(landmarks) == expected


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        ({"ok?": "FALSE", "status": "SUCCESS"}, True),
        ({"ok?": "INCOMPLETE", "status": "SUCCESS"}, True),
        ({"ok?": "TRUE", "status": "FAILED"}, True),
        ({"ok?": "TRUE", "status": "SUCCESS"}, False),
        ({"ok?": "", "status": ""}, False),
    ],
)
def test_retry_trigger_set_is_exact(record: dict[str, str], expected: bool) -> None:
    assert retry_trigger(record) is expected


def test_main_fixture_writes_valid_z_workbook_and_keeps_route_authority(
    tmp_path: Path, make_image,
) -> None:
    input_dir = tmp_path / "pics_ready"
    make_image(input_dir / "empty.jpg", color=(10, 20, 30))
    make_image(input_dir / "one.jpg", color=(40, 50, 60))
    make_image(input_dir / "multi.jpg", color=(70, 80, 90))
    probes = {
        "empty": [],
        "one": [{"name": "A", "confidence": 0.9}],
        "multi": [
            {"name": "A", "confidence": 0.95},
            {"name": "B", "confidence": 0.8},
        ],
    }
    client = RecordingClient(probes)
    output = tmp_path / "output_file-1" / "z_fixture.xlsx"
    prompts = RetryPromptAuthority(REPO)

    result = run(
        run_main_workflow(
            input_dir=input_dir,
            processed_dir=tmp_path / "processed",
            output_path=output,
            client=client,
            retry_prompts=prompts,
        )
    )

    assert result["success_count"] == 3
    assert output.name.startswith("z_")
    assert output.is_file()
    assert {row["original_filename"]: row["route_auto"] for row in result["records"]} == {
        "empty.jpg": "none",
        "multi.jpg": "multi",
        "one.jpg": "single",
    }
    assert all(row["labels"] == "" for row in result["records"])
    assert all(row["landmark"] != "MALICIOUS_PROVIDER_VALUE" for row in result["records"])
    assert all(row["route_auto"] != "MALICIOUS_PROVIDER_VALUE" for row in result["records"])
    assert all(
        row["detected_landmarks"] != "MALICIOUS_PROVIDER_VALUE"
        for row in result["records"]
    )
    assert all(row["asset_id"] != "MALICIOUS_PROVIDER_VALUE" for row in result["records"])
    assert all(row["ok?"] == "TRUE" for row in result["records"])
    assert all(row["status"] == "SUCCESS" for row in result["records"])
    assert all(call["image_attached"] for call in client.calls)
    probe_calls = [call for call in client.calls if call["stage"] == "probe"]
    gen_calls = [call for call in client.calls if call["stage"] == "gen"]
    assert len(probe_calls) == 3
    assert len(gen_calls) == 3
    assert {call["prompt_version"] for call in probe_calls} == {
        "gf1-retry-probe-v1.9"
    }
    gen_by_name = {call["image"].name: call for call in gen_calls}
    route_inputs = {
        "empty.jpg": ("none", []),
        "one.jpg": ("single", ["A"]),
        "multi.jpg": ("multi", ["A", "B"]),
    }
    for name, (route, landmarks) in route_inputs.items():
        values = {
            "threshold": "0.6",
            "landmark": landmarks[0] if landmarks else "",
            "landmarks": ";".join(landmarks),
            "labels": "",
            "hints": "",
            "place_full": "",
            "ok_flag": "FALSE",
            "title_existing": "",
            "include_en": "true",
            "location": "",
            "link_theme": "",
        }
        expected = prompts.render(route, values)
        call = gen_by_name[name]
        assert call["prompt_version"] == f"gf1-retry-{route}-v2.8"
        assert call["system_prompt"] == expected.system
        assert call["user_prompt"] == expected.user
        assert "gf1-main-v3.0" not in call["prompt_version"]
    assert len(list((tmp_path / "processed").glob("*.jpg"))) == 3

    workbook = load_workbook(output, data_only=False)
    sheet = workbook.active
    headers = [cell.value for cell in sheet[1]]
    assert headers == MAIN_COLUMNS
    assert sheet.freeze_panes == "A2"
    assert len(sheet.data_validations.dataValidation) >= 1
    workbook.close()


def test_main_bounded_concurrency_preserves_probe_then_gen_and_input_order(
    tmp_path: Path,
    make_image,
) -> None:
    input_dir = tmp_path / "pics_ready"
    for index in range(4):
        make_image(input_dir / f"asset-{index}.jpg", color=(20 + index, 40, 60))
    client = DelayedConcurrencyClient()
    output = tmp_path / "output_file-1" / "z_concurrent.xlsx"

    result = run(
        run_main_workflow(
            input_dir=input_dir,
            processed_dir=tmp_path / "processed",
            output_path=output,
            client=client,
            retry_prompts=RetryPromptAuthority(REPO),
            probe_concurrency=2,
            gen_concurrency=2,
        )
    )

    expected = [f"asset-{index}.jpg" for index in range(4)]
    assert client.maximum == {"probe": 2, "gen": 2}
    assert [record["original_filename"] for record in result["records"]] == expected
    assert result["concurrency_profile"] == {"probe": 2, "gen": 2}
    workbook = load_workbook(output, read_only=True, data_only=False)
    sheet = workbook.active
    headers = [cell.value for cell in sheet[1]]
    filename_column = headers.index("original_filename") + 1
    assert [sheet.cell(row=row, column=filename_column).value for row in range(2, 6)] == expected
    workbook.close()


@pytest.mark.parametrize(
    ("manual_landmark", "expected_route"),
    [("Manual A", "single"), ("Manual A；Manual B", "multi")],
)
def test_manual_retry_skips_probe_and_gen_cannot_override_route(
    tmp_path: Path,
    make_image,
    manual_landmark: str,
    expected_route: str,
) -> None:
    image_dir = tmp_path / "pics_ready"
    image = make_image(image_dir / "fixture.jpg")
    record = {name: "" for name in MAIN_COLUMNS}
    record.update(
        {
            "original_filename": image.name,
            "asset_id": sha256_file(image),
            "title": "old title",
            "caption": "old caption",
            "caption_en": "old English caption",
            "landmark": manual_landmark,
            "ok?": "FALSE",
            "status": "SUCCESS",
        }
    )
    source = write_main_workbook([record], tmp_path / "updated_input_file" / "review.xlsx")
    output = default_retry_output(source, tmp_path / "output_file-2")
    client = RecordingClient({"fixture": [{"name": "ignored", "confidence": 1.0}]})

    result = run(
        run_retry_workflow(
            source_workbook=source,
            image_dir=image_dir,
            processed_dir=tmp_path / "processed",
            output_path=output,
            client=client,
            prompts=RetryPromptAuthority(REPO),
        )
    )

    assert result["target_count"] == 1
    assert not any(call["stage"] == "probe" for call in client.calls)
    assert [call["stage"] for call in client.calls] == ["gen"]
    assert result["records"][0]["route_auto"] == expected_route
    assert result["records"][0]["landmark"] == manual_landmark.replace("；", ";")
    assert "MALICIOUS_PROVIDER_VALUE" not in result["records"][0].values()


def test_zero_target_retry_is_provider_zero_pass_through_and_preserves_excel(
    tmp_path: Path,
) -> None:
    source = _workbook_with_review_contract(
        tmp_path / "updated_input_file" / "reviewed.xlsx", target=False
    )
    output_dir = tmp_path / "output_file-2"

    exit_code = retry_main(
        [
            "--input-file",
            str(source),
            "--image-dir",
            str(tmp_path / "pics_ready"),
            "--processed-dir",
            str(tmp_path / "processed"),
            "--output-dir",
            str(output_dir),
            "--prompts-root",
            str(REPO),
        ]
    )

    outputs = list(output_dir.glob("b_*.xlsx"))
    assert exit_code == 0
    assert len(outputs) == 1
    assert "{" not in outputs[0].name and "}" not in outputs[0].name
    workbook = load_workbook(outputs[0], data_only=False)
    sheet = workbook.active
    headers = [cell.value for cell in sheet[1]]
    assert sheet.cell(row=2, column=headers.index("formula") + 1).value == "=1+1"
    assert sheet.freeze_panes == "C3"
    assert len(sheet.data_validations.dataValidation) == 1
    workbook.close()


def test_main_and_retry_refuse_existing_workbook_outputs_before_provider_calls(
    tmp_path: Path, make_image,
) -> None:
    input_dir = tmp_path / "pics_ready"
    image = make_image(input_dir / "fixture.jpg")
    main_output = tmp_path / "output_file-1" / "z_existing.xlsx"
    main_output.parent.mkdir(parents=True)
    main_output.write_bytes(b"do-not-overwrite-main")
    main_client = RecordingClient({"fixture": []})

    with pytest.raises(FileExistsError, match="already exists"):
        run(
            run_main_workflow(
                input_dir=input_dir,
                processed_dir=tmp_path / "processed",
                output_path=main_output,
                client=main_client,
                retry_prompts=RetryPromptAuthority(REPO),
            )
        )
    assert main_client.calls == []
    assert main_output.read_bytes() == b"do-not-overwrite-main"

    retry_source = _workbook_with_review_contract(
        tmp_path / "updated_input_file" / "reviewed.xlsx", target=True
    )
    retry_output = tmp_path / "output_file-2" / "b_existing.xlsx"
    retry_output.parent.mkdir(parents=True)
    retry_output.write_bytes(b"do-not-overwrite-retry")
    retry_client = RecordingClient()
    with pytest.raises(FileExistsError, match="already exists"):
        run(
            run_retry_workflow(
                source_workbook=retry_source,
                image_dir=input_dir,
                processed_dir=tmp_path / "processed",
                output_path=retry_output,
                client=retry_client,
                prompts=RetryPromptAuthority(REPO),
            )
        )
    assert retry_client.calls == []
    assert retry_output.read_bytes() == b"do-not-overwrite-retry"


def test_office_lock_files_are_ignored_and_final_workbooks_are_not_reselected(
    tmp_path: Path,
) -> None:
    review_dir = tmp_path / "updated_input_file"
    valid = _workbook_with_review_contract(review_dir / "review.xlsx", target=False)
    (review_dir / "~$review.xlsx").write_bytes(b"office-lock")
    assert find_review_workbook(review_dir) == valid

    output_file_3 = tmp_path / "output_file-3"
    output_file_3.mkdir()
    current = output_file_3 / "r_current.xlsx"
    final = output_file_3 / "r_final_current.xlsx"
    current.write_bytes(b"current")
    final.write_bytes(b"final")
    manager = FileManager(output_file_3=output_file_3)
    assert manager.find_latest_r_file() == current


def test_aud1_business_fixture_contract_is_13_of_13(tmp_path: Path) -> None:
    review_imports: set[str] = set()
    for name in ("img_desc_polish_review.py", "review_processor.py", "image_mover.py"):
        tree = ast.parse((REPO / name).read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                review_imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                review_imports.add(node.module)

    checks = {
        "probe_empty_none": route_from_landmarks([]) == "none",
        "probe_one_single": route_from_landmarks(["A"]) == "single",
        "probe_multiple_multi": route_from_landmarks(["A", "B"]) == "multi",
        "manual_single_skips_probe": decide_route(["A"], [])[2] is True,
        "manual_multi_skips_probe": decide_route(["A", "B"], [])[2] is True,
        "gen_image_contract": "image_path" in RecordingClient.generate.__annotations__,
        "gen_cannot_output_route_authority": all(
            field not in {"title", "caption", "caption_en"}
            for field in {"landmark", "detected_landmarks", "route_auto"}
        ),
        "probe_image_contract": "image_path" in RecordingClient.probe.__annotations__,
        "no_landmark_reaches_none_gen": decide_route([], [])[0] == "none",
        "retry_trigger_set": all(
            retry_trigger(row) is expected
            for row, expected in [
                ({"ok?": "FALSE"}, True),
                ({"ok?": "INCOMPLETE"}, True),
                ({"status": "FAILED"}, True),
                ({"ok?": "TRUE", "status": "SUCCESS"}, False),
            ]
        ),
        "zero_target_provider_zero": not retry_trigger(
            {"ok?": "TRUE", "status": "SUCCESS"}
        ),
        "polish_text_only_contract": "image_path" not in (
            __import__("inspect").signature(RecordingClient.polish).parameters
        ),
        "review_has_no_llm_import": not any(
            "llm" in name.casefold() for name in review_imports
        ),
    }

    assert len(checks) == 13
    assert all(checks.values()), checks
