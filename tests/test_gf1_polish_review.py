from __future__ import annotations

import ast
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook, load_workbook
from openpyxl.worksheet.datavalidation import DataValidation

from file_manager import FileManager
from image_handler import ImageHandler
from image_mover import ImageMover
from img_desc_polish import main as polish_main
from img_desc_polish_review import main as review_main
from imgdesc.gf1_workflow import sha256_file
from prompt_loader import PromptLoader
from review_processor import ReviewProcessor


REPO = Path(__file__).resolve().parents[1]


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _review_workbook(path: Path, rows: list[dict[str, Any]]) -> Path:
    headers = [
        "original_filename",
        "new_filename",
        "asset_id",
        "title",
        "caption",
        "caption_en",
        "r_title",
        "r_caption",
        "r_caption_en",
        "r_YN_title",
        "r_YN_caption",
        "polish_prompt",
        "polish_error",
        "formula",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(headers)
    for row in rows:
        sheet.append([row.get(name, "") for name in headers])
    sheet.freeze_panes = "C3"
    validation = DataValidation(type="list", formula1='"YES,NO"', allow_blank=False)
    sheet.add_data_validation(validation)
    validation.add("J2:K100")
    workbook.save(path)
    workbook.close()
    return path


def test_nine_polish_prompts_are_enumerable_and_multi_template_is_safe() -> None:
    loader = PromptLoader(str(REPO / "polish_prompts"))

    assert len(loader.get_available_prompts()) == 9
    assert len(loader.get_available_prompts("single")) == 3
    assert len(loader.get_available_prompts("multi")) == 3
    assert len(loader.get_available_prompts("none")) == 3

    prompt = loader.load_prompt_by_route("multi", "M-1-标准多样性版")
    _system, user = loader.get_prompt_text(prompt)
    rendered = loader.format_user_prompt(
        user,
        "Fixture title",
        "Fixture Chinese caption",
        "Fixture English caption",
    )
    assert "{title}" not in rendered
    assert "{caption}" not in rendered
    assert "{caption_en}" not in rendered
    assert '{{"title"' not in rendered
    assert '{\n  "title"' in rendered


def test_polish_dry_run_is_true_zero_write(tmp_path: Path) -> None:
    source = _review_workbook(
        tmp_path / "output_file-2" / "b_fixture.xlsx",
        [
            {
                "original_filename": "fixture.jpg",
                "new_filename": "fixture.jpg",
                "asset_id": "sha256:" + "a" * 64,
                "title": "Original title",
                "caption": "Original caption",
                "caption_en": "Original English caption",
                "polish_prompt": "N-1-标准多样性版",
                "formula": "=1+1",
            }
        ],
    )
    before = _tree_hashes(tmp_path)
    output = tmp_path / "output_file-3" / "r_fixture.xlsx"

    exit_code = polish_main(
        [
            "--input-file",
            str(source),
            "--output-file",
            str(output),
            "--output-file-2",
            str(tmp_path / "output_file-2"),
            "--output-file-3",
            str(tmp_path / "output-file-3"),
            "--temp-dir",
            str(tmp_path / "r_processed"),
            "--prompts-dir",
            str(REPO / "polish_prompts"),
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert _tree_hashes(tmp_path) == before
    assert not output.exists()
    assert not (tmp_path / "r_processed").exists()


def test_polish_workspace_marker_is_ignored_and_preserved(tmp_path: Path) -> None:
    source = _review_workbook(
        tmp_path / "output_file-2" / "b_fixture.xlsx",
        [],
    )
    staged = tmp_path / "r_processed"
    staged.mkdir()
    marker = staged / ".gitkeep"
    marker.write_text("# workspace marker\n", encoding="utf-8")
    output = tmp_path / "output_file-3" / "r_fixture.xlsx"

    manager = FileManager(r_processed=staged)
    assert manager.prepare_polish_environment(
        input_file=source,
        output_file=output,
        dry_run=True,
    ) == (source, output)

    business_file = staged / "staged.jpg"
    business_file.write_bytes(b"fixture")
    mover = ImageMover(temp_dir=staged)
    assert mover.get_temp_directory_status()["file_count"] == 1
    assert mover.cleanup_temp_directory() == (True, "")
    assert marker.read_text(encoding="utf-8") == "# workspace marker\n"
    assert not business_file.exists()
    assert mover.get_temp_directory_status()["file_count"] == 0


def test_polish_and_review_refuse_existing_outputs_without_writing(tmp_path: Path) -> None:
    source = _review_workbook(
        tmp_path / "output_file-2" / "b_fixture.xlsx",
        [
            {
                "title": "Original title",
                "caption": "Original caption",
                "caption_en": "Original English caption",
                "polish_prompt": "none",
                "r_title": "Original title",
                "r_caption": "Original caption",
                "r_caption_en": "Original English caption",
                "r_YN_title": "NO",
                "r_YN_caption": "NO",
            }
        ],
    )
    polish_output = tmp_path / "output_file-3" / "r_existing.xlsx"
    polish_output.parent.mkdir(parents=True)
    polish_output.write_bytes(b"do-not-overwrite-polish")
    review_output = tmp_path / "output_file-3" / "r_final_existing.xlsx"
    review_output.write_bytes(b"do-not-overwrite-review")
    before = _tree_hashes(tmp_path)

    with pytest.raises(FileExistsError, match="already exists"):
        polish_main(
            [
                "--input-file",
                str(source),
                "--output-file",
                str(polish_output),
                "--prompts-dir",
                str(REPO / "polish_prompts"),
                "--dry-run",
            ]
        )
    with pytest.raises(SystemExit, match="already exists"):
        review_main(
            [
                "--input-file",
                str(source),
                "--output-file",
                str(review_output),
                "--dry-run",
            ]
        )

    assert _tree_hashes(tmp_path) == before


def test_image_staging_preserves_sha256_and_only_writes_fixture_directory(
    tmp_path: Path, make_image,
) -> None:
    processed = tmp_path / "processed"
    source = make_image(processed / "source.jpg")
    record = {
        "new_filename": source.name,
        "asset_id": sha256_file(source),
        "r_title": "Polished fixture title",
    }
    handler = ImageHandler(processed, tmp_path / "r_processed")

    result = handler.stage_record(record)

    staged = Path(result["target"])
    assert staged.is_file()
    assert sha256_file(staged) == sha256_file(source)
    assert staged.parent == tmp_path / "r_processed"


def test_review_dry_run_zero_write_then_authorized_fixture_write_preserves_excel(
    tmp_path: Path, make_image,
) -> None:
    processed = tmp_path / "processed"
    staged = tmp_path / "r_processed"
    first = make_image(processed / "first.jpg", color=(10, 20, 30))
    second = make_image(processed / "second.jpg", color=(40, 50, 60))
    first_asset_id = sha256_file(first)
    staged.mkdir(parents=True)
    shutil.copy2(first, staged / "polished-first.jpg")
    source = _review_workbook(
        tmp_path / "output_file-3" / "r_fixture.xlsx",
        [
            {
                "original_filename": "first.jpg",
                "new_filename": "first.jpg",
                "asset_id": first_asset_id,
                "title": "Original title one",
                "caption": "Original caption one",
                "caption_en": "Original English one",
                "r_title": "Polished title one",
                "r_caption": "Polished caption one",
                "r_caption_en": "Polished English one",
                "r_YN_title": "YES",
                "r_YN_caption": "NO",
                "polish_prompt": "S-1-标准多样性版",
                "formula": "=1+1",
            },
            {
                "original_filename": "second.jpg",
                "new_filename": "second.jpg",
                "asset_id": sha256_file(second),
                "title": "Original title two",
                "caption": "Original caption two",
                "caption_en": "Original English two",
                "r_title": "Polished title two",
                "r_caption": "Polished caption two",
                "r_caption_en": "Polished English two",
                "r_YN_title": "NO",
                "r_YN_caption": "YES",
                "polish_prompt": "N-1-标准多样性版",
                "formula": "=2+2",
            },
        ],
    )
    output = source.with_name("r_final_fixture.xlsx")
    journal = tmp_path / "journal" / "image-moves.jsonl"
    before = _tree_hashes(tmp_path)

    dry_exit = review_main(
        [
            "--input-file",
            str(source),
            "--output-file",
            str(output),
            "--processed-dir",
            str(processed),
            "--temp-dir",
            str(staged),
            "--journal",
            str(journal),
            "--dry-run",
        ]
    )

    assert dry_exit == 0
    assert _tree_hashes(tmp_path) == before
    assert not output.exists()
    assert not journal.exists()

    normal_exit = review_main(
        [
            "--input-file",
            str(source),
            "--output-file",
            str(output),
            "--processed-dir",
            str(processed),
            "--temp-dir",
            str(staged),
            "--journal",
            str(journal),
            "--authorize-production-write",
        ]
    )

    assert normal_exit == 0
    assert output.is_file()
    assert journal.is_file()
    assert len(journal.read_text(encoding="utf-8").splitlines()) == 1
    placed = processed / "polished-first.jpg"
    assert placed.is_file()
    assert sha256_file(placed) == first_asset_id
    assert not first.exists()
    assert second.exists()

    workbook = load_workbook(output, data_only=False)
    sheet = workbook.active
    headers = [cell.value for cell in sheet[1]]
    values = {
        name: [sheet.cell(row=row, column=index + 1).value for row in (2, 3)]
        for index, name in enumerate(headers)
    }
    assert values["title"] == ["Polished title one", "Original title two"]
    assert values["caption"] == ["Original caption one", "Polished caption two"]
    assert values["caption_en"] == ["Original English one", "Polished English two"]
    assert values["new_filename"] == ["polished-first.jpg", "second.jpg"]
    assert values["formula"] == ["=1+1", "=2+2"]
    assert sheet.freeze_panes == "C3"
    assert len(sheet.data_validations.dataValidation) == 1
    workbook.close()


def test_review_choices_fail_closed() -> None:
    base = {
        "title": "Title",
        "caption": "Caption",
        "caption_en": "English",
        "r_title": "Polished title",
        "r_caption": "Polished caption",
        "r_caption_en": "Polished English",
        "r_YN_title": "",
        "r_YN_caption": "YES",
    }

    try:
        ReviewProcessor().process_records([base])
    except ValueError as exc:
        assert "YES or NO" in str(exc)
    else:
        raise AssertionError("blank review choice did not fail closed")


def test_review_and_gf1_entrypoints_have_no_forbidden_production_imports() -> None:
    files = [
        REPO / "img_desc_main.py",
        REPO / "img_desc_retry.py",
        REPO / "img_desc_polish.py",
        REPO / "img_desc_polish_review.py",
        REPO / "manage.py",
        REPO / "polish_processor.py",
        REPO / "review_processor.py",
        REPO / "image_mover.py",
        *sorted((REPO / "imgdesc").glob("gf1_*.py")),
    ]
    imports: dict[str, set[str]] = {}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
        imports[path.name] = names

    flattened = set().union(*imports.values())
    assert "config" not in flattened
    assert "llm_client" not in flattened
    assert "vision_async" not in flattened
    assert "google.cloud.vision" not in flattened
    review_imports = imports["img_desc_polish_review.py"] | imports["review_processor.py"] | imports["image_mover.py"]
    assert not any("llm" in name.casefold() for name in review_imports)


def test_command_help_surfaces_are_available_without_secret_or_business_reads() -> None:
    environment = os.environ.copy()
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for script in (
        "img_desc_main.py",
        "img_desc_retry.py",
        "img_desc_polish.py",
        "img_desc_polish_review.py",
        "manage.py",
    ):
        result = subprocess.run(
            [sys.executable, str(REPO / script), "--help"],
            cwd=REPO,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            check=False,
        )
        assert result.returncode == 0, (script, result.stderr)
        assert "usage:" in result.stdout.casefold()
