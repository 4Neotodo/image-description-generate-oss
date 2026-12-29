from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from openpyxl import load_workbook

from imgdesc.manifest import inventory
from imgdesc.pipeline import PipelineRunner, RunOptions
from imgdesc.providers import MockVisionProvider
from imgdesc.review_io import ReviewImportError, export_review, import_review, reconcile
from imgdesc.state import StateStore


def _complete_run(
    tmp_path, make_image, final_payload, count=3, *, landmark_state="identified"
):
    root = tmp_path / "input"
    for index in range(count):
        make_image(
            root / f"image-{index}.jpg",
            color=((index * 67) % 256, (index * 109 + 13) % 256, (index * 47 + 83) % 256),
        )
    manifest = inventory(root)

    def factory(request):
        confidence = "high" if landmark_state == "identified" else "low"
        return final_payload(
            title=f"标题-{request.asset_id[-8:]}",
            state=landmark_state,
            confidence=confidence,
        )

    state_path = tmp_path / "state.sqlite3"
    with StateStore(state_path) as store:
        summary = asyncio.run(
            PipelineRunner(
                MockVisionProvider(factory), RunOptions(processed_dir=tmp_path / "processed")
            ).run(manifest, store)
        )
    return state_path, summary["run_id"]


def _headers(sheet):
    return {cell.value: cell.column for cell in sheet[1]}


def test_review_reorder_and_deleted_rows_are_identity_safe(
    tmp_path, make_image, final_payload
):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=3)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)

    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    rows = [list(row) for row in sheet.iter_rows(min_row=2, values_only=True)]
    sheet.delete_rows(2, sheet.max_row - 1)
    for row in reversed(rows[:2]):
        sheet.append(row)
    sheet.cell(2, headers["review_approved"], "TRUE")
    sheet.cell(2, headers["override_title"], "人工标题")
    sheet.cell(2, headers["landmark_decision"], "accept")
    sheet.cell(2, headers["resolved_landmark"], "测试地标")
    sheet.cell(3, headers["review_approved"], "FALSE")
    workbook.save(review_path)
    workbook.close()

    with StateStore(state_path) as state:
        imported = import_review(state, run_id, review_path)
        review_columns = {
            row[1] for row in state.connection.execute("PRAGMA table_info(reviews)").fetchall()
        }
        saved_reviews = state.reviews(run_id)
        resolved = reconcile(state, run_id, tmp_path / "resolved")
    assert "source_file" not in review_columns
    assert all(review["review_file_name"] == "review.xlsx" for review in saved_reviews.values())
    assert all(
        review["review_file_sha256"] == imported["review_file_sha256"]
        for review in saved_reviews.values()
    )
    assert imported["imported"] == 2
    assert imported["approved"] == 1
    assert imported["missing"] == 1
    assert imported["review_file_name"] == "review.xlsx"
    assert imported["review_file_sha256"] == (
        "sha256:" + hashlib.sha256(review_path.read_bytes()).hexdigest()
    )
    assert resolved["resolved_count"] == 1

    records = [
        json.loads(line)
        for line in Path(resolved["resolved_jsonl"]).read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["title"] == "人工标题"
    assert records[0]["field_sources"]["title"] == "human"
    assert records[0]["field_sources"]["caption"] == "model"
    assert records[0]["status"] == "RESOLVED"
    assert records[0]["review_approved"] is True
    assert records[0]["landmark_decision"] == "accept"
    assert records[0]["resolved_landmark"] == "测试地标"
    assert records[0]["field_sources"]["resolved_landmark"] == "human_accept_model"
    assert records[0]["review_file_name"] == "review.xlsx"
    assert "review_source" not in records[0]
    assert str(review_path.resolve()) not in json.dumps(records[0], ensure_ascii=False)
    content = Path(resolved["resolved_jsonl"]).read_bytes()
    assert hashlib.sha256(content).hexdigest() == resolved["sha256"]


def test_duplicate_asset_id_is_rejected_without_partial_import(
    tmp_path, make_image, final_payload
):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=1)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    sheet.append([cell.value for cell in sheet[2]])
    workbook.save(review_path)
    workbook.close()
    with StateStore(state_path) as state:
        with pytest.raises(ReviewImportError, match="duplicate asset_id"):
            import_review(state, run_id, review_path)
        assert state.reviews(run_id) == {}


def test_unknown_asset_id_is_rejected(tmp_path, make_image, final_payload):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=1)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    sheet.cell(2, headers["asset_id"], "sha256:" + "0" * 64)
    workbook.save(review_path)
    workbook.close()
    with StateStore(state_path) as state:
        with pytest.raises(ReviewImportError, match="unknown asset_id"):
            import_review(state, run_id, review_path)


def test_unapproved_rows_never_enter_resolved(tmp_path, make_image, final_payload):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=2)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    for row_index in range(2, sheet.max_row + 1):
        sheet.cell(row_index, headers["review_approved"], "FALSE")
    workbook.save(review_path)
    workbook.close()
    with StateStore(state_path) as state:
        import_review(state, run_id, review_path)
        result = reconcile(state, run_id, tmp_path / "resolved")
    assert result["resolved_count"] == 0
    assert Path(result["resolved_jsonl"]).read_text(encoding="utf-8") == ""


def test_invalid_approval_value_fails_closed(tmp_path, make_image, final_payload):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=1)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    sheet.cell(2, headers["review_approved"], "MAYBE")
    workbook.save(review_path)
    workbook.close()
    with StateStore(state_path) as state:
        with pytest.raises(ReviewImportError, match="invalid review_approved"):
            import_review(state, run_id, review_path)


@pytest.mark.parametrize(
    "decision,resolved_landmark,expected,source",
    [
        ("accept", "测试地标", "测试地标", "human_accept_model"),
        ("replace", "人工新地标", "人工新地标", "human"),
        ("remove", "", "", "human_decision"),
    ],
)
def test_identified_landmark_requires_explicit_human_resolution(
    tmp_path,
    make_image,
    final_payload,
    decision,
    resolved_landmark,
    expected,
    source,
):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=1)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    sheet.cell(2, headers["review_approved"], "TRUE")
    sheet.cell(2, headers["landmark_decision"], decision)
    target_column = "override_landmark" if decision == "replace" else "resolved_landmark"
    sheet.cell(2, headers[target_column], resolved_landmark)
    workbook.save(review_path)
    workbook.close()

    with StateStore(state_path) as state:
        import_review(state, run_id, review_path)
        result = reconcile(state, run_id, tmp_path / f"resolved-{decision}")
    record = json.loads(Path(result["resolved_jsonl"]).read_text(encoding="utf-8"))
    assert record["model_landmark"] == "测试地标"
    assert record["landmark_decision"] == decision
    assert record["resolved_landmark"] == expected
    assert record["landmark"] == expected
    assert record["field_sources"]["resolved_landmark"] == source


def test_no_model_landmark_uses_not_applicable_decision(
    tmp_path, make_image, final_payload
):
    state_path, run_id = _complete_run(
        tmp_path, make_image, final_payload, count=1, landmark_state="none"
    )
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    sheet.cell(2, headers["review_approved"], "TRUE")
    sheet.cell(2, headers["landmark_decision"], "not_applicable")
    workbook.save(review_path)
    workbook.close()
    with StateStore(state_path) as state:
        import_review(state, run_id, review_path)
        result = reconcile(state, run_id, tmp_path / "resolved")
    record = json.loads(Path(result["resolved_jsonl"]).read_text(encoding="utf-8"))
    assert record["model_landmark"] == ""
    assert record["resolved_landmark"] == ""
    assert record["landmark_decision"] == "not_applicable"


@pytest.mark.parametrize(
    "decision,resolved_landmark,error",
    [
        ("", "", "explicit landmark_decision"),
        ("accept", "其他地标", "exact model landmark"),
        ("replace", "", "non-empty resolved_landmark"),
        ("remove", "仍有地标", "empty resolution"),
        ("not_applicable", "", "no model or resolved landmark"),
    ],
)
def test_invalid_landmark_decisions_fail_before_partial_import(
    tmp_path, make_image, final_payload, decision, resolved_landmark, error
):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=1)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    sheet.cell(2, headers["review_approved"], "TRUE")
    sheet.cell(2, headers["landmark_decision"], decision)
    sheet.cell(2, headers["resolved_landmark"], resolved_landmark)
    workbook.save(review_path)
    workbook.close()
    with StateStore(state_path) as state:
        with pytest.raises(ReviewImportError, match=error):
            import_review(state, run_id, review_path)
        assert state.reviews(run_id) == {}


def test_override_is_revalidated_against_tracked_resolved_schema(
    tmp_path, make_image, final_payload
):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=1)
    with StateStore(state_path) as state:
        asset_id = state.asset_rows(run_id)[0]["asset_id"]
        state.save_review(
            run_id=run_id,
            asset_id=asset_id,
            approved=True,
            overrides={"title": "超" * 31},
            notes="bypassed import to prove reconcile revalidation",
            landmark_decision="accept",
            resolved_landmark="测试地标",
            review_file_name="review.xlsx",
            review_file_sha256="sha256:" + "b" * 64,
            imported_at="2026-08-05T00:00:00+00:00",
        )
        output = tmp_path / "must-not-exist"
        with pytest.raises(ReviewImportError, match="tracked maximum"):
            reconcile(state, run_id, output)
    assert not output.exists()


def test_nonempty_row_without_asset_id_fails_closed(
    tmp_path, make_image, final_payload
):
    state_path, run_id = _complete_run(tmp_path, make_image, final_payload, count=1)
    review_path = tmp_path / "review.xlsx"
    with StateStore(state_path) as state:
        export_review(state, run_id, review_path)
    workbook = load_workbook(review_path)
    sheet = workbook.active
    headers = _headers(sheet)
    sheet.cell(2, headers["asset_id"], "")
    sheet.cell(2, headers["review_notes"], "non-empty row")
    workbook.save(review_path)
    workbook.close()
    with StateStore(state_path) as state:
        with pytest.raises(ReviewImportError, match="missing asset_id"):
            import_review(state, run_id, review_path)
        assert state.reviews(run_id) == {}
