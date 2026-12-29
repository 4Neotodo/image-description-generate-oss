"""Excel 审核视图、按 asset_id 导入与严格 resolved 导出。"""

from __future__ import annotations

import hashlib
import json
from copy import copy
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook

from .contracts import (
    ContractError,
    LANDMARK_DECISIONS,
    validate_resolved_record,
    validate_review_record,
)
from .state import StateError, StateStore

REVIEW_COLUMNS = [
    "asset_id",
    "aliases",
    "run_id",
    "original_filename",
    "new_filename",
    "title",
    "caption",
    "caption_en",
    "model_landmark_state",
    "model_landmark",
    "model_confidence",
    "model_confidence_raw",
    "model_abstain",
    "model_competing_candidates",
    "landmark",
    "labels",
    "place_full",
    "ok?",
    "status",
    "error_msg",
    "route",
    "confidence",
    "confidence_raw",
    "review_approved",
    "landmark_decision",
    "resolved_landmark",
    "override_title",
    "override_caption",
    "override_caption_en",
    "override_landmark",
    "review_notes",
]

OVERRIDE_FIELDS = {
    "override_title": "title",
    "override_caption": "caption",
    "override_caption_en": "caption_en",
}


class ReviewImportError(ValueError):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _completed_rows(store: StateStore, run_id: str) -> list[dict[str, Any]]:
    if store.get_run(run_id) is None:
        raise StateError(f"unknown run: {run_id}")
    return [row for row in store.asset_rows(run_id) if row["result"] is not None]


def export_review(store: StateStore, run_id: str, output_path: str | Path) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "review"
    sheet.append(REVIEW_COLUMNS)

    for row in sorted(_completed_rows(store, run_id), key=lambda item: item["asset_id"]):
        result = row["result"]
        values = {
            **result,
            "aliases": json.dumps(result["aliases"], ensure_ascii=False),
            "model_landmark_state": result.get("model_landmark_state", result.get("route", "")),
            "model_landmark": result.get("model_landmark", result.get("landmark", "")),
            "model_confidence": result.get("model_confidence", result.get("confidence", "")),
            "model_confidence_raw": result.get(
                "model_confidence_raw", result.get("confidence_raw")
            ),
            "model_abstain": result.get("model_abstain", result.get("abstain")),
            "model_competing_candidates": json.dumps(
                result.get("model_competing_candidates", result.get("competing_candidates", [])),
                ensure_ascii=False,
            ),
            "review_approved": "",
            "landmark_decision": "",
            "resolved_landmark": "",
            "override_title": "",
            "override_caption": "",
            "override_caption_en": "",
            "override_landmark": "",
            "review_notes": "",
        }
        sheet.append([values.get(column, "") for column in REVIEW_COLUMNS])

    sheet.freeze_panes = "A2"
    for cell in sheet[1]:
        font = copy(cell.font)
        font.bold = True
        cell.font = font
    workbook.save(destination)
    workbook.close()
    return destination


def _parse_approved(value: Any) -> bool:
    if value is None or str(value).strip() == "":
        return False
    normalized = str(value).strip().upper()
    if normalized in {"TRUE", "YES", "Y", "1"}:
        return True
    if normalized in {"FALSE", "NO", "N", "0"}:
        return False
    raise ReviewImportError(f"invalid review_approved value: {value}")


def _cell_text(values: tuple[Any, ...], positions: dict[str, int], column: str) -> str:
    if column not in positions:
        return ""
    value = values[positions[column]]
    return "" if value is None else str(value).strip()


def import_review(
    store: StateStore,
    run_id: str,
    input_path: str | Path,
) -> dict[str, Any]:
    source = Path(input_path)
    rows = _completed_rows(store, run_id)
    expected = {row["asset_id"]: row for row in rows}
    raw_bytes = source.read_bytes()
    review_file_name = source.name
    review_file_sha256 = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
    imported_at = _utc_now()

    workbook = load_workbook(BytesIO(raw_bytes), read_only=True, data_only=True)
    sheet = workbook.active
    headers = [str(cell.value).strip() if cell.value is not None else "" for cell in sheet[1]]
    if len(headers) != len(set(headers)):
        workbook.close()
        raise ReviewImportError("duplicate header names")
    required = {
        "asset_id",
        "review_approved",
        "landmark_decision",
        "resolved_landmark",
    }
    if not required.issubset(headers):
        workbook.close()
        raise ReviewImportError("review workbook is missing required columns")
    positions = {name: index for index, name in enumerate(headers)}

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        for values in sheet.iter_rows(min_row=2, values_only=True):
            asset_id = _cell_text(values, positions, "asset_id")
            if not asset_id:
                if any(value is not None and str(value).strip() for value in values):
                    raise ReviewImportError("non-empty review row is missing asset_id")
                continue
            if asset_id in seen:
                raise ReviewImportError(f"duplicate asset_id: {asset_id}")
            if asset_id not in expected:
                raise ReviewImportError(f"unknown asset_id: {asset_id}")
            seen.add(asset_id)

            overrides: dict[str, str] = {}
            for column, target in OVERRIDE_FIELDS.items():
                text = _cell_text(values, positions, column)
                if text:
                    overrides[target] = text
            approved = _parse_approved(values[positions["review_approved"]])
            decision = _cell_text(values, positions, "landmark_decision").lower()
            if decision and decision not in LANDMARK_DECISIONS:
                raise ReviewImportError(f"invalid landmark_decision: {decision}")
            resolved_landmark = _cell_text(values, positions, "resolved_landmark")
            legacy_override_landmark = _cell_text(
                values, positions, "override_landmark"
            )
            if (
                resolved_landmark
                and legacy_override_landmark
                and resolved_landmark != legacy_override_landmark
            ):
                raise ReviewImportError(
                    "resolved_landmark conflicts with legacy override_landmark"
                )
            if not resolved_landmark:
                resolved_landmark = legacy_override_landmark
            record = {
                "asset_id": asset_id,
                "review_approved": approved,
                "overrides": overrides,
                "notes": _cell_text(values, positions, "review_notes"),
                "landmark_decision": decision,
                "resolved_landmark": resolved_landmark,
                "review_file_name": review_file_name,
                "review_file_sha256": review_file_sha256,
                "review_imported_at": imported_at,
            }
            result = expected[asset_id]["result"]
            model_landmark = result.get("model_landmark", result.get("landmark", ""))
            try:
                validate_review_record(record, model_landmark=model_landmark)
            except ContractError as exc:
                raise ReviewImportError(
                    f"invalid review record for {asset_id}: {exc}"
                ) from exc
            records.append(record)
    finally:
        workbook.close()

    for record in records:
        store.save_review(
            run_id=run_id,
            asset_id=record["asset_id"],
            approved=record["review_approved"],
            overrides=record["overrides"],
            notes=record["notes"],
            landmark_decision=record["landmark_decision"],
            resolved_landmark=record["resolved_landmark"],
            review_file_name=record["review_file_name"],
            review_file_sha256=record["review_file_sha256"],
            imported_at=record["review_imported_at"],
        )
    return {
        "imported": len(records),
        "approved": sum(1 for record in records if record["review_approved"]),
        "missing": len(set(expected) - seen),
        "review_file_name": review_file_name,
        "review_file_sha256": review_file_sha256,
    }


def _resolved_record(result: dict[str, Any], review: dict[str, Any]) -> dict[str, Any]:
    title_fields = {field: result[field] for field in ("title", "caption", "caption_en")}
    sources = {field: "model" for field in title_fields}
    for field, value in review["overrides"].items():
        if field in title_fields and value:
            title_fields[field] = value
            sources[field] = "human"

    decision = review["landmark_decision"]
    model_landmark = result.get("model_landmark", result.get("landmark", ""))
    if decision == "accept":
        resolved_landmark = model_landmark
        landmark_source = "human_accept_model"
    elif decision == "replace":
        resolved_landmark = review["resolved_landmark"]
        landmark_source = "human"
    else:
        resolved_landmark = ""
        landmark_source = "human_decision"

    model_state = result.get("model_landmark_state", result["route"])
    model_confidence = result.get("model_confidence", result["confidence"])
    model_confidence_raw = result.get("model_confidence_raw", result["confidence_raw"])
    model_abstain = result.get("model_abstain", result["abstain"])
    model_competing = result.get(
        "model_competing_candidates", result["competing_candidates"]
    )
    return {
        "contract_version": result["contract_version"],
        "asset_id": result["asset_id"],
        "original_filename": result["original_filename"],
        "aliases": result["aliases"],
        "new_filename": result["new_filename"],
        **title_fields,
        "landmark": resolved_landmark,
        "labels": result["labels"],
        "place_full": result["place_full"],
        "ok?": "TRUE",
        "status": "RESOLVED",
        "error_msg": "",
        "route": model_state,
        "confidence": model_confidence,
        "confidence_raw": model_confidence_raw,
        "visual_evidence": result["visual_evidence"],
        "competing_candidates": model_competing,
        "abstain": model_abstain,
        "run_id": result["run_id"],
        "mode": result["mode"],
        "prompt_version": result["prompt_version"],
        "model_landmark_state": model_state,
        "model_landmark": model_landmark,
        "model_confidence": model_confidence,
        "model_confidence_raw": model_confidence_raw,
        "model_abstain": model_abstain,
        "model_competing_candidates": model_competing,
        "review_approved": True,
        "landmark_decision": decision,
        "resolved_landmark": resolved_landmark,
        "field_sources": {
            **sources,
            "resolved_landmark": landmark_source,
        },
        "review_notes": review["notes"],
        "review_file_name": review["review_file_name"],
        "review_file_sha256": review["review_file_sha256"],
        "review_imported_at": review["imported_at"],
        "request_identity": result["request_identity"],
        "response_evidence": result["response_evidence"],
    }


def reconcile(
    store: StateStore,
    run_id: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    reviews = store.reviews(run_id)
    resolved: list[dict[str, Any]] = []

    for row in sorted(_completed_rows(store, run_id), key=lambda item: item["asset_id"]):
        review = reviews.get(row["asset_id"])
        if not review or not review["approved"]:
            continue
        record = _resolved_record(dict(row["result"]), review)
        try:
            resolved.append(validate_resolved_record(record))
        except (ContractError, KeyError) as exc:
            raise ReviewImportError(
                f"resolved validation failed for {row['asset_id']}: {exc}"
            ) from exc

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    jsonl_path = destination / "resolved.jsonl"
    content = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for item in resolved
    )
    content_bytes = content.encode("utf-8")
    jsonl_path.write_bytes(content_bytes)
    digest = hashlib.sha256(content_bytes).hexdigest()
    (destination / "resolved.sha256").write_text(
        f"{digest}  resolved.jsonl\n", encoding="utf-8"
    )

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "resolved"
    excel_columns = [
        "asset_id",
        "original_filename",
        "new_filename",
        "title",
        "caption",
        "caption_en",
        "landmark",
        "resolved_landmark",
        "landmark_decision",
        "labels",
        "place_full",
        "ok?",
        "status",
        "error_msg",
        "run_id",
        "mode",
        "route",
        "confidence",
        "model_landmark_state",
        "model_landmark",
        "model_confidence",
    ]
    sheet.append(excel_columns)
    for item in resolved:
        sheet.append([item.get(column, "") for column in excel_columns])
    workbook.save(destination / "resolved.xlsx")
    workbook.close()

    return {
        "run_id": run_id,
        "resolved_count": len(resolved),
        "resolved_jsonl": str(jsonl_path),
        "resolved_xlsx": str(destination / "resolved.xlsx"),
        "sha256": digest,
    }
