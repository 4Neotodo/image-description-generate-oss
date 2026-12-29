"""Minimal GF1 main/retry business workflow with Provider-neutral clients."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from .gf1_prompts import RetryPromptAuthority
from .gf1_provider_compat import GF1Client


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
RETRY_OK_VALUES = frozenset({"FALSE", "INCOMPLETE"})
MAIN_COLUMNS = [
    "original_filename",
    "new_filename",
    "title",
    "caption",
    "caption_en",
    "landmark",
    "labels",
    "place_full",
    "ok?",
    "status",
    "error_msg",
    "detected_landmarks",
    "route_auto",
    "probe_err",
    "asset_id",
]
_LANDMARK_SPLIT = re.compile(r"[;；]+")
_BLANK_VALUES = frozenset(
    {"", "na", "n/a", "null", "none", "nan", "<na>", "<nan>", "-", "—", "无", "空", "未知"}
)


class GF1WorkflowError(RuntimeError):
    pass


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().casefold() in _BLANK_VALUES


def split_landmarks(value: Any) -> list[str]:
    if is_blank(value):
        return []
    output: list[str] = []
    seen: set[str] = set()
    for item in _LANDMARK_SPLIT.split(str(value)):
        cleaned = item.strip()
        if not cleaned or cleaned.casefold() in seen:
            continue
        seen.add(cleaned.casefold())
        output.append(cleaned)
    return output


def eligible_landmarks(
    detected: Iterable[Mapping[str, Any]], *, threshold: float = 0.6
) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for item in detected:
        name = str(item.get("name", "")).strip()
        confidence = item.get("confidence", 0)
        if (
            not name
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or float(confidence) < threshold
        ):
            continue
        if name.casefold() in seen:
            continue
        seen.add(name.casefold())
        output.append(name)
    return output


def route_from_landmarks(landmarks: Iterable[str]) -> str:
    cleaned = [str(value).strip() for value in landmarks if str(value).strip()]
    if not cleaned:
        return "none"
    return "single" if len(cleaned) == 1 else "multi"


def decide_route(
    manual_landmarks: Iterable[str],
    detected: Iterable[Mapping[str, Any]],
    *,
    threshold: float = 0.6,
) -> tuple[str, list[str], bool]:
    manual = [str(value).strip() for value in manual_landmarks if str(value).strip()]
    if manual:
        return route_from_landmarks(manual), manual, True
    selected = eligible_landmarks(detected, threshold=threshold)
    return route_from_landmarks(selected), selected, False


def retry_trigger(record: Mapping[str, Any]) -> bool:
    ok_value = str(record.get("ok?", "")).strip().upper()
    status = str(record.get("status", "")).strip().upper()
    return ok_value in RETRY_OK_VALUES or status == "FAILED"


def _prompt_values(
    route: str,
    landmarks: list[str],
    record: Mapping[str, Any],
) -> dict[str, str]:
    ok_value = str(record.get("ok?", "") or "TRUE").strip().upper()
    labels = "" if is_blank(record.get("labels")) else str(record.get("labels")).strip()
    title = "" if is_blank(record.get("title")) else str(record.get("title")).strip()
    place = "" if is_blank(record.get("place_full")) else str(record.get("place_full")).strip()
    first = landmarks[0] if landmarks else ""
    joined = ";".join(landmarks)
    return {
        "threshold": "0.6",
        "landmark": first,
        "landmarks": joined,
        "labels": labels,
        "hints": labels,
        "place_full": place,
        "ok_flag": ok_value,
        "title_existing": title,
        "include_en": "true",
        "location": place,
        "link_theme": "",
    }


def _main_generation_prompt_values(
    route: str,
    landmarks: list[str],
) -> dict[str, str]:
    """Render first-pass Gen as a full image generation, not a retry result."""

    return _prompt_values(
        route,
        landmarks,
        {
            "ok?": "FALSE",
            "title": "",
            "labels": "",
            "place_full": "",
        },
    )


def _new_filename(title: str, image_path: Path, *, now: datetime | None = None) -> str:
    # Keep the existing filename contract; this is not a global identity migration.
    from naming import make_new_name

    return make_new_name(title, image_path.read_bytes(), now or datetime.now())


def list_input_images(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(root)
    return sorted(
        (
            path
            for path in root.iterdir()
            if path.is_file()
            and path.suffix.casefold() in IMAGE_SUFFIXES
            and "___2048" not in path.name
        ),
        key=lambda item: item.name.casefold(),
    )


def _excel_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def write_main_workbook(records: list[Mapping[str, Any]], output_path: str | Path) -> Path:
    target = Path(output_path)
    if target.name.startswith("~$"):
        raise GF1WorkflowError("Office lock files cannot be business outputs")
    if target.exists():
        raise FileExistsError(f"main output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sheet1"
    sheet.append(MAIN_COLUMNS)
    for record in records:
        sheet.append([_excel_value(record.get(name, "")) for name in MAIN_COLUMNS])

    widths = {
        "original_filename": 24,
        "new_filename": 32,
        "title": 24,
        "caption": 56,
        "caption_en": 48,
        "landmark": 28,
        "labels": 24,
        "place_full": 24,
        "error_msg": 36,
        "detected_landmarks": 42,
        "probe_err": 36,
        "asset_id": 74,
    }
    alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
    for index, name in enumerate(MAIN_COLUMNS, start=1):
        sheet.column_dimensions[get_column_letter(index)].width = widths.get(name, 16)
    for row in sheet.iter_rows():
        for cell in row:
            cell.alignment = alignment
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    ok_column = get_column_letter(MAIN_COLUMNS.index("ok?") + 1)
    validation = DataValidation(
        type="list",
        formula1='"TRUE,FALSE,INCOMPLETE"',
        allow_blank=True,
    )
    sheet.add_data_validation(validation)
    validation.add(f"{ok_column}2:{ok_column}1048576")
    workbook.save(target)
    workbook.close()
    return target


def read_workbook_records(path: str | Path) -> tuple[list[str], list[dict[str, Any]]]:
    source = Path(path)
    if source.name.startswith("~$"):
        raise GF1WorkflowError("Office lock files are not business inputs")
    workbook = load_workbook(source, data_only=False)
    sheet = workbook.active
    headers = [str(cell.value).strip() if cell.value is not None else "" for cell in sheet[1]]
    if not headers or any(not value for value in headers):
        workbook.close()
        raise GF1WorkflowError("workbook header contains blank columns")
    records: list[dict[str, Any]] = []
    for values in sheet.iter_rows(min_row=2, values_only=True):
        records.append(dict(zip(headers, values, strict=False)))
    workbook.close()
    return headers, records


def copy_and_update_workbook(
    source_path: str | Path,
    output_path: str | Path,
    records: list[Mapping[str, Any]],
) -> Path:
    source = Path(source_path)
    target = Path(output_path)
    if source.name.startswith("~$") or target.name.startswith("~$"):
        raise GF1WorkflowError("Office lock files cannot be workflow inputs/outputs")
    if target.exists():
        raise FileExistsError(f"retry output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    workbook = load_workbook(target, data_only=False)
    sheet = workbook.active
    headers = [str(cell.value).strip() if cell.value is not None else "" for cell in sheet[1]]
    desired_columns = list(MAIN_COLUMNS)
    for name in desired_columns:
        if name not in headers:
            headers.append(name)
            sheet.cell(row=1, column=len(headers), value=name)
    column_map = {name: index + 1 for index, name in enumerate(headers)}

    row_map: dict[str, int] = {}
    asset_col = column_map.get("asset_id")
    original_col = column_map.get("original_filename")
    for row_number in range(2, sheet.max_row + 1):
        identity = ""
        if asset_col:
            identity = str(sheet.cell(row=row_number, column=asset_col).value or "").strip()
        if not identity and original_col:
            identity = "filename:" + str(
                sheet.cell(row=row_number, column=original_col).value or ""
            ).strip()
        if identity:
            if identity in row_map:
                workbook.close()
                raise GF1WorkflowError(f"duplicate workbook row identity: {identity}")
            row_map[identity] = row_number

    for fallback_index, record in enumerate(records, start=2):
        identity = str(record.get("asset_id", "") or "").strip()
        if not identity:
            identity = "filename:" + str(record.get("original_filename", "") or "").strip()
        row_number = row_map.get(identity, fallback_index)
        if row_number > sheet.max_row:
            continue
        for name, value in record.items():
            if name in column_map:
                sheet.cell(row=row_number, column=column_map[name], value=_excel_value(value))
    sheet.freeze_panes = sheet.freeze_panes or "A2"
    sheet.auto_filter.ref = sheet.dimensions
    workbook.save(target)
    workbook.close()
    return target


async def run_main_workflow(
    *,
    input_dir: str | Path,
    processed_dir: str | Path,
    output_path: str | Path,
    client: GF1Client,
    retry_prompts: RetryPromptAuthority,
    threshold: float = 0.6,
    probe_concurrency: int = 1,
    gen_concurrency: int = 1,
) -> dict[str, Any]:
    if probe_concurrency < 1 or gen_concurrency < 1:
        raise ValueError("Probe and Gen concurrency must be positive")
    if Path(output_path).exists():
        raise FileExistsError(f"main output already exists: {output_path}")
    output_root = Path(processed_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    input_images = list_input_images(input_dir)
    probe_semaphore = asyncio.Semaphore(probe_concurrency)
    gen_semaphore = asyncio.Semaphore(gen_concurrency)

    async def process_image(image_path: Path) -> dict[str, Any]:
        asset_id = sha256_file(image_path)
        record: dict[str, Any] = {
            name: "" for name in MAIN_COLUMNS
        }
        record.update(
            {
                "original_filename": image_path.name,
                "asset_id": asset_id,
                "labels": "",
                "place_full": "",
                "ok?": "TRUE",
                "status": "SUCCESS",
            }
        )
        try:
            probe_prompt = retry_prompts.render("probe", {"threshold": threshold})
            async with probe_semaphore:
                detected = await client.probe(
                    image_path,
                    system_prompt=probe_prompt.system,
                    user_prompt=probe_prompt.user,
                    prompt_version=probe_prompt.prompt_version,
                )
            route, landmarks, _manual = decide_route(
                [], detected, threshold=threshold
            )
            record["detected_landmarks"] = json.dumps(
                detected, ensure_ascii=False, sort_keys=True
            )
            record["route_auto"] = route
            record["landmark"] = ";".join(landmarks)
            prompt = retry_prompts.render(
                route,
                _main_generation_prompt_values(route, landmarks),
            )
            async with gen_semaphore:
                generated = await client.generate(
                    image_path,
                    system_prompt=prompt.system,
                    user_prompt=prompt.user,
                    prompt_version=prompt.prompt_version,
                )
            # Route, landmark, identity, and review fields are local authority.
            # Even an injected client may contribute writing fields only.
            for field in ("title", "caption", "caption_en"):
                record[field] = generated[field]
            new_filename = _new_filename(generated["title"], image_path)
            record["new_filename"] = new_filename
            image_output = output_root / new_filename
            if image_output.exists() and not image_output.is_file():
                raise FileExistsError(f"generated filename is not a file: {new_filename}")
            if image_output.is_file() and sha256_file(image_output) != asset_id:
                raise FileExistsError(
                    f"generated filename already contains different bytes: {new_filename}"
                )
            if not image_output.exists():
                shutil.copy2(image_path, image_output)
        except Exception as exc:
            record["status"] = "FAILED"
            record["ok?"] = "FALSE"
            message = f"{type(exc).__name__}: {exc}"
            if not record.get("detected_landmarks"):
                record["probe_err"] = message
            else:
                record["error_msg"] = message
        return record

    records = list(await asyncio.gather(*(process_image(path) for path in input_images)))
    workbook = write_main_workbook(records, output_path)
    return {
        "input_count": len(records),
        "success_count": sum(record["status"] == "SUCCESS" for record in records),
        "failed_count": sum(record["status"] == "FAILED" for record in records),
        "concurrency_profile": {
            "probe": probe_concurrency,
            "gen": gen_concurrency,
        },
        "output_workbook": str(workbook),
        "records": records,
    }


def find_review_workbook(updated_input_dir: str | Path) -> Path:
    root = Path(updated_input_dir)
    candidates = sorted(
        path
        for path in root.glob("*.xlsx")
        if path.is_file() and not path.name.startswith("~$")
    )
    if len(candidates) != 1:
        raise GF1WorkflowError(
            f"updated review directory must contain exactly one workbook; found {len(candidates)}"
        )
    return candidates[0]


def default_retry_output(source: Path, output_dir: str | Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(output_dir) / f"b_{source.stem}_{timestamp}.xlsx"


def _locate_retry_image(
    record: Mapping[str, Any], image_dir: Path, processed_dir: Path
) -> Path:
    names = [record.get("original_filename"), record.get("new_filename")]
    for root in (image_dir, processed_dir):
        for name in names:
            if is_blank(name):
                continue
            cleaned = str(name).strip()
            if Path(cleaned).name != cleaned:
                raise GF1WorkflowError("workbook image identity must be a plain filename")
            candidate = root / cleaned
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(str(record.get("original_filename", "")))


async def run_retry_workflow(
    *,
    source_workbook: str | Path,
    image_dir: str | Path,
    processed_dir: str | Path,
    output_path: str | Path,
    client: GF1Client,
    prompts: RetryPromptAuthority,
    threshold: float = 0.6,
    probe_concurrency: int = 1,
    gen_concurrency: int = 1,
) -> dict[str, Any]:
    if probe_concurrency < 1 or gen_concurrency < 1:
        raise ValueError("Probe and Gen concurrency must be positive")
    source = Path(source_workbook)
    if Path(output_path).exists():
        raise FileExistsError(f"retry output already exists: {output_path}")
    _headers, records = read_workbook_records(source)
    target_indices = [index for index, record in enumerate(records) if retry_trigger(record)]
    if not target_indices:
        workbook = copy_and_update_workbook(source, output_path, records)
        return {
            "row_count": len(records),
            "target_count": 0,
            "provider_calls": 0,
            "output_workbook": str(workbook),
            "records": records,
        }

    images = Path(image_dir)
    processed = Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)
    calls_before = len(getattr(client, "calls", []))
    probe_semaphore = asyncio.Semaphore(probe_concurrency)
    gen_semaphore = asyncio.Semaphore(gen_concurrency)

    async def process_target(index: int) -> tuple[int, dict[str, Any]]:
        record = dict(records[index])
        try:
            image_path = _locate_retry_image(record, images, processed)
            manual = split_landmarks(record.get("landmark"))
            detected: list[dict[str, Any]] = []
            if manual:
                route, landmarks, _manual = decide_route(
                    manual, [], threshold=threshold
                )
            else:
                probe_prompt = prompts.render("probe", {"threshold": threshold})
                async with probe_semaphore:
                    detected = await client.probe(
                        image_path,
                        system_prompt=probe_prompt.system,
                        user_prompt=probe_prompt.user,
                        prompt_version=probe_prompt.prompt_version,
                    )
                route, landmarks, _manual = decide_route(
                    [], detected, threshold=threshold
                )
                record["detected_landmarks"] = json.dumps(
                    detected, ensure_ascii=False, sort_keys=True
                )
            record["route_auto"] = route
            if manual:
                record["landmark"] = ";".join(landmarks)
            prompt = prompts.render(
                route,
                _prompt_values(route, landmarks, record),
            )
            async with gen_semaphore:
                generated = await client.generate(
                    image_path,
                    system_prompt=prompt.system,
                    user_prompt=prompt.user,
                    prompt_version=prompt.prompt_version,
                )
            ok_value = str(record.get("ok?", "")).strip().upper()
            if ok_value != "INCOMPLETE" or is_blank(record.get("title")):
                record["title"] = generated["title"]
            record["caption"] = generated["caption"]
            record["caption_en"] = generated["caption_en"]
            new_filename = _new_filename(str(record["title"]), image_path)
            record["new_filename"] = new_filename
            image_output = processed / new_filename
            image_asset_id = sha256_file(image_path)
            if image_output.exists() and not image_output.is_file():
                raise FileExistsError(f"retry filename is not a file: {new_filename}")
            if image_output.is_file() and sha256_file(image_output) != image_asset_id:
                raise FileExistsError(
                    f"retry filename already contains different bytes: {new_filename}"
                )
            if not image_output.exists():
                shutil.copy2(image_path, image_output)
            record["status"] = "SUCCESS_RETRY"
            record["error_msg"] = ""
        except Exception as exc:
            record["status"] = "FAILED"
            record["error_msg"] = f"{type(exc).__name__}: {exc}"
        return index, record

    completed = await asyncio.gather(*(process_target(index) for index in target_indices))
    for index, record in completed:
        records[index] = record
    workbook = copy_and_update_workbook(source, output_path, records)
    calls_after = len(getattr(client, "calls", []))
    return {
        "row_count": len(records),
        "target_count": len(target_indices),
        "provider_calls": max(0, calls_after - calls_before),
        "concurrency_profile": {
            "probe": probe_concurrency,
            "gen": gen_concurrency,
        },
        "output_workbook": str(workbook),
        "records": records,
    }


def run(coroutine: Any) -> Any:
    """Small sync entry helper used by the root command wrappers."""

    return asyncio.run(coroutine)
