"""Format-preserving Excel helpers for GF1 polish and review."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


POLISH_COLUMNS = [
    "r_title",
    "r_caption",
    "r_YN_title",
    "r_YN_caption",
    "polish_prompt",
    "r_caption_en",
    "polish_error",
]


class ExcelPolishProcessor:
    def __init__(self, prompts_dir: str = "polish_prompts") -> None:
        from prompt_loader import PromptLoader

        self.prompt_loader = PromptLoader(prompts_dir)

    @staticmethod
    def _check_lock(path: Path) -> None:
        if path.name.startswith("~$"):
            raise PermissionError("Office lock file cannot be used as business data")
        lock = path.with_name("~$" + path.name)
        if lock.exists():
            raise PermissionError(f"Excel lock file exists: {lock}")

    @staticmethod
    def _headers(sheet: Any) -> list[str]:
        return [str(cell.value).strip() if cell.value is not None else "" for cell in sheet[1]]

    def prepare_new_polish_file(self, file_path: str | Path) -> Path:
        path = Path(file_path)
        self._check_lock(path)
        workbook = load_workbook(path, data_only=False)
        sheet = workbook.active
        headers = self._headers(sheet)
        for column in POLISH_COLUMNS:
            if column not in headers:
                headers.append(column)
                index = len(headers)
                sheet.cell(row=1, column=index, value=column)
                sheet.column_dimensions[get_column_letter(index)].width = 36 if "caption" in column else 22
        column_map = {name: index + 1 for index, name in enumerate(headers)}
        alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        for column in POLISH_COLUMNS:
            index = column_map[column]
            for row_number in range(2, sheet.max_row + 1):
                sheet.cell(row=row_number, column=index).alignment = alignment
        for name in ("r_YN_title", "r_YN_caption"):
            index = column_map[name]
            validation = DataValidation(
                type="list", formula1='"YES,NO"', allow_blank=False
            )
            sheet.add_data_validation(validation)
            validation.add(
                f"{get_column_letter(index)}2:{get_column_letter(index)}{max(sheet.max_row, 2)}"
            )
            for row_number in range(2, sheet.max_row + 1):
                cell = sheet.cell(row=row_number, column=index)
                if cell.value is None or not str(cell.value).strip():
                    cell.value = "YES"
        sheet.freeze_panes = sheet.freeze_panes or "A2"
        sheet.auto_filter.ref = sheet.dimensions
        workbook.save(path)
        workbook.close()
        return path

    def update_records(
        self,
        records: Sequence[Mapping[str, Any]],
        file_path: str | Path,
        *,
        allowed_fields: set[str] | None = None,
    ) -> Path:
        path = Path(file_path)
        self._check_lock(path)
        workbook = load_workbook(path, data_only=False)
        sheet = workbook.active
        headers = self._headers(sheet)
        for record in records:
            for name in record:
                if allowed_fields is not None and name not in allowed_fields:
                    continue
                if name not in headers:
                    headers.append(name)
                    sheet.cell(row=1, column=len(headers), value=name)
        column_map = {name: index + 1 for index, name in enumerate(headers)}
        row_map: dict[str, int] = {}
        for row_number in range(2, sheet.max_row + 1):
            identity = ""
            if "asset_id" in column_map:
                identity = str(sheet.cell(row=row_number, column=column_map["asset_id"]).value or "").strip()
            if not identity and "original_filename" in column_map:
                identity = "filename:" + str(
                    sheet.cell(row=row_number, column=column_map["original_filename"]).value or ""
                ).strip()
            if identity:
                if identity in row_map:
                    workbook.close()
                    raise ValueError(f"duplicate workbook row identity: {identity}")
                row_map[identity] = row_number
        for fallback_row, record in enumerate(records, start=2):
            identity = str(record.get("asset_id", "") or "").strip()
            if not identity:
                identity = "filename:" + str(record.get("original_filename", "") or "").strip()
            row_number = row_map.get(identity, fallback_row)
            if row_number > sheet.max_row:
                continue
            for name, value in record.items():
                if allowed_fields is not None and name not in allowed_fields:
                    continue
                if name in column_map:
                    sheet.cell(row=row_number, column=column_map[name], value=value)
        if "polish_error" in column_map:
            fill = PatternFill(fill_type="solid", start_color="FFCCCC", end_color="FFCCCC")
            error_column = column_map["polish_error"]
            for row_number in range(2, sheet.max_row + 1):
                if str(sheet.cell(row=row_number, column=error_column).value or "").strip():
                    for cell in sheet[row_number]:
                        cell.fill = fill
        sheet.auto_filter.ref = sheet.dimensions
        workbook.save(path)
        workbook.close()
        return path

    def update_data_and_formats(self, dataframe: Any, file_path: str | Path) -> Path:
        if hasattr(dataframe, "iterrows"):
            records = [row.to_dict() for _, row in dataframe.iterrows()]
        else:
            records = list(dataframe)
        return self.update_records(records, file_path)
