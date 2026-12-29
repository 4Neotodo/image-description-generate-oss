"""Bounded directory handoff helpers for the GF1 polish workflow."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from excel_polish_utils import ExcelPolishProcessor
from imgdesc.gf1_workflow import read_workbook_records


WORKSPACE_MARKER = ".gitkeep"


class FileManager:
    def __init__(
        self,
        *,
        output_file_2: str | Path = "output_file-2",
        output_file_3: str | Path = "output_file-3",
        r_processed: str | Path = "r_processed",
        prompts_dir: str | Path = "polish_prompts",
    ) -> None:
        self.output_file_2 = Path(output_file_2)
        self.output_file_3 = Path(output_file_3)
        self.r_processed = Path(r_processed)
        self.prompts_dir = str(prompts_dir)

    @staticmethod
    def _business_workbooks(root: Path, pattern: str) -> list[Path]:
        if not root.is_dir():
            return []
        return [
            path
            for path in root.glob(pattern)
            if path.is_file()
            and not path.name.startswith("~$")
            and ".fallback" not in path.name
        ]

    def find_latest_b_file(self) -> Path | None:
        files = self._business_workbooks(self.output_file_2, "b_*.xlsx")
        return max(files, key=lambda path: path.stat().st_mtime) if files else None

    def find_latest_r_file(self) -> Path | None:
        files = [
            path
            for path in self._business_workbooks(self.output_file_3, "r_*.xlsx")
            if not path.name.startswith("r_final_")
        ]
        return max(files, key=lambda path: path.stat().st_mtime) if files else None

    def resolve_polish_source(self, input_file: str | Path | None = None) -> Path:
        if input_file is not None:
            source = Path(input_file)
            if source.name.startswith("~$") or not source.is_file():
                raise FileNotFoundError(source)
            return source
        existing = self.find_latest_r_file()
        if existing is not None:
            return existing
        source = self.find_latest_b_file()
        if source is None:
            raise FileNotFoundError("no b_*.xlsx or r_*.xlsx business workbook found")
        return source

    def prepare_polish_environment(
        self,
        *,
        input_file: str | Path | None = None,
        output_file: str | Path | None = None,
        force: bool = False,
        dry_run: bool = False,
        allow_staged_files: bool = False,
    ) -> tuple[Path, Path]:
        source = self.resolve_polish_source(input_file)
        staged_files = (
            [
                path
                for path in self.r_processed.iterdir()
                if path.name != WORKSPACE_MARKER
            ]
            if self.r_processed.is_dir()
            else []
        )
        if staged_files and not force and not allow_staged_files:
            raise RuntimeError("r_processed is not empty; use --force only after review")
        if output_file is not None:
            target = Path(output_file)
        elif source.parent == self.output_file_3 and source.name.startswith("r_"):
            target = source
        else:
            base = source.stem[2:] if source.stem.startswith("b_") else source.stem
            target = self.output_file_3 / f"r_{base}_{datetime.now():%Y%m%d-%H%M%S}.xlsx"
        if (
            target.exists()
            and source.resolve() != target.resolve()
            and not force
        ):
            raise FileExistsError(f"polish output already exists: {target}")
        if dry_run:
            return source, target
        target.parent.mkdir(parents=True, exist_ok=True)
        self.r_processed.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        ExcelPolishProcessor(self.prompts_dir).prepare_new_polish_file(target)
        return source, target

    @staticmethod
    def load_excel_file(file_path: str | Path) -> list[dict[str, object]]:
        _headers, records = read_workbook_records(file_path)
        return records
