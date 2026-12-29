"""Stage unchanged image bytes under a polished filename in ``r_processed``."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from imgdesc.gf1_workflow import sha256_file


class ImageHandler:
    def __init__(
        self,
        processed_dir: str | Path = "processed",
        temp_dir: str | Path = "r_processed",
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.temp_dir = Path(temp_dir)

    def locate_source(self, record: Mapping[str, Any]) -> Path:
        for field in ("new_filename", "original_filename"):
            value = str(record.get(field, "") or "").strip()
            if not value:
                continue
            if Path(value).name != value:
                raise ValueError(f"{field} must be a plain filename")
            candidate = self.processed_dir / value
            if candidate.is_file():
                return candidate
        asset_id = str(record.get("asset_id", "") or "").strip()
        if asset_id.startswith("sha256:"):
            matches = [
                path
                for path in self.processed_dir.iterdir()
                if path.is_file() and sha256_file(path) == asset_id
            ] if self.processed_dir.is_dir() else []
            if len(matches) == 1:
                return matches[0]
        raise FileNotFoundError(str(record.get("new_filename", "")))

    def stage_record(
        self, record: Mapping[str, Any], *, dry_run: bool = False
    ) -> dict[str, Any]:
        source = self.locate_source(record)
        asset_id = sha256_file(source)
        expected = str(record.get("asset_id", "") or "").strip()
        if expected and expected != asset_id:
            raise ValueError("processed image SHA-256 does not match workbook asset_id")
        title = str(record.get("r_title", "") or record.get("title", "") or "").strip()
        if not title:
            raise ValueError("polished title is required for image staging")
        from naming import make_new_name

        target_name = make_new_name(title, source.read_bytes(), datetime.now())
        target = self.temp_dir / target_name
        if not dry_run:
            self.temp_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if sha256_file(target) != asset_id:
                target.unlink(missing_ok=True)
                raise IOError("staged image SHA-256 verification failed")
        return {
            "asset_id": asset_id,
            "source": str(source),
            "target": str(target),
            "target_name": target_name,
            "dry_run": dry_run,
        }

    def batch_process_images(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        errors: list[str] = []
        for record in records:
            try:
                results.append(self.stage_record(record, dry_run=dry_run))
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
        return {
            "success_count": len(results),
            "failure_count": len(errors),
            "results": results,
            "errors": errors,
        }
