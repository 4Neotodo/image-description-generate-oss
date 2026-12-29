"""SHA-256 planned image placement with a pre-write journal and explicit arm."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from imgdesc.gf1_workflow import IMAGE_SUFFIXES, sha256_file


WORKSPACE_MARKER = ".gitkeep"


class ImageMover:
    def __init__(
        self,
        processed_dir: str | Path = "processed",
        temp_dir: str | Path = "r_processed",
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.temp_dir = Path(temp_dir)

    @staticmethod
    def _asset_id(value: Any) -> str:
        asset_id = str(value or "").strip()
        if not asset_id.startswith("sha256:") or len(asset_id) != 71:
            raise ValueError("review image placement requires a SHA-256 asset_id")
        return asset_id

    def _find_staged(self, asset_id: str) -> Path:
        matches = [
            path
            for path in self._temp_business_files()
            if path.suffix.casefold() in IMAGE_SUFFIXES
            and sha256_file(path) == asset_id
        ]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected exactly one staged image for {asset_id}; found {len(matches)}"
            )
        return matches[0]

    def build_plan(
        self, records: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        plan: list[dict[str, Any]] = []
        for index, record in enumerate(records, start=2):
            choice = str(record.get("r_YN_title", "") or "").strip().upper()
            if choice == "NO":
                continue
            if choice != "YES":
                raise ValueError(f"row {index}: r_YN_title must be YES or NO")
            asset_id = self._asset_id(record.get("asset_id"))
            source_name = str(record.get("new_filename", "") or "").strip()
            if not source_name or Path(source_name).name != source_name:
                raise ValueError(f"row {index}: new_filename must be a plain filename")
            source = self.processed_dir / source_name
            if not source.is_file() or sha256_file(source) != asset_id:
                raise FileNotFoundError(
                    f"row {index}: processed image identity is unavailable"
                )
            staged = self._find_staged(asset_id)
            target = self.processed_dir / staged.name
            if target.exists() and not target.is_file():
                raise FileExistsError(
                    f"row {index}: target filename is not a regular file"
                )
            if target.is_file() and sha256_file(target) != asset_id:
                raise FileExistsError(
                    f"row {index}: target filename already contains different bytes"
                )
            plan.append(
                {
                    "row": index,
                    "asset_id": asset_id,
                    "source": str(source),
                    "staged": str(staged),
                    "target": str(target),
                    "new_filename": target.name,
                }
            )
        return plan

    def apply_plan(
        self,
        plan: Sequence[Mapping[str, Any]],
        *,
        journal_path: str | Path,
        production_write_authorized: bool,
        dry_run: bool = False,
    ) -> list[dict[str, Any]]:
        if dry_run:
            return [dict(item) for item in plan]
        if not production_write_authorized:
            raise PermissionError("image placement is not authorized")
        journal = Path(journal_path)
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("x", encoding="utf-8", newline="\n") as stream:
            for item in plan:
                stream.write(json.dumps(dict(item), ensure_ascii=False, sort_keys=True) + "\n")
        results: list[dict[str, Any]] = []
        for item in plan:
            staged = Path(str(item["staged"]))
            target = Path(str(item["target"]))
            if sha256_file(staged) != item["asset_id"]:
                raise IOError("staged image changed after journal creation")
            target.parent.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                prefix=".gf1-review-",
                suffix=target.suffix,
                dir=target.parent,
                delete=False,
            )
            temporary = Path(handle.name)
            handle.close()
            try:
                shutil.copy2(staged, temporary)
                if sha256_file(temporary) != item["asset_id"]:
                    raise IOError("temporary image SHA-256 verification failed")
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            if sha256_file(target) != item["asset_id"]:
                raise IOError("placed image SHA-256 verification failed")
            source = Path(str(item["source"]))
            source_removed = False
            if source.resolve() != target.resolve():
                source.unlink()
                source_removed = True
            result = dict(item)
            result["source_removed"] = source_removed
            results.append(result)
        return results

    def process_review_results(
        self,
        data: Any,
        *,
        journal_path: str | Path = "review-image-moves.jsonl",
        production_write_authorized: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        records = (
            [row.to_dict() for _, row in data.iterrows()]
            if hasattr(data, "iterrows")
            else list(data)
        )
        plan = self.build_plan(records)
        applied = self.apply_plan(
            plan,
            journal_path=journal_path,
            production_write_authorized=production_write_authorized,
            dry_run=dry_run,
        )
        return {
            "total_rows": len(records),
            "title_approved": len(plan),
            "title_rejected": len(records) - len(plan),
            "images_moved": 0 if dry_run else len(applied),
            "images_kept": len(records) - len(plan),
            "errors": [],
            "moved_files": applied,
            "updated_new_filenames": [
                {"row": int(item["row"]) - 2, "new_filename": item["new_filename"]}
                for item in applied
            ],
        }

    def _temp_business_files(self) -> list[Path]:
        if not self.temp_dir.is_dir():
            return []
        return [
            path
            for path in self.temp_dir.iterdir()
            if path.is_file() and path.name != WORKSPACE_MARKER
        ]

    def cleanup_temp_directory(self) -> tuple[bool, str]:
        try:
            for path in self._temp_business_files():
                path.unlink()
            return True, ""
        except Exception as exc:
            return False, str(exc)

    def get_temp_directory_status(self) -> dict[str, Any]:
        files = self._temp_business_files()
        total = sum(path.stat().st_size for path in files)
        return {
            "exists": self.temp_dir.is_dir(),
            "file_count": len(files),
            "files": [
                {"name": path.name, "size": path.stat().st_size}
                for path in files
            ],
            "total_size": total,
            "total_size_mb": round(total / 1024 / 1024, 2),
        }


def move_approved_images(data: Any, **kwargs: Any) -> dict[str, Any]:
    mover = ImageMover(
        kwargs.pop("processed_dir", "processed"),
        kwargs.pop("temp_dir", "r_processed"),
    )
    return mover.process_review_results(data, **kwargs)


def cleanup_temp_images(temp_dir: str = "r_processed") -> tuple[bool, str]:
    return ImageMover(temp_dir=temp_dir).cleanup_temp_directory()


def get_temp_status(temp_dir: str = "r_processed") -> dict[str, Any]:
    return ImageMover(temp_dir=temp_dir).get_temp_directory_status()
