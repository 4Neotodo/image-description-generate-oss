#!/usr/bin/env python3
"""GF1 no-LLM polish review with a true zero-write dry-run."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from excel_polish_utils import ExcelPolishProcessor
from file_manager import FileManager
from image_mover import ImageMover
from imgdesc.gf1_workflow import read_workbook_records
from review_processor import ReviewProcessor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GF1 polish review (no LLM)")
    parser.add_argument("--input-file", "-i")
    parser.add_argument("--output-file", "-o")
    parser.add_argument("--output-file-3", default="output_file-3")
    parser.add_argument("--processed-dir", default="processed")
    parser.add_argument("--temp-dir", default="r_processed")
    parser.add_argument("--journal")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--authorize-production-write", action="store_true")
    return parser


def _default_output(source: Path) -> Path:
    if source.name.startswith("r_"):
        return source.with_name("r_final_" + source.name[2:])
    return source.with_name("r_final_" + source.name)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manager = FileManager(output_file_3=args.output_file_3, r_processed=args.temp_dir)
    source = Path(args.input_file) if args.input_file else manager.find_latest_r_file()
    if source is None or not source.is_file() or source.name.startswith("~$"):
        raise SystemExit("no valid r_*.xlsx review workbook found")
    output = Path(args.output_file) if args.output_file else _default_output(source)
    for workbook_path in (source, output):
        lock = workbook_path.with_name("~$" + workbook_path.name)
        if lock.exists():
            raise SystemExit(f"Excel lock file exists: {lock}")
    if output.exists():
        raise SystemExit(f"review output already exists: {output}")
    _headers, records = read_workbook_records(source)
    reviewed = ReviewProcessor().process_records(records)
    mover = ImageMover(args.processed_dir, args.temp_dir)
    plan = mover.build_plan(reviewed)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "source": str(source),
                    "output": str(output),
                    "row_count": len(records),
                    "image_move_plan": plan,
                    "writes": 0,
                    "provider_calls": 0,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    if not args.authorize_production_write:
        raise SystemExit(
            "review writes are disabled; pass --authorize-production-write only in an authorized task"
        )
    journal = Path(args.journal) if args.journal else output.with_suffix(".image-moves.jsonl")
    applied = mover.apply_plan(
        plan,
        journal_path=journal,
        production_write_authorized=True,
        dry_run=False,
    )
    by_row = {int(item["row"]): item for item in applied}
    for row_number, record in enumerate(reviewed, start=2):
        if row_number in by_row:
            record["new_filename"] = by_row[row_number]["new_filename"]
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    ExcelPolishProcessor().update_records(
        reviewed,
        output,
        allowed_fields={"title", "caption", "caption_en", "new_filename"},
    )
    print(
        json.dumps(
            {
                "source": str(source),
                "output": str(output),
                "row_count": len(records),
                "images_placed": len(applied),
                "journal": str(journal),
                "provider_calls": 0,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
