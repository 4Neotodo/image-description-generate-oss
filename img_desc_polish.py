#!/usr/bin/env python3
"""GF1 text-only polish command; Provider payloads never contain images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from excel_polish_utils import ExcelPolishProcessor, POLISH_COLUMNS
from file_manager import FileManager
from image_handler import ImageHandler
from imgdesc.gf1_runtime import (
    build_persistent_runtime,
    resolve_gf1_concurrency,
    resolve_gf1_model_selection,
)
from imgdesc.provider_factory import ProviderFactoryError
from imgdesc.gf1_workflow import read_workbook_records, run, sha256_file
from polish_processor import PolishProcessor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GF1 text-only polish workflow")
    parser.add_argument("--input-file", "-i")
    parser.add_argument("--output-file", "-o")
    parser.add_argument("--output-file-2", default="output_file-2")
    parser.add_argument("--output-file-3", default="output_file-3")
    parser.add_argument("--processed-dir", default="processed")
    parser.add_argument("--temp-dir", default="r_processed")
    parser.add_argument("--prompts-dir", default="polish_prompts")
    parser.add_argument("--prompt", "-p")
    parser.add_argument("--concurrency", "-c", type=int)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--no-title", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--models", default="models.yaml")
    parser.add_argument("--model-key")
    parser.add_argument("--provider", choices=["gemini", "kimi_coding_plan"])
    parser.add_argument("--model-id")
    parser.add_argument("--run-id")
    parser.add_argument("--state-db")
    parser.add_argument("--call-budget", type=int, default=0)
    parser.add_argument("--temp-root")
    parser.add_argument("--allow-provider-send", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manager = FileManager(
        output_file_2=args.output_file_2,
        output_file_3=args.output_file_3,
        r_processed=args.temp_dir,
        prompts_dir=args.prompts_dir,
    )
    source, target = manager.prepare_polish_environment(
        input_file=args.input_file,
        output_file=args.output_file,
        force=args.force,
        dry_run=True,
    )
    _headers, records = read_workbook_records(source)
    planned = [
        record
        for record in records
        if str(record.get("polish_prompt", "") or "").strip().casefold() != "none"
    ]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "source": str(source),
                    "target": str(target),
                    "row_count": len(records),
                    "provider_target_count": len(planned),
                    "writes": 0,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0
    if not planned:
        manager.prepare_polish_environment(
            input_file=source,
            output_file=target,
            force=args.force,
            dry_run=False,
        )
        return 0
    if not (args.allow_provider_send and args.run_id and args.call_budget > 0):
        raise SystemExit(
            "polish target rows require run-id, --allow-provider-send, and a "
            "positive --call-budget; provider/model may both be omitted for "
            "the configured default"
        )
    try:
        model_selection = resolve_gf1_model_selection(
            models_path=args.models,
            stage="polish",
            model_key=args.model_key,
            provider=args.provider,
            model_id=args.model_id,
        )
        concurrency_profile = resolve_gf1_concurrency(
            models_path=args.models,
            model_selection=model_selection,
            concurrency=args.concurrency,
            batch_size=len(planned),
        )
    except ProviderFactoryError as exc:
        raise SystemExit(f"model selection failed: {exc}") from exc
    print(
        json.dumps(
            {
                "stage": "polish",
                "selection_source": model_selection.selection_source,
                "model_key": model_selection.model_key,
                "provider": model_selection.provider,
                "model_id": model_selection.model_id,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
        file=sys.stderr,
    )
    state_db = Path(args.state_db) if args.state_db else (
        Path(".tmp") / "gf1-runtime" / f"{args.run_id}.sqlite3"
    )
    input_identity = {
        "root": str(source.resolve()),
        "workbook_sha256": sha256_file(source),
        "target_rows": len(planned),
        "prompts": sorted(path.name for path in Path(args.prompts_dir).glob("*.yaml")),
    }
    with build_persistent_runtime(
        models_path=args.models,
        model_selection=model_selection,
        run_id=args.run_id,
        state_db=state_db,
        call_budget=args.call_budget,
        input_identity=input_identity,
        mode="gf1_text_polish",
        prompt_version="gf1-polish-nine-route-prompts",
        concurrency_profile=concurrency_profile,
        temp_root=args.temp_root,
    ) as runtime:
        processor = PolishProcessor(
            runtime.client,
            concurrency=concurrency_profile["gen"],
            prompts_dir=args.prompts_dir,
            max_attempts=args.max_attempts,
        )
        processed_records = run(
            processor.process_records(
                records,
                polish_title=not args.no_title,
                prompt_name=args.prompt,
            )
        )
    successful = [
        record
        for record in processed_records
        if not str(record.get("polish_error", "") or "").strip()
        and str(record.get("polish_prompt", "") or "").casefold() != "none"
    ]
    staging = ImageHandler(args.processed_dir, args.temp_dir).batch_process_images(successful)
    if staging["failure_count"]:
        raise RuntimeError("image staging failed: " + "; ".join(staging["errors"][:3]))
    manager.prepare_polish_environment(
        input_file=source,
        output_file=target,
        force=args.force,
        dry_run=False,
        allow_staged_files=True,
    )
    ExcelPolishProcessor(args.prompts_dir).update_records(
        processed_records,
        target,
        allowed_fields=set(POLISH_COLUMNS) | {"polish_attempts"},
    )
    result = {
        "source": str(source),
        "output": str(target),
        "row_count": len(records),
        "polished_count": len(successful),
        "failed_count": sum(
            bool(str(record.get("polish_error", "") or "").strip())
            for record in processed_records
        ),
        "staged_images": staging["success_count"],
        "concurrency_profile": concurrency_profile,
        "max_attempts": args.max_attempts,
    }
    result.update(model_selection.identity_payload())
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["failed_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
