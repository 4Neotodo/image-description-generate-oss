#!/usr/bin/env python3
"""GF1 optional retry with manual-landmark priority and zero-target pass-through."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from imgdesc.gf1_prompts import RetryPromptAuthority
from imgdesc.gf1_runtime import (
    GF1ModelSelection,
    build_persistent_runtime,
    resolve_gf1_concurrency,
    resolve_gf1_model_selection,
)
from imgdesc.provider_factory import ProviderFactoryError
from imgdesc.gf1_workflow import (
    default_retry_output,
    find_review_workbook,
    read_workbook_records,
    retry_trigger,
    run,
    run_retry_workflow,
    sha256_file,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GF1 optional retry (manual landmark or Probe -> local route -> Gen)"
    )
    parser.add_argument("--input-file")
    parser.add_argument("--updated-input-dir", default="updated_input_file")
    parser.add_argument("--image-dir", default="pics_ready")
    parser.add_argument("--processed-dir", default="processed")
    parser.add_argument("--output-dir", default="output_file-2")
    parser.add_argument("--output-file")
    parser.add_argument("--prompts-root", default=".")
    parser.add_argument("--models", default="models.yaml")
    parser.add_argument("--model-key")
    parser.add_argument("--provider", choices=["gemini", "kimi_coding_plan"])
    parser.add_argument("--model-id")
    parser.add_argument("--probe-concurrency", type=int)
    parser.add_argument("--gen-concurrency", type=int)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--run-id")
    parser.add_argument("--state-db")
    parser.add_argument("--call-budget", type=int, default=0)
    parser.add_argument("--temp-root")
    parser.add_argument("--allow-provider-send", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = (
        Path(args.input_file)
        if args.input_file
        else find_review_workbook(args.updated_input_dir)
    )
    output = (
        Path(args.output_file)
        if args.output_file
        else default_retry_output(source, args.output_dir)
    )
    _headers, records = read_workbook_records(source)
    targets = [record for record in records if retry_trigger(record)]
    prompts = RetryPromptAuthority(args.prompts_root)
    model_selection: GF1ModelSelection | None = None

    if not targets:
        class ZeroCallClient:
            calls: list[dict[str, object]] = []

            async def probe(self, *_args, **_kwargs):
                raise AssertionError("zero-target retry attempted Probe")

            async def generate(self, *_args, **_kwargs):
                raise AssertionError("zero-target retry attempted Gen")

            async def polish(self, *_args, **_kwargs):
                raise AssertionError("zero-target retry attempted polish")

        result = run(
            run_retry_workflow(
                source_workbook=source,
                image_dir=args.image_dir,
                processed_dir=args.processed_dir,
                output_path=output,
                client=ZeroCallClient(),
                prompts=prompts,
                threshold=args.threshold,
            )
        )
    else:
        if not (args.allow_provider_send and args.run_id):
            raise SystemExit(
                "Retry target rows require run-id and --allow-provider-send; "
                "provider/model may both be omitted for the configured default."
            )
        if args.call_budget < 1:
            raise SystemExit("--call-budget must be positive for retry Provider sends")
        try:
            model_selection = resolve_gf1_model_selection(
                models_path=args.models,
                stage="retry",
                model_key=args.model_key,
                provider=args.provider,
                model_id=args.model_id,
            )
            concurrency_profile = resolve_gf1_concurrency(
                models_path=args.models,
                model_selection=model_selection,
                probe_concurrency=args.probe_concurrency,
                gen_concurrency=args.gen_concurrency,
                batch_size=len(targets),
            )
        except ProviderFactoryError as exc:
            raise SystemExit(f"model selection failed: {exc}") from exc
        print(
            json.dumps(
                {
                    "stage": "retry",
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
            "target_rows": len(targets),
        }
        with build_persistent_runtime(
            models_path=args.models,
            model_selection=model_selection,
            run_id=args.run_id,
            state_db=state_db,
            call_budget=args.call_budget,
            input_identity=input_identity,
            mode="gf1_retry_probe_route_gen",
            prompt_version="gf1-retry-split-v2.8",
            concurrency_profile=concurrency_profile,
            temp_root=args.temp_root,
        ) as runtime:
            result = run(
                run_retry_workflow(
                    source_workbook=source,
                    image_dir=args.image_dir,
                    processed_dir=args.processed_dir,
                    output_path=output,
                    client=runtime.client,
                    prompts=prompts,
                    threshold=args.threshold,
                    probe_concurrency=concurrency_profile["probe"],
                    gen_concurrency=concurrency_profile["gen"],
                )
            )
    summary = {key: value for key, value in result.items() if key != "records"}
    if model_selection is not None:
        summary.update(model_selection.identity_payload())
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    failed = sum(str(row.get("status", "")).upper() == "FAILED" for row in result["records"])
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
