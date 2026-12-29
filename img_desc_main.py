#!/usr/bin/env python3
"""GF1 main: image Probe -> local route -> image Gen -> z_ workbook."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from imgdesc.gf1_prompts import RetryPromptAuthority
from imgdesc.gf1_runtime import (
    build_persistent_runtime,
    resolve_gf1_concurrency,
    resolve_gf1_model_selection,
)
from imgdesc.provider_factory import ProviderFactoryError
from imgdesc.gf1_workflow import list_input_images, run, run_main_workflow, sha256_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GF1 minimal GCV-free main workflow (Probe -> local route -> Gen)"
    )
    parser.add_argument("--input-dir", default="pics_ready")
    parser.add_argument("--processed-dir", default="processed")
    parser.add_argument("--output-file")
    parser.add_argument("--retry-prompts-root", default=".")
    parser.add_argument("--models", default="models.yaml")
    parser.add_argument("--model-key")
    parser.add_argument("--provider", choices=["gemini", "kimi_coding_plan"])
    parser.add_argument("--model-id")
    parser.add_argument("--probe-concurrency", type=int)
    parser.add_argument("--gen-concurrency", type=int)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--state-db")
    parser.add_argument("--call-budget", type=int, default=0)
    parser.add_argument("--temp-root")
    parser.add_argument(
        "--allow-provider-send",
        action="store_true",
        help="Arm real transport; requires a positive persistent call budget.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.allow_provider_send:
        raise SystemExit(
            "Provider send is disabled. A separately authorized task must pass "
            "--allow-provider-send with --call-budget."
        )
    if args.call_budget < 1:
        raise SystemExit("--call-budget must be positive when Provider send is armed")
    try:
        model_selection = resolve_gf1_model_selection(
            models_path=args.models,
            stage="main",
            model_key=args.model_key,
            provider=args.provider,
            model_id=args.model_id,
        )
    except ProviderFactoryError as exc:
        raise SystemExit(f"model selection failed: {exc}") from exc
    images = list_input_images(args.input_dir)
    try:
        concurrency_profile = resolve_gf1_concurrency(
            models_path=args.models,
            model_selection=model_selection,
            probe_concurrency=args.probe_concurrency,
            gen_concurrency=args.gen_concurrency,
            batch_size=len(images),
        )
    except ProviderFactoryError as exc:
        raise SystemExit(f"concurrency selection failed: {exc}") from exc
    print(
        json.dumps(
            {
                "stage": "main",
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
    retry_prompts = RetryPromptAuthority(args.retry_prompts_root)
    output = Path(args.output_file) if args.output_file else (
        Path("output_file-1") / f"z_{datetime.now():%y%m%d_%H%M%S}.xlsx"
    )
    state_db = Path(args.state_db) if args.state_db else (
        Path(".tmp") / "gf1-runtime" / f"{args.run_id}.sqlite3"
    )
    active_prompt_route_identity = retry_prompts.identity_record()
    input_identity = {
        "root": str(Path(args.input_dir).resolve()),
        "assets": [
            {"name": path.name, "asset_id": sha256_file(path)} for path in images
        ],
        "active_prompt_route_identity": active_prompt_route_identity,
        "active_prompt_route_identity_sha256": retry_prompts.identity_sha256,
    }
    with build_persistent_runtime(
        models_path=args.models,
        model_selection=model_selection,
        run_id=args.run_id,
        state_db=state_db,
        call_budget=args.call_budget,
        input_identity=input_identity,
        mode="gf1_probe_route_gen",
        prompt_version=retry_prompts.runtime_prompt_version,
        concurrency_profile=concurrency_profile,
        temp_root=args.temp_root,
    ) as runtime:
        result = run(
            run_main_workflow(
                input_dir=args.input_dir,
                processed_dir=args.processed_dir,
                output_path=output,
                client=runtime.client,
                retry_prompts=retry_prompts,
                threshold=args.threshold,
                probe_concurrency=concurrency_profile["probe"],
                gen_concurrency=concurrency_profile["gen"],
            )
        )
    summary = {key: value for key, value in result.items() if key != "records"}
    summary.update(model_selection.identity_payload())
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if result["failed_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
