"""唯一默认 GCV-free CLI。"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .evaluation import (
    freeze_evaluation_plan_uploads,
    preflight_evaluation_plan,
    run_evaluation_plan,
)
from .manifest import Manifest, inventory, load_manifest, save_manifest
from .pipeline import PipelineRunner, RunOptions, make_run_id
from .providers import MockVisionProvider, doctor_model
from .review_io import export_review, import_review, reconcile
from .state import StateStore


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _add_execution_arguments(parser: argparse.ArgumentParser, *, resume: bool = False) -> None:
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--state-db", type=Path)
    parser.add_argument("--evidence-dir", type=Path, default=Path(".tmp/imgdesc"))
    parser.add_argument("--processed-dir", type=Path, default=Path("processed"))
    parser.add_argument("--mode", choices=["single_call", "two_stage"], default="single_call")
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini", "kimi_coding_plan"],
        default="mock",
        help="普通 run 保持 mock-only；真实 Provider 只能经 evaluation plan Harness",
    )
    parser.add_argument("--model", default="mock_vision")
    parser.add_argument("--models", type=Path, default=Path("models.yaml"))
    parser.add_argument("--limit", type=_positive_int)
    parser.add_argument("--batch-size", type=_positive_int, default=25)
    parser.add_argument("--concurrency", type=_positive_int, default=4)
    parser.add_argument("--probe-concurrency", type=_positive_int, default=2)
    parser.add_argument("--gen-concurrency", type=_positive_int, default=2)
    parser.add_argument("--retry-attempts", type=_positive_int, default=2)
    parser.add_argument("--call-budget", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    if not resume:
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--force", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m imgdesc",
        description="GCV-free 本地图片描述批处理（IMG1 默认入口）",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory_parser = subparsers.add_parser("inventory", help="生成只读 SHA-256 manifest")
    inventory_parser.add_argument("--input", type=Path, required=True)
    inventory_parser.add_argument("--manifest", type=Path, required=True)
    inventory_parser.add_argument("--limit", type=_positive_int)

    doctor = subparsers.add_parser("doctor", help="核验模型 capability 声明")
    doctor.add_argument("--models", type=Path, default=Path("models.yaml"))
    doctor.add_argument("--model", default="mock_vision")

    run_parser = subparsers.add_parser("run", help="执行 mock 单次或两阶段管线")
    _add_execution_arguments(run_parser)

    resume_parser = subparsers.add_parser("resume", help="按 run identity 恢复")
    resume_parser.add_argument("--run-id", required=True)
    _add_execution_arguments(resume_parser, resume=True)

    export_parser = subparsers.add_parser("export-review", help="导出本地审核 Excel")
    export_parser.add_argument("--run-id", required=True)
    export_parser.add_argument("--state-db", type=Path, required=True)
    export_parser.add_argument("--output", type=Path, required=True)

    import_parser = subparsers.add_parser("import-review", help="按 asset_id 导入审核")
    import_parser.add_argument("--run-id", required=True)
    import_parser.add_argument("--state-db", type=Path, required=True)
    import_parser.add_argument("--input", type=Path, required=True)

    reconcile_parser = subparsers.add_parser("reconcile", help="导出仅已批准 resolved 结果")
    reconcile_parser.add_argument("--run-id", required=True)
    reconcile_parser.add_argument("--state-db", type=Path, required=True)
    reconcile_parser.add_argument("--output-dir", type=Path, required=True)

    eval_preflight = subparsers.add_parser(
        "eval-preflight", help="零联网、零 key 读取地校验 evaluation plan"
    )
    eval_preflight.add_argument("--plan", type=Path, required=True)
    eval_preflight.add_argument("--models", type=Path, default=Path("models.yaml"))
    eval_preflight.add_argument("--repository-root", type=Path, default=Path("."))

    eval_freeze = subparsers.add_parser(
        "eval-freeze-uploads",
        help="零联网、零 key 读取地冻结实际 upload derivative 身份",
    )
    eval_freeze.add_argument("--plan-template", type=Path, required=True)
    eval_freeze.add_argument("--output", type=Path, required=True)
    eval_freeze.add_argument("--repository-root", type=Path, default=Path("."))

    eval_run = subparsers.add_parser(
        "eval-run", help="只执行已冻结且明确授权的 evaluation plan"
    )
    eval_run.add_argument("--plan", type=Path, required=True)
    eval_run.add_argument("--models", type=Path, default=Path("models.yaml"))
    eval_run.add_argument("--repository-root", type=Path, default=Path("."))
    return parser


def _load_or_inventory(args: argparse.Namespace) -> tuple[Manifest, Path]:
    if args.manifest is not None:
        manifest = load_manifest(args.manifest)
        manifest_path = args.manifest
    else:
        if args.input is None:
            raise ValueError("either --manifest or --input is required")
        manifest = inventory(args.input, limit=args.limit)
        manifest_path = args.evidence_dir / "manifest.json"
        _require_outside_input(manifest_path, Path(manifest.root), "manifest output")
    _require_outside_input(args.evidence_dir, Path(manifest.root), "evidence directory")
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    if args.manifest is None:
        save_manifest(manifest, manifest_path)
    return manifest, manifest_path


async def _execute(args: argparse.Namespace, *, resume_run_id: str | None = None) -> dict[str, Any]:
    if args.provider != "mock":
        raise ValueError(
            "ordinary run keeps real Provider execution disabled; "
            "adapters remain covered by fake transports; use a separately authorized "
            "evaluation plan Harness"
        )
    if args.model != "mock_vision":
        raise ValueError("the mock provider requires --model mock_vision")
    if getattr(args, "resume", False) and getattr(args, "force", False):
        raise ValueError("--resume and --force are mutually exclusive")
    if args.call_budget != 0:
        raise ValueError("IMG1 requires --call-budget 0")
    doctor = doctor_model(args.models, args.model)
    if not doctor["ok"]:
        raise ValueError("model capability preflight failed: " + "; ".join(doctor["errors"]))
    manifest, manifest_path = _load_or_inventory(args)
    if args.dry_run:
        return {
            "dry_run": True,
            "manifest": str(manifest_path),
            "manifest_id": manifest.manifest_id,
            "asset_count": len(manifest.assets),
            "provider_calls": 0,
            "gcv_calls": 0,
        }

    state_path = args.state_db or args.evidence_dir / "state.sqlite3"
    input_root = Path(manifest.root)
    _require_outside_input(state_path, input_root, "state database")
    _require_outside_input(args.processed_dir, input_root, "processed directory")
    options = RunOptions(
        mode=args.mode,
        concurrency=args.concurrency,
        probe_concurrency=args.probe_concurrency,
        gen_concurrency=args.gen_concurrency,
        batch_size=args.batch_size,
        retry_attempts=args.retry_attempts,
        call_budget=args.call_budget,
        force=getattr(args, "force", False),
        temp_root=args.evidence_dir / "temp",
        processed_dir=args.processed_dir,
    )
    provider = MockVisionProvider()
    runner = PipelineRunner(provider, options)
    with StateStore(state_path) as state:
        if getattr(args, "resume", False) and resume_run_id is None:
            resume_run_id = make_run_id(manifest, provider, options)
        result = await runner.run(manifest, state, resume_run_id=resume_run_id)
    result.update(
        {
            "state_db": str(state_path),
            "manifest": str(manifest_path),
            "provider_calls_used": 0,
            "mock_calls_used": len(provider.calls),
            "gcv_calls_used": 0,
        }
    )
    return result


def _print_json(value: Any, *, stream: Any | None = None) -> None:
    print(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        file=sys.stdout if stream is None else stream,
    )


def _require_outside_input(path: Path, input_root: Path, label: str) -> None:
    try:
        path.resolve().relative_to(input_root.resolve())
    except ValueError:
        return
    raise ValueError(f"{label} must be outside the read-only input root")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            manifest = inventory(args.input, limit=args.limit)
            _require_outside_input(args.manifest, Path(manifest.root), "manifest output")
            path = save_manifest(manifest, args.manifest)
            result: Any = {
                "manifest": str(path),
                "manifest_id": manifest.manifest_id,
                "asset_count": len(manifest.assets),
            }
        elif args.command == "doctor":
            result = doctor_model(args.models, args.model)
            _print_json(result)
            return 0 if result["ok"] else 2
        elif args.command == "run":
            result = asyncio.run(_execute(args))
        elif args.command == "resume":
            result = asyncio.run(_execute(args, resume_run_id=args.run_id))
        elif args.command == "export-review":
            with StateStore(args.state_db) as state:
                run = state.get_run(args.run_id)
                if run is None:
                    raise ValueError(f"unknown run: {args.run_id}")
                if run["manifest_root"]:
                    _require_outside_input(
                        args.output, Path(run["manifest_root"]), "review output"
                    )
                path = export_review(state, args.run_id, args.output)
            result = {"output": str(path), "run_id": args.run_id}
        elif args.command == "import-review":
            with StateStore(args.state_db) as state:
                result = import_review(state, args.run_id, args.input)
            result["run_id"] = args.run_id
        elif args.command == "reconcile":
            with StateStore(args.state_db) as state:
                run = state.get_run(args.run_id)
                if run is None:
                    raise ValueError(f"unknown run: {args.run_id}")
                if run["manifest_root"]:
                    _require_outside_input(
                        args.output_dir,
                        Path(run["manifest_root"]),
                        "resolved output directory",
                    )
                result = reconcile(state, args.run_id, args.output_dir)
        elif args.command == "eval-preflight":
            result = preflight_evaluation_plan(
                args.plan,
                models_path=args.models,
                repository_root=args.repository_root,
            ).report()
        elif args.command == "eval-freeze-uploads":
            result = freeze_evaluation_plan_uploads(
                args.plan_template,
                args.output,
                repository_root=args.repository_root,
            )
        elif args.command == "eval-run":
            result = asyncio.run(
                run_evaluation_plan(
                    args.plan,
                    models_path=args.models,
                    repository_root=args.repository_root,
                )
            )
        else:  # argparse 已保证不会发生
            raise AssertionError(args.command)
        _print_json(result)
        return 0
    except Exception as exc:
        _print_json(
            {"error": type(exc).__name__, "message": str(exc), "command": args.command},
            stream=sys.stderr,
        )
        return 2
