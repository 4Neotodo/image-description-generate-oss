#!/usr/bin/env python3
"""Unified GF1 command dispatcher without eager environment or secret loading."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


COMMANDS = {
    "main": "img_desc_main.py",
    "retry": "img_desc_retry.py",
    "polish": "img_desc_polish.py",
    "audit": "img_desc_polish_review.py",
}


def run_py(file_name: str, *arguments: str) -> int:
    path = Path(__file__).resolve().parent / file_name
    if not path.is_file():
        raise FileNotFoundError(path)
    return subprocess.call([sys.executable, str(path), *arguments])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GF1 image-description workflow")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in COMMANDS:
        child = subparsers.add_parser(command)
        child.add_argument("arguments", nargs=argparse.REMAINDER)
    models = subparsers.add_parser("models", help="show secret-free workflow model routing")
    models.add_argument("--models", default="models.yaml")
    return parser


def show_models(models_path: str) -> int:
    from imgdesc.provider_factory import (
        ProviderFactoryError,
        workflow_model_display_rows,
    )

    try:
        rows = workflow_model_display_rows(models_path)
    except ProviderFactoryError as exc:
        raise SystemExit(f"model display failed: {exc}") from exc
    headers = (
        "stage",
        "default",
        "model_key",
        "provider",
        "model_id",
        "auth",
        "lifecycle",
        "reasoning_effort",
        "selection_role",
        "concurrency",
    )
    print("\t".join(headers))
    for row in rows:
        print(
            "\t".join(
                [
                    str(row["stage"]),
                    "yes" if row["is_default"] else "no",
                    str(row["model_key"]),
                    str(row["provider"]),
                    str(row["model_id"]),
                    str(row["auth"]),
                    str(row["lifecycle_status"]),
                    str(row["reasoning_effort"]),
                    ",".join(row["selection_role"]),
                    ",".join(
                        f"{key}={value}"
                        for key, value in sorted(row["concurrency"].items())
                    ),
                ]
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "models":
        return show_models(args.models)
    arguments = list(args.arguments)
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    return run_py(COMMANDS[args.command], *arguments)


if __name__ == "__main__":
    raise SystemExit(main())
