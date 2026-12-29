from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from imgdesc.call_budget import PersistentCallBudget
from imgdesc.codex_cli_adapter import (
    CodexCLIAdapter,
    CodexCLIPreflight,
    CodexInvocationResult,
)
from imgdesc.gf1_provider_compat import AdapterGF1Client
from imgdesc.provider_factory import load_provider_factory_spec
from imgdesc.providers import ProviderError, ProviderProtocolError
from imgdesc.state import StateStore


REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models.yaml"


def _preflight(tmp_path: Path) -> CodexCLIPreflight:
    executable = tmp_path / "codex.exe"
    executable.write_bytes(b"offline fake executable")
    digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    return CodexCLIPreflight(
        executable=executable,
        version="codex-cli 0.147.0-fixture",
        executable_sha256="sha256:" + digest,
    )


def _argument(argv: Sequence[str], flag: str) -> str:
    index = list(argv).index(flag)
    return str(argv[index + 1])


class FakeCodexInvoker:
    def __init__(
        self,
        *,
        delay: float = 0.0,
        exit_code: int = 0,
        extra_field: bool = False,
    ) -> None:
        self.delay = delay
        self.exit_code = exit_code
        self.extra_field = extra_field
        self.calls: list[dict[str, Any]] = []
        self.active = 0
        self.maximum_active = 0

    async def __call__(
        self,
        argv: Sequence[str],
        prompt: bytes,
        cwd: Path,
        timeout_seconds: float,
    ) -> CodexInvocationResult:
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            schema = json.loads(Path(_argument(argv, "--output-schema")).read_text("utf-8"))
            required = set(schema["required"])
            if required == {"detected_landmarks"}:
                payload: dict[str, Any] = {"detected_landmarks": []}
            else:
                payload = {
                    "title": "Fixture title",
                    "caption": "Fixture Chinese caption.",
                    "caption_en": "Fixture English caption.",
                }
            if self.extra_field:
                payload["unexpected"] = True
            if self.exit_code == 0:
                Path(_argument(argv, "--output-last-message")).write_text(
                    json.dumps(payload, ensure_ascii=False),
                    encoding="utf-8",
                )
            self.calls.append(
                {
                    "argv": list(argv),
                    "prompt": prompt,
                    "cwd": cwd,
                    "timeout_seconds": timeout_seconds,
                }
            )
            return CodexInvocationResult(
                exit_code=self.exit_code,
                stdout=b'{"type":"thread.started"}\n{"type":"turn.completed"}\n',
                stderr=b"fixture stderr",
                timed_out=False,
                process_started=True,
                latency_ms=20,
            )
        finally:
            self.active -= 1


def _client(
    tmp_path: Path,
    state: StateStore,
    invoker: FakeCodexInvoker,
    *,
    run_id: str,
    model_id: str = "gpt-5.6-terra",
) -> AdapterGF1Client:
    spec = load_provider_factory_spec(
        MODELS,
        provider="codex_cli",
        model_id=model_id,
    )
    adapter = CodexCLIAdapter(
        spec,
        budget=PersistentCallBudget(state),
        temp_root=tmp_path / "external-evidence",
        run_id=run_id,
        preflight=_preflight(tmp_path),
        invoker=invoker,
    )
    return AdapterGF1Client(
        adapter,
        send_authorized=True,
        temp_root=tmp_path / "external-evidence",
        run_id=run_id,
        concurrency_profile={
            "global": 20,
            "probe": 10,
            "gen": 10,
            "batch_size": 10,
        },
    )


def _configure_budget(state: StateStore, run_id: str, total: int) -> None:
    state.configure_call_budget(
        run_id,
        budget_total=total,
        evaluation_plan_sha256="sha256:" + "a" * 64,
    )


def test_fake_subprocess_probe_gen_use_fixed_flags_schema_and_budget(
    tmp_path: Path,
    make_image,
) -> None:
    run_id = "codex-fake-probe-gen"
    invoker = FakeCodexInvoker()
    source = make_image(tmp_path / "source.jpg")
    with StateStore(tmp_path / "state.sqlite3") as state:
        _configure_budget(state, run_id, 2)
        client = _client(tmp_path, state, invoker, run_id=run_id)

        async def execute() -> tuple[list[dict[str, Any]], dict[str, str]]:
            probe = await client.probe(
                source,
                system_prompt="Probe system",
                user_prompt="Probe user",
                prompt_version="fixture-v1",
            )
            generated = await client.generate(
                source,
                system_prompt="Gen system",
                user_prompt="Gen user",
                prompt_version="fixture-v1",
            )
            return probe, generated

        probe, generated = asyncio.run(execute())
        summary = state.call_budget_summary(run_id)

    assert probe == []
    assert generated["title"] == "Fixture title"
    assert summary["budget_used"] == 2
    assert summary["budget_reserved"] == 0
    assert summary["calls_by_stage"] == {"gen": 1, "probe": 1}
    assert len(invoker.calls) == 2
    for call in invoker.calls:
        argv = call["argv"]
        assert argv[1:4] == ["--ask-for-approval", "never", "exec"]
        assert "--ephemeral" in argv
        assert "--ignore-user-config" in argv
        assert "--ignore-rules" in argv
        assert _argument(argv, "--sandbox") == "read-only"
        assert "--skip-git-repo-check" in argv
        assert _argument(argv, "--model") == "gpt-5.6-terra"
        assert _argument(argv, "--config") == "model_reasoning_effort='high'"
        assert "--image" in argv
        assert Path(_argument(argv, "--image")) != source
        assert "--output-schema" in argv
        assert "--output-last-message" in argv
        assert argv[-2:] == ["--json", "-"]
        assert call["timeout_seconds"] == 180.0


def test_fake_subprocess_polish_is_text_only(tmp_path: Path) -> None:
    run_id = "codex-fake-polish"
    invoker = FakeCodexInvoker()
    with StateStore(tmp_path / "state.sqlite3") as state:
        _configure_budget(state, run_id, 1)
        client = _client(tmp_path, state, invoker, run_id=run_id)
        result = asyncio.run(
            client.polish(
                system_prompt="Polish system",
                user_prompt="Polish user",
                prompt_version="fixture-v1",
            )
        )
        summary = state.call_budget_summary(run_id)

    assert result["caption_en"] == "Fixture English caption."
    assert "--image" not in invoker.calls[0]["argv"]
    assert summary["budget_used"] == 1


def test_failed_process_is_not_retried_and_reservation_closes(
    tmp_path: Path,
    make_image,
) -> None:
    run_id = "codex-no-retry"
    invoker = FakeCodexInvoker(exit_code=7)
    source = make_image(tmp_path / "source.jpg")
    with StateStore(tmp_path / "state.sqlite3") as state:
        _configure_budget(state, run_id, 1)
        client = _client(tmp_path, state, invoker, run_id=run_id)
        with pytest.raises(ProviderError, match="exited unsuccessfully"):
            asyncio.run(
                client.probe(
                    source,
                    system_prompt="Probe system",
                    user_prompt="Probe user",
                    prompt_version="fixture-v1",
                )
            )
        summary = state.call_budget_summary(run_id)

    assert len(invoker.calls) == 1
    assert summary["budget_used"] == 1
    assert summary["budget_reserved"] == 0


def test_strict_json_rejects_additional_fields(tmp_path: Path, make_image) -> None:
    run_id = "codex-strict-json"
    invoker = FakeCodexInvoker(extra_field=True)
    source = make_image(tmp_path / "source.jpg")
    with StateStore(tmp_path / "state.sqlite3") as state:
        _configure_budget(state, run_id, 1)
        client = _client(tmp_path, state, invoker, run_id=run_id)
        with pytest.raises(ProviderProtocolError, match="strict JSON"):
            asyncio.run(
                client.probe(
                    source,
                    system_prompt="Probe system",
                    user_prompt="Probe user",
                    prompt_version="fixture-v1",
                )
            )
        summary = state.call_budget_summary(run_id)

    assert len(invoker.calls) == 1
    assert summary["budget_used"] == 1


def test_default_ten_probe_concurrency_reaches_ten_subprocesses(
    tmp_path: Path,
    make_image,
) -> None:
    run_id = "codex-ten-concurrency"
    invoker = FakeCodexInvoker(delay=0.03)
    sources = [
        make_image(tmp_path / "sources" / f"source-{index}.jpg", color=(index, 40, 80))
        for index in range(10)
    ]
    with StateStore(tmp_path / "state.sqlite3") as state:
        _configure_budget(state, run_id, 10)
        client = _client(tmp_path, state, invoker, run_id=run_id)

        async def execute() -> list[list[dict[str, Any]]]:
            semaphore = asyncio.Semaphore(10)

            async def one(path: Path) -> list[dict[str, Any]]:
                async with semaphore:
                    return await client.probe(
                        path,
                        system_prompt="Probe system",
                        user_prompt="Probe user",
                        prompt_version="fixture-v1",
                    )

            return await asyncio.gather(*(one(path) for path in sources))

        results = asyncio.run(execute())
        summary = state.call_budget_summary(run_id)

    assert results == [[] for _ in range(10)]
    assert invoker.maximum_active == 10
    assert len(invoker.calls) == 10
    assert summary["budget_used"] == 10
    assert summary["budget_reserved"] == 0
