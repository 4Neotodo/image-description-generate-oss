"""Isolated Codex CLI adapter using cached ChatGPT OAuth state.

The adapter never reads or copies the login cache.  It invokes the official CLI
with fixed non-interactive safety flags, one subprocess per provider call, and
the same persistent call-budget boundary used by HTTP providers.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .provider_factory import ProviderFactorySpec
from .provider_identity import (
    AdapterIdentity,
    RequestIdentity,
    build_request_identity,
    sha256_canonical,
)
from .providers import (
    ProviderCapabilities,
    ProviderError,
    ProviderProtocolError,
    ProviderResponse,
    ProviderTimeoutError,
)


CODEX_CLI_ADAPTER_VERSION = "imgdesc-codex-cli-adapter-v0.1"
CODEX_CLI_REQUEST_SCHEMA_VERSION = "imgdesc-codex-cli-request-v0.1"
_REQUEST_SHAPE = {
    "command": "codex exec",
    "prompt_transport": "stdin",
    "vision_transport": "--image upload-derivative",
    "structured_output": "--output-schema and --output-last-message",
    "event_stream": "--json",
}
_REQUIRED_TOP_LEVEL_FLAGS = ("--ask-for-approval",)
_REQUIRED_EXEC_FLAGS = (
    "--ephemeral",
    "--ignore-user-config",
    "--ignore-rules",
    "--sandbox",
    "--skip-git-repo-check",
    "--cd",
    "--model",
    "--image",
    "--output-schema",
    "--output-last-message",
    "--json",
)
_VERSION = re.compile(r"(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)")
_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")


class CodexCLIError(RuntimeError):
    pass


class CodexCallBudget(Protocol):
    def reserve_call(
        self,
        *,
        run_id: str,
        asset_id: str,
        stage: str,
        attempt: int,
        request_identity_sha256: str,
    ) -> Any: ...

    def mark_used(self, reservation: Any) -> None: ...


@dataclass(frozen=True)
class CodexCLIPreflight:
    executable: Path
    version: str
    executable_sha256: str
    auth_method: str = "cached_chatgpt_login"


@dataclass(frozen=True)
class CodexInvocationResult:
    exit_code: int
    stdout: bytes
    stderr: bytes
    timed_out: bool
    process_started: bool
    latency_ms: int


CodexInvoker = Callable[
    [Sequence[str], bytes, Path, float],
    Awaitable[CodexInvocationResult],
]


@dataclass(frozen=True)
class _TransportMarker:
    identity: Mapping[str, Any]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _safe_component(value: str, *, fallback: str) -> str:
    cleaned = _SAFE_COMPONENT.sub("_", value).strip("._")
    return (cleaned or fallback)[:96]


def _run_local_check(argv: Sequence[str]) -> tuple[int, str]:
    try:
        result = subprocess.run(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=15,
            check=False,
            creationflags=(
                subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            ),
        )
    except (OSError, subprocess.SubprocessError):
        return -1, ""
    output = result.stdout + b"\n" + result.stderr
    return result.returncode, output.decode("utf-8", errors="replace")


def _candidate_executables() -> list[Path]:
    candidates: list[Path] = []
    discovered = shutil.which("codex")
    if discovered:
        candidates.append(Path(discovered))
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        binary_root = Path(local_app_data) / "OpenAI" / "Codex" / "bin"
        candidates.extend(binary_root.glob("*/codex.exe"))
        candidates.append(binary_root / "codex.exe")
    unique: dict[str, Path] = {}
    for candidate in candidates:
        try:
            if candidate.is_file():
                unique[str(candidate.resolve()).casefold()] = candidate.resolve()
        except OSError:
            continue
    return list(unique.values())


def discover_codex_cli() -> CodexCLIPreflight:
    """Find a callable official CLI and verify flags plus ChatGPT login status."""

    accepted: list[tuple[tuple[int, int, int], int, CodexCLIPreflight]] = []
    for candidate in _candidate_executables():
        version_exit, version_output = _run_local_check([str(candidate), "--version"])
        match = _VERSION.search(version_output)
        if version_exit != 0 or match is None:
            continue
        top_exit, top_help = _run_local_check([str(candidate), "--help"])
        exec_exit, exec_help = _run_local_check([str(candidate), "exec", "--help"])
        login_exit, login_output = _run_local_check(
            [str(candidate), "login", "status"]
        )
        if (
            top_exit != 0
            or exec_exit != 0
            or login_exit != 0
            or any(flag not in top_help for flag in _REQUIRED_TOP_LEVEL_FLAGS)
            or any(flag not in exec_help for flag in _REQUIRED_EXEC_FLAGS)
            or "logged in using chatgpt" not in login_output.casefold()
        ):
            continue
        version_tuple = tuple(
            int(match.group(name)) for name in ("major", "minor", "patch")
        )
        try:
            modified_ns = candidate.stat().st_mtime_ns
            executable_sha256 = _sha256_path(candidate)
        except OSError:
            continue
        accepted.append(
            (
                version_tuple,
                modified_ns,
                CodexCLIPreflight(
                    executable=candidate,
                    version=version_output.strip().splitlines()[0],
                    executable_sha256=executable_sha256,
                ),
            )
        )
    if not accepted:
        raise CodexCLIError(
            "no callable Codex CLI with required flags and cached ChatGPT login was found"
        )
    accepted.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return accepted[0][2]


async def invoke_codex_subprocess(
    argv: Sequence[str],
    prompt: bytes,
    cwd: Path,
    timeout_seconds: float,
) -> CodexInvocationResult:
    """Run exactly one Codex subprocess; timeout/cancellation always kills it."""

    started = time.perf_counter()
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=os.environ.copy(),
        creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0),
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(prompt),
            timeout=timeout_seconds,
        )
        timed_out = False
    except TimeoutError:
        process.kill()
        stdout, stderr = await process.communicate()
        timed_out = True
    except asyncio.CancelledError:
        process.kill()
        await process.communicate()
        raise
    return CodexInvocationResult(
        exit_code=int(process.returncode or 0),
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        process_started=True,
        latency_ms=round((time.perf_counter() - started) * 1000),
    )


def _jsonl_summary(payload: bytes) -> dict[str, Any]:
    event_types: dict[str, int] = {}
    line_count = 0
    for raw_line in payload.decode("utf-8", errors="replace").splitlines():
        if not raw_line.strip():
            continue
        line_count += 1
        try:
            item = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise CodexCLIError("Codex event stream contained non-JSON output") from exc
        event_type = (
            str(item.get("type", "<missing>"))
            if isinstance(item, Mapping)
            else "<non-object>"
        )
        event_types[event_type] = event_types.get(event_type, 0) + 1
    if line_count == 0:
        raise CodexCLIError("Codex event stream was empty")
    return {"line_count": line_count, "event_types": event_types}


def _validate_schema_subset(value: Any, schema: Mapping[str, Any], path: str = "$") -> None:
    """Validate the JSON-Schema subset used by the frozen GF1 contracts."""

    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(value, Mapping):
            raise CodexCLIError(f"{path} must be an object")
        required = {str(item) for item in schema.get("required", [])}
        missing = required - set(value)
        if missing:
            raise CodexCLIError(f"{path} is missing required fields")
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            raise CodexCLIError(f"{path} schema properties are invalid")
        if schema.get("additionalProperties") is False and set(value) - set(properties):
            raise CodexCLIError(f"{path} contains additional fields")
        for name, item in value.items():
            item_schema = properties.get(name)
            if isinstance(item_schema, Mapping):
                _validate_schema_subset(item, item_schema, f"{path}.{name}")
        return
    if expected_type == "array":
        if not isinstance(value, list):
            raise CodexCLIError(f"{path} must be an array")
        maximum = schema.get("maxItems")
        if isinstance(maximum, int) and len(value) > maximum:
            raise CodexCLIError(f"{path} exceeds maxItems")
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(value):
                _validate_schema_subset(item, item_schema, f"{path}[{index}]")
        return
    if expected_type == "string":
        if not isinstance(value, str):
            raise CodexCLIError(f"{path} must be a string")
        minimum = schema.get("minLength")
        if isinstance(minimum, int) and len(value) < minimum:
            raise CodexCLIError(f"{path} is shorter than minLength")
        return
    if expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CodexCLIError(f"{path} must be a number")
        if "minimum" in schema and value < schema["minimum"]:
            raise CodexCLIError(f"{path} is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise CodexCLIError(f"{path} is above maximum")


class CodexCLIAdapter:
    """One-shot Codex CLI adapter with no HTTP URL or API-key surface."""

    name = "codex_cli"
    protocol = "codex_exec"
    is_mock = False
    capabilities = ProviderCapabilities(
        supports_vision=True,
        supports_structured_output=True,
        supports_retry=False,
        structured_output_mode="native_schema",
    )

    def __init__(
        self,
        spec: ProviderFactorySpec,
        *,
        budget: CodexCallBudget,
        temp_root: str | Path | None,
        run_id: str,
        preflight: CodexCLIPreflight | None = None,
        invoker: CodexInvoker = invoke_codex_subprocess,
    ) -> None:
        if spec.provider != self.name or spec.transport_config is not None:
            raise ValueError("CodexCLIAdapter requires an isolated Codex CLI spec")
        if spec.retry_attempts != 1:
            raise ValueError("Codex CLI automatic retry must remain disabled")
        if not run_id.strip():
            raise ValueError("Codex CLI runtime requires an explicit run_id")
        self.spec = spec
        self.model = spec.model_id
        self.budget = budget
        self.run_id = run_id
        self.preflight = preflight or discover_codex_cli()
        self.invoker = invoker
        root = (
            Path(temp_root)
            if temp_root is not None
            else Path(tempfile.gettempdir()) / "image-description-generate"
        )
        self.temp_root = root / "c"
        self.temp_root.mkdir(parents=True, exist_ok=True)
        transport_identity = {
            "transport_version": "imgdesc-codex-cli-subprocess-v0.1",
            "network_enabled": True,
            "executable_sha256": self.preflight.executable_sha256,
            "cli_version": self.preflight.version,
            "auth_method": self.preflight.auth_method,
            "auth_cache_parsed": False,
            "session": "ephemeral",
            "sandbox": "read-only",
            "approval_policy": "never",
            "ignore_user_config": True,
            "ignore_rules": True,
            "skip_git_repo_check": True,
        }
        self.transport = _TransportMarker(transport_identity)
        self.adapter_identity = AdapterIdentity(
            provider=self.name,
            protocol=self.protocol,
            api_primitive="exec",
            base_url="",
            resolved_endpoint="",
            adapter_version=CODEX_CLI_ADAPTER_VERSION,
            model_id=self.model,
            structured_output_mode="native_schema",
            thinking_config={"reasoning_effort": spec.reasoning_effort},
            max_output_tokens=0,
            timeout_seconds=spec.timeout_seconds,
            retry_attempts=1,
            runtime_retry_attempts_max=1,
            non_secret_header_identity={
                "header_names": [],
                "secret_header_names": [],
                "non_secret_values": {},
            },
            request_schema_version=CODEX_CLI_REQUEST_SCHEMA_VERSION,
            request_schema_sha256=sha256_canonical(_REQUEST_SHAPE),
            transport_identity=transport_identity,
            provider_factory_config_sha256=spec.config_identity_sha256,
        )

    def build_request_identity(self, request: Any) -> RequestIdentity:
        schema = request.response_schema
        if not isinstance(schema, Mapping) or not schema:
            raise CodexCLIError("Codex CLI request requires a response schema")
        if not str(request.response_schema_version).strip():
            raise CodexCLIError("Codex CLI response schema version is missing")
        return build_request_identity(
            adapter=self.adapter_identity,
            asset_id=request.asset_id,
            stage=request.stage,
            mode=request.mode,
            prompt_version=request.prompt_version,
            system_prompt=request.system_prompt,
            user_prompt=request.user_prompt,
            response_schema_version=request.response_schema_version,
            response_schema_sha256=sha256_canonical(dict(schema)),
            image_preparation_profile=request.image_preparation_profile,
            image_sha256=request.image_sha256,
            media_mime=request.media_mime,
            source_sha256=request.source_sha256,
            upload_byte_length=request.upload_byte_length,
            image_encoder_identity=request.image_encoder_identity,
            concurrency_profile=request.concurrency_profile,
            sample_manifest_sha256=request.sample_manifest_sha256,
            retry_attempts=request.retry_attempts,
            runtime_retry_attempts_max=request.runtime_retry_attempts_max,
        )

    def _invocation_directory(self, request: Any) -> Path:
        asset = request.asset_id.removeprefix("sha256:")[:12]
        run_digest = hashlib.sha256(self.run_id.encode("utf-8")).hexdigest()[:8]
        stage = str(request.stage).strip().casefold()[:1] or "s"
        return (
            self.temp_root
            / f"r-{run_digest}"
            / _safe_component(asset, fallback="asset")
            / _safe_component(stage, fallback="s")
            / f"{int(request.call_attempt):03d}"
        )

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    async def request(self, request: Any) -> ProviderResponse:
        if int(request.call_attempt) < 1:
            raise CodexCLIError("Codex CLI call attempt must be positive")
        schema = request.response_schema
        if not isinstance(schema, Mapping):
            raise CodexCLIError("Codex CLI response schema is invalid")
        image_path = Path(request.image_path) if request.image_path is not None else None
        if image_path is not None and not image_path.is_file():
            raise FileNotFoundError(image_path)
        identity = self.build_request_identity(request)
        invocation_dir = self._invocation_directory(request)
        invocation_dir.mkdir(parents=True, exist_ok=False)
        schema_path = invocation_dir / "output.schema.json"
        final_path = invocation_dir / "final.json"
        prompt_path = invocation_dir / "prompt.txt"
        stdout_path = invocation_dir / "stdout.jsonl"
        stderr_path = invocation_dir / "stderr.txt"
        prompt = (
            str(request.system_prompt).rstrip()
            + "\n\n"
            + str(request.user_prompt).lstrip()
        ).encode("utf-8")
        self._write_json(schema_path, dict(schema))
        prompt_path.write_bytes(prompt)
        argv = [
            str(self.preflight.executable),
            "--ask-for-approval",
            "never",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--cd",
            str(invocation_dir),
            "--model",
            self.model,
            "--config",
            f"model_reasoning_effort='{self.spec.reasoning_effort}'",
        ]
        if image_path is not None:
            argv.extend(["--image", str(image_path)])
        argv.extend(
            [
                "--output-schema",
                str(schema_path),
                "--output-last-message",
                str(final_path),
                "--json",
                "-",
            ]
        )
        self._write_json(
            invocation_dir / "command.json",
            {
                "argv": argv,
                "command_contains_credentials": False,
                "automatic_retry": 0,
                "request_identity_sha256": identity.identity_sha256,
            },
        )

        started_at = _utc_now()
        reservation = self.budget.reserve_call(
            run_id=request.run_id,
            asset_id=request.asset_id,
            stage=request.stage,
            attempt=request.call_attempt,
            request_identity_sha256=identity.identity_sha256,
        )
        try:
            result = await self.invoker(
                argv,
                prompt,
                invocation_dir,
                self.spec.timeout_seconds,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            finished_at = _utc_now()
            self._write_json(
                invocation_dir / "invocation.json",
                {
                    "process_started": False,
                    "error_class": type(exc).__name__,
                    "started_at": started_at,
                    "finished_at": finished_at,
                },
            )
            raise ProviderError(
                "Codex CLI subprocess could not be started",
                provider_error_identity={"failure_stage": "process_start"},
                request_identity=identity,
                provider=self.name,
                protocol=self.protocol,
                model_id=self.model,
                started_at=started_at,
                finished_at=finished_at,
                transport_attempted=False,
            ) from exc
        finally:
            self.budget.mark_used(reservation)

        finished_at = _utc_now()
        stdout_path.write_bytes(result.stdout)
        stderr_path.write_bytes(result.stderr)
        invocation_record = {
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "process_started": result.process_started,
            "latency_ms": result.latency_ms,
            "started_at": started_at,
            "finished_at": finished_at,
            "stdout_sha256": _sha256_path(stdout_path),
            "stderr_sha256": _sha256_path(stderr_path),
            "final_exists": final_path.is_file(),
        }
        self._write_json(invocation_dir / "invocation.json", invocation_record)
        if result.timed_out:
            raise ProviderTimeoutError(
                "Codex CLI invocation exceeded the hard timeout",
                provider_error_identity={"timed_out": True},
                request_identity=identity,
                provider=self.name,
                protocol=self.protocol,
                model_id=self.model,
                started_at=started_at,
                finished_at=finished_at,
                latency_ms=result.latency_ms,
                raw_response_bytes=result.stdout,
                transport_attempted=result.process_started,
            )
        if result.exit_code != 0:
            raise ProviderError(
                "Codex CLI invocation exited unsuccessfully",
                provider_error_identity={"exit_code": result.exit_code},
                request_identity=identity,
                provider=self.name,
                protocol=self.protocol,
                model_id=self.model,
                started_at=started_at,
                finished_at=finished_at,
                latency_ms=result.latency_ms,
                raw_response_bytes=result.stdout,
                transport_attempted=result.process_started,
            )
        try:
            jsonl_summary = _jsonl_summary(result.stdout)
            if not final_path.is_file():
                raise CodexCLIError("Codex CLI did not create the final JSON file")
            final_bytes = final_path.read_bytes()
            parsed = json.loads(final_bytes.decode("utf-8"))
            if not isinstance(parsed, Mapping):
                raise CodexCLIError("Codex CLI final value must be a JSON object")
            _validate_schema_subset(parsed, schema)
        except (CodexCLIError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderProtocolError(
                "Codex CLI output failed strict JSON validation",
                provider_error_identity={"validation": "strict_json_failed"},
                request_identity=identity,
                provider=self.name,
                protocol=self.protocol,
                model_id=self.model,
                started_at=started_at,
                finished_at=finished_at,
                latency_ms=result.latency_ms,
                raw_response_bytes=(final_path.read_bytes() if final_path.is_file() else b""),
                transport_attempted=True,
            ) from exc
        invocation_record["jsonl_summary"] = jsonl_summary
        invocation_record["final_sha256"] = _sha256_path(final_path)
        invocation_record["strict_json_valid"] = True
        self._write_json(invocation_dir / "invocation.json", invocation_record)
        return ProviderResponse(
            request_identity=identity,
            provider=self.name,
            protocol=self.protocol,
            model_id=self.model,
            parsed_payload=dict(parsed),
            raw_text_or_structured_value=dict(parsed),
            http_status=0,
            finish_reason="codex_exec_exit_0",
            usage_metadata={"jsonl_event_count": jsonl_summary["line_count"]},
            model_version=self.model,
            response_id="",
            latency_ms=result.latency_ms,
            provider_error_identity=None,
            started_at=started_at,
            finished_at=finished_at,
            raw_response_bytes=final_bytes,
        )
