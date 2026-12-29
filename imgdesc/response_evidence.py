"""原始 Provider HTTP response 的本地文件证据闭包。"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RAW_RESPONSE_EVIDENCE_VERSION = "imgdesc-raw-response-evidence-v0.1"
_SAFE_RUN = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_STAGE = re.compile(r"^[a-z0-9_-]+$")


class RawResponseEvidenceError(OSError):
    pass


@dataclass(frozen=True)
class RawResponseEvidenceWriter:
    root: Path

    def write(
        self,
        *,
        run_id: str,
        asset_id: str,
        stage: str,
        attempt: int,
        body: bytes,
    ) -> dict[str, Any]:
        if not _SAFE_RUN.fullmatch(run_id):
            raise RawResponseEvidenceError("raw evidence run identity is unsafe")
        asset_digest = asset_id.removeprefix("sha256:")
        if len(asset_digest) != 64 or any(char not in "0123456789abcdef" for char in asset_digest):
            raise RawResponseEvidenceError("raw evidence asset identity is unsafe")
        if not _SAFE_STAGE.fullmatch(stage) or attempt < 1:
            raise RawResponseEvidenceError("raw evidence stage or attempt is unsafe")
        if not isinstance(body, bytes):
            raise RawResponseEvidenceError("raw evidence body must be bytes")

        relative = Path(
            f"{run_id}__{asset_digest}__{stage}__attempt-{attempt:03d}.response.bin"
        )
        try:
            return self._persist(relative=relative, body=body)
        except RawResponseEvidenceError:
            raise
        except OSError as exc:
            raise RawResponseEvidenceError(
                "raw response evidence could not be persisted"
            ) from exc

    def _persist(self, *, relative: Path, body: bytes) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        destination = self.root / relative
        digest = "sha256:" + hashlib.sha256(body).hexdigest()
        if destination.exists():
            existing = destination.read_bytes()
            if existing != body:
                raise RawResponseEvidenceError(
                    "raw evidence identity already exists with different bytes"
                )
        else:
            handle, temp_name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=self.root
            )
            os.close(handle)
            temp_path = Path(temp_name)
            try:
                temp_path.write_bytes(body)
                os.replace(temp_path, destination)
            finally:
                temp_path.unlink(missing_ok=True)
        return {
            "raw_response_evidence_version": RAW_RESPONSE_EVIDENCE_VERSION,
            "raw_response_relative_path": relative.as_posix(),
            "raw_response_byte_length": len(body),
            "raw_response_sha256": digest,
            "raw_response_write_status": "written",
        }
