"""SQLite checkpoint：执行状态与人工审核状态分离。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .manifest import Manifest
from .provider_identity import sha256_canonical

CALL_BUDGET_VERSION = "imgdesc-call-budget-v0.1"
_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateError(RuntimeError):
    pass


class StateStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=30.0)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self.connection.execute("PRAGMA busy_timeout = 30000")
        self._create_schema()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "StateStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                manifest_id TEXT NOT NULL,
                manifest_root TEXT NOT NULL,
                mode TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                run_identity_json TEXT NOT NULL DEFAULT '',
                forced INTEGER NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS run_assets (
                run_id TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                primary_path TEXT NOT NULL,
                aliases_json TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                error_code TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                processed_path TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, asset_id),
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS reviews (
                run_id TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                approved INTEGER NOT NULL,
                overrides_json TEXT NOT NULL,
                notes TEXT NOT NULL,
                review_file_name TEXT NOT NULL DEFAULT '',
                review_file_sha256 TEXT NOT NULL DEFAULT '',
                imported_at TEXT NOT NULL,
                PRIMARY KEY (run_id, asset_id),
                FOREIGN KEY (run_id, asset_id)
                    REFERENCES run_assets(run_id, asset_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS provider_evidence (
                run_id TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                request_identity_sha256 TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (run_id, asset_id, stage, attempt),
                FOREIGN KEY (run_id, asset_id)
                    REFERENCES run_assets(run_id, asset_id) ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS call_budgets (
                run_id TEXT PRIMARY KEY,
                budget_version TEXT NOT NULL,
                evaluation_plan_sha256 TEXT NOT NULL,
                budget_total INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS provider_call_reservations (
                reservation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                request_identity_sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                reserved_at TEXT NOT NULL,
                used_at TEXT NOT NULL DEFAULT '',
                UNIQUE (run_id, asset_id, stage, attempt)
            );
            CREATE TABLE IF NOT EXISTS provider_failed_before_send (
                failure_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                asset_id TEXT NOT NULL,
                stage TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                error_class TEXT NOT NULL,
                error_signature TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(runs)").fetchall()
        }
        if "manifest_root" not in columns:
            self.connection.execute(
                "ALTER TABLE runs ADD COLUMN manifest_root TEXT NOT NULL DEFAULT ''"
            )
        if "run_identity_json" not in columns:
            self.connection.execute(
                "ALTER TABLE runs ADD COLUMN run_identity_json TEXT NOT NULL DEFAULT ''"
            )
        review_columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(reviews)").fetchall()
        }
        if "review_file_name" not in review_columns:
            self.connection.execute(
                "ALTER TABLE reviews ADD COLUMN review_file_name TEXT NOT NULL DEFAULT ''"
            )
        if "review_file_sha256" not in review_columns:
            self.connection.execute(
                "ALTER TABLE reviews ADD COLUMN review_file_sha256 TEXT NOT NULL DEFAULT ''"
            )
        self._has_legacy_review_source = "source_file" in review_columns
        self.connection.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def create_run(
        self,
        *,
        run_id: str,
        manifest_id: str,
        manifest_root: str,
        mode: str,
        provider: str,
        model: str,
        prompt_version: str,
        run_identity: dict[str, Any],
        forced: bool,
    ) -> None:
        now = _now()
        try:
            with self.connection:
                self.connection.execute(
                    """
                    INSERT INTO runs
                        (run_id, manifest_id, manifest_root, mode, provider, model, prompt_version,
                         run_identity_json, forced, status, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)
                    """,
                    (
                        run_id,
                        manifest_id,
                        manifest_root,
                        mode,
                        provider,
                        model,
                        prompt_version,
                        json.dumps(run_identity, ensure_ascii=False, sort_keys=True),
                        int(forced),
                        now,
                        now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise StateError(f"run already exists: {run_id}") from exc

    def seed_assets(self, run_id: str, manifest: Manifest) -> None:
        now = _now()
        rows = [
            (
                run_id,
                asset.asset_id,
                asset.primary_path,
                json.dumps(asset.aliases, ensure_ascii=False),
                now,
            )
            for asset in manifest.assets
        ]
        with self.connection:
            self.connection.executemany(
                """
                INSERT OR IGNORE INTO run_assets
                    (run_id, asset_id, primary_path, aliases_json, status, updated_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                rows,
            )

    def mark_run(self, run_id: str, status: str) -> None:
        with self.connection:
            self.connection.execute(
                "UPDATE runs SET status = ?, updated_at = ? WHERE run_id = ?",
                (status, _now(), run_id),
            )

    def mark_running(self, run_id: str, asset_id: str) -> None:
        with self.connection:
            self.connection.execute(
                """
                UPDATE run_assets
                SET status = 'running', attempts = attempts + 1,
                    error_code = '', error_message = '', updated_at = ?
                WHERE run_id = ? AND asset_id = ?
                """,
                (_now(), run_id, asset_id),
            )

    def record_result(
        self,
        run_id: str,
        asset_id: str,
        result: dict[str, Any],
        *,
        status: str,
        processed_path: str,
    ) -> None:
        if status not in {"success", "review_required"}:
            raise StateError(f"invalid completed status: {status}")
        with self.connection:
            self.connection.execute(
                """
                UPDATE run_assets
                SET status = ?, result_json = ?, error_code = '', error_message = '',
                    processed_path = ?, updated_at = ?
                WHERE run_id = ? AND asset_id = ?
                """,
                (
                    status,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    processed_path,
                    _now(),
                    run_id,
                    asset_id,
                ),
            )

    def record_failure(
        self,
        run_id: str,
        asset_id: str,
        *,
        code: str,
        message: str,
    ) -> None:
        with self.connection:
            self.connection.execute(
                """
                UPDATE run_assets
                SET status = 'failed', result_json = NULL, error_code = ?,
                    error_message = ?, processed_path = '', updated_at = ?
                WHERE run_id = ? AND asset_id = ?
                """,
                (code, message, _now(), run_id, asset_id),
            )

    def asset_rows(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM run_assets WHERE run_id = ? ORDER BY asset_id", (run_id,)
        ).fetchall()
        output: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["aliases"] = json.loads(item.pop("aliases_json"))
            item["result"] = json.loads(item["result_json"]) if item["result_json"] else None
            output.append(item)
        return output

    def completed_asset_ids(self, run_id: str) -> set[str]:
        rows = self.connection.execute(
            """
            SELECT asset_id FROM run_assets
            WHERE run_id = ? AND status IN ('success', 'review_required')
            """,
            (run_id,),
        ).fetchall()
        return {row["asset_id"] for row in rows}

    def summary(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if run is None:
            raise StateError(f"unknown run: {run_id}")
        counts = Counter(row["status"] for row in self.asset_rows(run_id))
        return {
            "run_id": run_id,
            "run_status": run["status"],
            "manifest_id": run["manifest_id"],
            "mode": run["mode"],
            "provider": run["provider"],
            "model": run["model"],
            "run_identity": (
                json.loads(run["run_identity_json"]) if run["run_identity_json"] else None
            ),
            "counts": dict(sorted(counts.items())),
        }

    def configure_call_budget(
        self,
        run_id: str,
        *,
        budget_total: int,
        evaluation_plan_sha256: str,
    ) -> None:
        if budget_total < 0:
            raise StateError("call budget total must not be negative")
        if not _SHA256.fullmatch(evaluation_plan_sha256):
            raise StateError("evaluation plan identity must be SHA-256")
        with self.connection:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO call_budgets
                    (run_id, budget_version, evaluation_plan_sha256, budget_total, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    CALL_BUDGET_VERSION,
                    evaluation_plan_sha256,
                    budget_total,
                    _now(),
                ),
            )
        row = self.connection.execute(
            "SELECT * FROM call_budgets WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            raise StateError("call budget was not created")
        if (
            row["budget_version"] != CALL_BUDGET_VERSION
            or row["evaluation_plan_sha256"] != evaluation_plan_sha256
            or row["budget_total"] != budget_total
        ):
            raise StateError("existing call budget identity mismatch")

    def next_provider_attempt(self, run_id: str, asset_id: str, stage: str) -> int:
        row = self.connection.execute(
            """
            SELECT COALESCE(MAX(attempt), 0) AS maximum_attempt
            FROM (
                SELECT attempt FROM provider_evidence
                WHERE run_id = ? AND asset_id = ? AND stage = ?
                UNION ALL
                SELECT attempt FROM provider_call_reservations
                WHERE run_id = ? AND asset_id = ? AND stage = ?
            )
            """,
            (run_id, asset_id, stage, run_id, asset_id, stage),
        ).fetchone()
        return int(row["maximum_attempt"]) + 1

    def reserve_provider_call(
        self,
        *,
        run_id: str,
        asset_id: str,
        stage: str,
        attempt: int,
        request_identity_sha256: str,
    ) -> dict[str, Any]:
        if attempt < 1:
            raise StateError("provider call attempt must be positive")
        if not _SHA256.fullmatch(request_identity_sha256):
            raise StateError("provider call request identity must be SHA-256")
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            budget = self.connection.execute(
                "SELECT budget_total FROM call_budgets WHERE run_id = ?", (run_id,)
            ).fetchone()
            if budget is None:
                raise StateError("provider call budget is not configured")
            consumed = self.connection.execute(
                """
                SELECT COUNT(*) AS count FROM provider_call_reservations
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()["count"]
            if int(consumed) >= int(budget["budget_total"]):
                raise StateError("provider call budget exhausted before send")
            cursor = self.connection.execute(
                """
                INSERT INTO provider_call_reservations
                    (run_id, asset_id, stage, attempt, request_identity_sha256,
                     status, reserved_at)
                VALUES (?, ?, ?, ?, ?, 'reserved', ?)
                """,
                (
                    run_id,
                    asset_id,
                    stage,
                    attempt,
                    request_identity_sha256,
                    _now(),
                ),
            )
            reservation_id = int(cursor.lastrowid)
            self.connection.commit()
        except Exception as exc:
            if self.connection.in_transaction:
                self.connection.rollback()
            if isinstance(exc, StateError):
                raise
            if isinstance(exc, sqlite3.IntegrityError):
                raise StateError("provider call attempt identity already reserved") from exc
            raise
        return {
            "reservation_id": reservation_id,
            "run_id": run_id,
            "asset_id": asset_id,
            "stage": stage,
            "attempt": attempt,
            "request_identity_sha256": request_identity_sha256,
        }

    def mark_provider_call_used(self, reservation_id: int) -> None:
        with self.connection:
            row = self.connection.execute(
                """
                SELECT status FROM provider_call_reservations
                WHERE reservation_id = ?
                """,
                (reservation_id,),
            ).fetchone()
            if row is None:
                raise StateError("unknown provider call reservation")
            if row["status"] == "used":
                return
            if row["status"] != "reserved":
                raise StateError("provider call reservation has an invalid status")
            self.connection.execute(
                """
                UPDATE provider_call_reservations
                SET status = 'used', used_at = ?
                WHERE reservation_id = ?
                """,
                (_now(), reservation_id),
            )

    def record_failed_before_send(
        self,
        *,
        run_id: str,
        asset_id: str,
        stage: str,
        attempt: int,
        error_class: str,
        error_identity: dict[str, Any] | None = None,
    ) -> None:
        signature = sha256_canonical(
            {"error_class": error_class, "error_identity": dict(error_identity or {})}
        )
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO provider_failed_before_send
                    (run_id, asset_id, stage, attempt, error_class,
                     error_signature, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, asset_id, stage, attempt, error_class, signature, _now()),
            )

    def call_budget_summary(self, run_id: str) -> dict[str, Any]:
        budget = self.connection.execute(
            "SELECT * FROM call_budgets WHERE run_id = ?", (run_id,)
        ).fetchone()
        if budget is None:
            raise StateError("provider call budget is not configured")
        status_rows = self.connection.execute(
            """
            SELECT status, COUNT(*) AS count
            FROM provider_call_reservations
            WHERE run_id = ?
            GROUP BY status
            """,
            (run_id,),
        ).fetchall()
        status_counts = {row["status"]: int(row["count"]) for row in status_rows}
        stage_rows = self.connection.execute(
            """
            SELECT stage, attempt, COUNT(*) AS count
            FROM provider_call_reservations
            WHERE run_id = ?
            GROUP BY stage, attempt
            ORDER BY stage, attempt
            """,
            (run_id,),
        ).fetchall()
        calls_by_stage: dict[str, int] = {}
        calls_by_attempt: dict[str, dict[str, int]] = {}
        for row in stage_rows:
            stage = str(row["stage"])
            count = int(row["count"])
            calls_by_stage[stage] = calls_by_stage.get(stage, 0) + count
            calls_by_attempt.setdefault(stage, {})[str(row["attempt"])] = count
        reserved = status_counts.get("reserved", 0)
        used = status_counts.get("used", 0)
        total = int(budget["budget_total"])
        failed_before_send = self.connection.execute(
            """
            SELECT COUNT(*) AS count FROM provider_failed_before_send
            WHERE run_id = ?
            """,
            (run_id,),
        ).fetchone()["count"]
        return {
            "budget_version": budget["budget_version"],
            "evaluation_plan_sha256": budget["evaluation_plan_sha256"],
            "budget_total": total,
            "budget_reserved": reserved,
            "budget_used": used,
            "budget_remaining": total - reserved - used,
            "failed_before_send": int(failed_before_send),
            "calls_by_stage": calls_by_stage,
            "calls_by_attempt": calls_by_attempt,
        }

    def save_review(
        self,
        *,
        run_id: str,
        asset_id: str,
        approved: bool,
        overrides: dict[str, str],
        notes: str,
        landmark_decision: str,
        resolved_landmark: str,
        review_file_name: str,
        review_file_sha256: str,
        imported_at: str,
    ) -> None:
        stored_overrides = {
            **overrides,
            "landmark_decision": landmark_decision,
            "resolved_landmark": resolved_landmark,
        }
        values = (
            run_id,
            asset_id,
            int(approved),
            json.dumps(stored_overrides, ensure_ascii=False, sort_keys=True),
            notes,
        )
        with self.connection:
            if self._has_legacy_review_source:
                self.connection.execute(
                    """
                    INSERT INTO reviews
                        (run_id, asset_id, approved, overrides_json, notes, source_file,
                         review_file_name, review_file_sha256, imported_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, asset_id) DO UPDATE SET
                        approved = excluded.approved,
                        overrides_json = excluded.overrides_json,
                        notes = excluded.notes,
                        source_file = excluded.source_file,
                        review_file_name = excluded.review_file_name,
                        review_file_sha256 = excluded.review_file_sha256,
                        imported_at = excluded.imported_at
                    """,
                    values
                    + (
                        review_file_name,
                        review_file_name,
                        review_file_sha256,
                        imported_at,
                    ),
                )
            else:
                self.connection.execute(
                    """
                    INSERT INTO reviews
                        (run_id, asset_id, approved, overrides_json, notes,
                         review_file_name, review_file_sha256, imported_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(run_id, asset_id) DO UPDATE SET
                        approved = excluded.approved,
                        overrides_json = excluded.overrides_json,
                        notes = excluded.notes,
                        review_file_name = excluded.review_file_name,
                        review_file_sha256 = excluded.review_file_sha256,
                        imported_at = excluded.imported_at
                    """,
                    values + (review_file_name, review_file_sha256, imported_at),
                )

    def reviews(self, run_id: str) -> dict[str, dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM reviews WHERE run_id = ?", (run_id,)
        ).fetchall()
        return {
            row["asset_id"]: {
                "approved": bool(row["approved"]),
                "overrides": {
                    key: value
                    for key, value in json.loads(row["overrides_json"]).items()
                    if key not in {"landmark_decision", "resolved_landmark"}
                },
                "landmark_decision": json.loads(row["overrides_json"]).get(
                    "landmark_decision", ""
                ),
                "resolved_landmark": json.loads(row["overrides_json"]).get(
                    "resolved_landmark", ""
                ),
                "notes": row["notes"],
                "review_file_name": row["review_file_name"]
                or (
                    Path(row["source_file"]).name
                    if "source_file" in row.keys()
                    else ""
                ),
                "review_file_sha256": row["review_file_sha256"],
                "imported_at": row["imported_at"],
            }
            for row in rows
        }

    def record_provider_evidence(self, run_id: str, evidence: dict[str, Any]) -> None:
        required = {
            "request_identity",
            "provider",
            "protocol",
            "asset_id",
            "stage",
            "attempt",
            "started_at",
            "finished_at",
            "latency_ms",
            "http_status",
            "finish_reason",
            "usage_metadata",
            "model_version",
            "response_id",
            "schema_validation_status",
            "error_class",
            "error_signature",
            "provider_error_identity",
            "transport_attempted",
            "raw_response_relative_path",
            "raw_response_byte_length",
            "raw_response_sha256",
            "raw_response_write_status",
        }
        missing = sorted(required - set(evidence))
        if missing:
            raise StateError(f"provider evidence missing fields: {', '.join(missing)}")
        request_identity = evidence["request_identity"]
        if not isinstance(request_identity, dict) or not isinstance(
            request_identity.get("request_identity_sha256"), str
        ):
            raise StateError("provider evidence has an invalid request identity")
        identity_fields = {
            key: value
            for key, value in request_identity.items()
            if key != "request_identity_sha256"
        }
        if sha256_canonical(identity_fields) != request_identity["request_identity_sha256"]:
            raise StateError("provider evidence request identity SHA-256 mismatch")
        raw_status = evidence["raw_response_write_status"]
        raw_path = evidence["raw_response_relative_path"]
        raw_length = evidence["raw_response_byte_length"]
        raw_sha = evidence["raw_response_sha256"]
        if raw_status not in {"written", "not_available", "write_failed"}:
            raise StateError("provider evidence raw response status is invalid")
        if not isinstance(raw_length, int) or raw_length < 0:
            raise StateError("provider evidence raw response length is invalid")
        if raw_status == "written":
            if not isinstance(raw_path, str):
                raise StateError("provider evidence raw response path is invalid")
            candidate = Path(raw_path)
            if (
                not raw_path
                or candidate.is_absolute()
                or ".." in candidate.parts
                or not _SHA256.fullmatch(raw_sha)
            ):
                raise StateError("provider evidence raw response identity is invalid")
        elif raw_path or raw_length != 0 or raw_sha:
            raise StateError("provider evidence unavailable raw response must be empty")
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO provider_evidence
                    (run_id, asset_id, stage, attempt, request_identity_sha256,
                     evidence_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, asset_id, stage, attempt) DO UPDATE SET
                    request_identity_sha256 = excluded.request_identity_sha256,
                    evidence_json = excluded.evidence_json,
                    created_at = excluded.created_at
                """,
                (
                    run_id,
                    evidence["asset_id"],
                    evidence["stage"],
                    evidence["attempt"],
                    request_identity["request_identity_sha256"],
                    json.dumps(evidence, ensure_ascii=False, sort_keys=True),
                    _now(),
                ),
            )

    def provider_evidence(
        self, run_id: str, *, asset_id: str | None = None
    ) -> list[dict[str, Any]]:
        if asset_id is None:
            rows = self.connection.execute(
                """
                SELECT evidence_json FROM provider_evidence
                WHERE run_id = ? ORDER BY asset_id, stage, attempt
                """,
                (run_id,),
            ).fetchall()
        else:
            rows = self.connection.execute(
                """
                SELECT evidence_json FROM provider_evidence
                WHERE run_id = ? AND asset_id = ? ORDER BY stage, attempt
                """,
                (run_id, asset_id),
            ).fetchall()
        return [json.loads(row["evidence_json"]) for row in rows]
