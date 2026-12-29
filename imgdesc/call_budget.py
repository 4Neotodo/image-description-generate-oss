"""SQLite-backed、跨 resume 保持的 Provider 调用预算。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .provider_http import HTTPRequest
from .state import CALL_BUDGET_VERSION, StateError, StateStore


class CallBudgetError(RuntimeError):
    pass


def worst_case_calls_per_asset(mode: str, retry_attempts: int) -> int:
    if retry_attempts < 1:
        raise CallBudgetError("retry_attempts must be positive")
    if mode == "single_call":
        stages = 1
    elif mode == "two_stage":
        stages = 2
    else:
        raise CallBudgetError(f"unsupported evaluation mode: {mode}")
    return stages * retry_attempts


@dataclass(frozen=True)
class PersistentCallBudget:
    state: StateStore

    @property
    def version(self) -> str:
        return CALL_BUDGET_VERSION

    def reserve(self, request: HTTPRequest) -> dict[str, Any]:
        return self.reserve_call(
            run_id=request.run_id,
            asset_id=request.asset_id,
            stage=request.stage,
            attempt=request.attempt,
            request_identity_sha256=request.request_identity_sha256,
        )

    def reserve_call(
        self,
        *,
        run_id: str,
        asset_id: str,
        stage: str,
        attempt: int,
        request_identity_sha256: str,
    ) -> dict[str, Any]:
        """Reserve one provider invocation without assuming an HTTP transport."""

        if not all(
            (
                run_id,
                asset_id,
                stage,
                attempt > 0,
                request_identity_sha256,
            )
        ):
            raise CallBudgetError("budgeted provider call identity is incomplete")
        try:
            return self.state.reserve_provider_call(
                run_id=run_id,
                asset_id=asset_id,
                stage=stage,
                attempt=attempt,
                request_identity_sha256=request_identity_sha256,
            )
        except StateError as exc:
            self.state.record_failed_before_send(
                run_id=run_id,
                asset_id=asset_id,
                stage=stage,
                attempt=attempt,
                error_class=type(exc).__name__,
                error_identity={"budget_gate": "reserve_failed"},
            )
            raise CallBudgetError("provider call budget rejected send") from exc

    def mark_used(self, reservation: dict[str, Any]) -> None:
        try:
            self.state.mark_provider_call_used(int(reservation["reservation_id"]))
        except (KeyError, TypeError, ValueError, StateError) as exc:
            raise CallBudgetError("provider call reservation could not be finalized") from exc

    def summary(self, run_id: str) -> dict[str, Any]:
        try:
            return self.state.call_budget_summary(run_id)
        except StateError as exc:
            raise CallBudgetError("provider call budget summary is unavailable") from exc
