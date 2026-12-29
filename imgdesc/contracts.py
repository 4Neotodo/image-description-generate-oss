"""严格的本地 LLM 输出合同与校验器。

校验器故意不尝试从代码围栏、说明文字或半截 JSON 中恢复数据。批处理
状态必须只接受完整、无额外字段的对象，避免把猜测写入审核结果。
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from .provider_identity import sha256_canonical

CONTRACT_VERSION = "photosite-p1-contract-v0.1"
PROBE_SCHEMA_VERSION = "imgdesc-probe-v0.1"

LANDMARK_STATES = frozenset({"identified", "uncertain", "none"})
CONFIDENCE_BANDS = frozenset({"high", "medium", "low"})
LANDMARK_DECISIONS = frozenset({"accept", "replace", "remove", "not_applicable"})

_SCHEMA_ROOT = Path(__file__).resolve().parent.parent / "schemas"
_STAGE_SCHEMAS = {
    "probe": ("probe-output.schema.v0.1.json", PROBE_SCHEMA_VERSION),
    "single": ("llm-output.schema.v0.1.json", CONTRACT_VERSION),
    "gen": ("llm-output.schema.v0.1.json", CONTRACT_VERSION),
}

_PROBE_FIELDS = frozenset(
    {
        "schema_version",
        "landmark_state",
        "confidence",
        "confidence_raw",
        "landmark",
        "visual_evidence",
        "competing_candidates",
        "abstain",
    }
)
_FINAL_FIELDS = _PROBE_FIELDS | frozenset({"title", "caption", "caption_en"})


class ContractError(ValueError):
    """Provider 输出不满足冻结合同时抛出。"""


@lru_cache(maxsize=None)
def load_tracked_schema(file_name: str) -> dict[str, Any]:
    """读取纳入 Git 的 schema；调用方不得用临时内存 shape 代替它。"""

    path = _SCHEMA_ROOT / file_name
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot load tracked schema {file_name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"tracked schema {file_name} must be an object")
    return value


def tracked_schema_identity(file_name: str) -> tuple[str, str, dict[str, Any]]:
    schema = load_tracked_schema(file_name)
    version = schema.get("$id")
    if not isinstance(version, str) or not version:
        raise ContractError(f"tracked schema {file_name} is missing $id")
    return version, sha256_canonical(schema), schema


def stage_schema_identity(stage: str) -> tuple[str, str, dict[str, Any]]:
    try:
        file_name, contract_version = _STAGE_SCHEMAS[stage]
    except KeyError as exc:
        raise ContractError(f"unsupported provider stage: {stage}") from exc
    _schema_id, digest, schema = tracked_schema_identity(file_name)
    return contract_version, digest, schema


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "object":
        return isinstance(value, Mapping)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    raise ContractError(f"tracked schema uses unsupported type: {expected}")


def _validate_schema_node(value: Any, schema: Mapping[str, Any], path: str) -> None:
    if "const" in schema and value != schema["const"]:
        raise ContractError(f"{path} must equal the tracked const")
    if "enum" in schema and value not in schema["enum"]:
        raise ContractError(f"{path} has an invalid enum value")

    declared_type = schema.get("type")
    if declared_type is not None:
        options = [declared_type] if isinstance(declared_type, str) else list(declared_type)
        if not any(_matches_type(value, option) for option in options):
            raise ContractError(f"{path} does not match tracked type")

    if isinstance(value, Mapping):
        required = schema.get("required", [])
        missing = [key for key in required if key not in value]
        if missing:
            raise ContractError(f"{path} missing fields: {', '.join(missing)}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise ContractError(f"{path} unknown fields: {', '.join(unknown)}")
        for key, child in value.items():
            if key in properties:
                _validate_schema_node(child, properties[key], f"{path}.{key}")

    if isinstance(value, list):
        if len(value) < int(schema.get("minItems", 0)):
            raise ContractError(f"{path} has too few items")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise ContractError(f"{path} has too many items")
        if schema.get("uniqueItems") and len({json.dumps(item, sort_keys=True) for item in value}) != len(value):
            raise ContractError(f"{path} items must be unique")
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for index, item in enumerate(value):
                _validate_schema_node(item, item_schema, f"{path}[{index}]")

    if isinstance(value, str):
        if len(value) < int(schema.get("minLength", 0)):
            raise ContractError(f"{path} is shorter than tracked minimum")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise ContractError(f"{path} exceeds tracked maximum")
        pattern = schema.get("pattern")
        if pattern and re.search(pattern, value) is None:
            raise ContractError(f"{path} does not match tracked pattern")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ContractError(f"{path} is below tracked minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ContractError(f"{path} exceeds tracked maximum")


def validate_tracked_schema(value: Mapping[str, Any], file_name: str) -> dict[str, Any]:
    data = dict(value)
    _validate_schema_node(data, load_tracked_schema(file_name), "record")
    return data


def _parse_object(payload: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(payload, str):
        try:
            value = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ContractError(f"invalid JSON: {exc.msg}") from exc
    elif isinstance(payload, Mapping):
        value = dict(payload)
    else:
        raise ContractError("payload must be a JSON object or mapping")
    if not isinstance(value, dict):
        raise ContractError("payload root must be an object")
    return value


def _require_exact_fields(data: dict[str, Any], expected: frozenset[str]) -> None:
    actual = set(data)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        raise ContractError(f"missing fields: {', '.join(missing)}")
    if unknown:
        raise ContractError(f"unknown fields: {', '.join(unknown)}")


def _require_text(data: dict[str, Any], field: str, *, allow_empty: bool = False) -> str:
    value = data[field]
    if not isinstance(value, str):
        raise ContractError(f"{field} must be a string")
    value = value.strip()
    if not allow_empty and not value:
        raise ContractError(f"{field} must not be empty")
    return value


def _validate_common(data: dict[str, Any], schema_version: str) -> dict[str, Any]:
    if data["schema_version"] != schema_version:
        raise ContractError(f"schema_version must be {schema_version}")

    state = data["landmark_state"]
    if state not in LANDMARK_STATES:
        raise ContractError("landmark_state has an invalid enum value")

    confidence = data["confidence"]
    if confidence not in CONFIDENCE_BANDS:
        raise ContractError("confidence has an invalid enum value")

    raw = data["confidence_raw"]
    if raw is not None:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ContractError("confidence_raw must be null or a number")
        if not 0 <= float(raw) <= 1:
            raise ContractError("confidence_raw must be between 0 and 1")
        raw = float(raw)

    landmark = _require_text(data, "landmark", allow_empty=True)
    if state == "identified" and not landmark:
        raise ContractError("identified landmark_state requires landmark")
    if state == "none" and landmark:
        raise ContractError("none landmark_state requires an empty landmark")

    for field in ("visual_evidence", "competing_candidates"):
        value = data[field]
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ContractError(f"{field} must be a list of strings")
        data[field] = [item.strip() for item in value if item.strip()]

    abstain = data["abstain"]
    if not isinstance(abstain, bool):
        raise ContractError("abstain must be a boolean")
    if state == "identified" and abstain:
        raise ContractError("identified landmark_state cannot abstain")

    data.update(
        {
            "confidence_raw": raw,
            "landmark": landmark,
            "landmark_state": state,
            "confidence": confidence,
        }
    )
    return data


def validate_probe_output(payload: str | Mapping[str, Any]) -> dict[str, Any]:
    """校验两阶段模式的 Probe 输出。"""

    data = _parse_object(payload)
    _require_exact_fields(data, _PROBE_FIELDS)
    return _validate_common(data, PROBE_SCHEMA_VERSION)


def validate_final_output(payload: str | Mapping[str, Any]) -> dict[str, Any]:
    """校验 single_call 与 two_stage 共用的最终输出。"""

    data = _parse_object(payload)
    _require_exact_fields(data, _FINAL_FIELDS)
    data = _validate_common(data, CONTRACT_VERSION)
    title = _require_text(data, "title")
    caption = _require_text(data, "caption")
    caption_en = _require_text(data, "caption_en")
    if len(title) > 30:
        raise ContractError("title exceeds 30 characters")
    if len(caption) > 600 or len(caption_en) > 600:
        raise ContractError("caption exceeds 600 characters")
    data.update({"title": title, "caption": caption, "caption_en": caption_en})
    return data


def _validate_landmark_decision(
    *, model_landmark: str, decision: str, resolved_landmark: str
) -> None:
    if decision not in LANDMARK_DECISIONS:
        raise ContractError("approved review requires an explicit landmark_decision")
    model_landmark = model_landmark.strip()
    resolved_landmark = resolved_landmark.strip()
    if decision == "accept":
        if not model_landmark or resolved_landmark != model_landmark:
            raise ContractError("accept requires the exact model landmark")
    elif decision == "replace":
        if not resolved_landmark:
            raise ContractError("replace requires a non-empty resolved_landmark")
        if model_landmark and resolved_landmark == model_landmark:
            raise ContractError("replace must differ from the model landmark")
    elif decision == "remove":
        if not model_landmark or resolved_landmark:
            raise ContractError("remove requires a model landmark and an empty resolution")
    elif decision == "not_applicable":
        if model_landmark or resolved_landmark:
            raise ContractError(
                "not_applicable requires no model or resolved landmark"
            )


def validate_review_record(
    record: Mapping[str, Any], *, model_landmark: str
) -> dict[str, Any]:
    data = validate_tracked_schema(record, "review-record.schema.v0.1.json")
    if data["review_approved"]:
        _validate_landmark_decision(
            model_landmark=model_landmark,
            decision=data["landmark_decision"],
            resolved_landmark=data["resolved_landmark"],
        )
    return data


def validate_resolved_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """执行 tracked resolved schema，并补充跨字段人工决议语义。"""

    data = validate_tracked_schema(record, "resolved-record.schema.v0.1.json")
    if data["route"] != data["model_landmark_state"]:
        raise ContractError("route must preserve model_landmark_state")
    if data["confidence"] != data["model_confidence"]:
        raise ContractError("confidence must preserve model_confidence")
    if data["confidence_raw"] != data["model_confidence_raw"]:
        raise ContractError("confidence_raw must preserve model_confidence_raw")
    if data["abstain"] != data["model_abstain"]:
        raise ContractError("abstain must preserve model_abstain")
    if data["competing_candidates"] != data["model_competing_candidates"]:
        raise ContractError("competing_candidates must preserve model candidates")
    if data["landmark"] != data["resolved_landmark"]:
        raise ContractError("landmark must equal resolved_landmark")
    _validate_landmark_decision(
        model_landmark=data["model_landmark"],
        decision=data["landmark_decision"],
        resolved_landmark=data["resolved_landmark"],
    )
    expected_source = {
        "accept": "human_accept_model",
        "replace": "human",
        "remove": "human_decision",
        "not_applicable": "human_decision",
    }[data["landmark_decision"]]
    if data["field_sources"]["resolved_landmark"] != expected_source:
        raise ContractError("resolved_landmark field source disagrees with decision")
    request_identity = dict(data["request_identity"])
    identity_digest = request_identity.pop("request_identity_sha256")
    if sha256_canonical(request_identity) != identity_digest:
        raise ContractError("resolved request identity SHA-256 mismatch")
    response_evidence = data["response_evidence"]
    if response_evidence.get("request_identity") != data["request_identity"]:
        raise ContractError("response evidence request identity mismatch")
    if response_evidence.get("asset_id") != data["asset_id"]:
        raise ContractError("response evidence asset identity mismatch")
    file_name = data["review_file_name"]
    if Path(file_name).is_absolute() or Path(file_name).name != file_name:
        raise ContractError("review_file_name must not contain a local path")
    return data
