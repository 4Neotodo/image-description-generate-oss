from __future__ import annotations

import json
from pathlib import Path

import pytest

from imgdesc.contracts import (
    CONTRACT_VERSION,
    ContractError,
    validate_final_output,
    validate_probe_output,
)


def test_final_contract_accepts_complete_strict_object(final_payload):
    payload = final_payload()
    assert validate_final_output(payload)["title"] == "测试标题"
    assert validate_final_output(json.dumps(payload, ensure_ascii=False))["landmark"] == "测试地标"


@pytest.mark.parametrize(
    "mutator, expected",
    [
        (lambda value: value.pop("caption"), "missing fields"),
        (lambda value: value.__setitem__("extra", True), "unknown fields"),
        (lambda value: value.__setitem__("confidence", "certain"), "invalid enum"),
        (lambda value: value.__setitem__("confidence_raw", 1.2), "between 0 and 1"),
        (lambda value: value.__setitem__("abstain", "yes"), "boolean"),
        (lambda value: value.__setitem__("landmark", ""), "requires landmark"),
    ],
)
def test_final_contract_fails_closed_on_shape_or_semantics(final_payload, mutator, expected):
    payload = final_payload()
    mutator(payload)
    with pytest.raises(ContractError, match=expected):
        validate_final_output(payload)


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        '{"schema_version": "photosite-p1-contract-v0.1"',
        "```json\n{}\n```",
        "说明文字\n{}",
        "[]",
        "null",
    ],
)
def test_final_contract_does_not_recover_half_json_fences_or_explanations(payload):
    with pytest.raises(ContractError):
        validate_final_output(payload)


def test_none_state_requires_empty_landmark(final_payload):
    payload = final_payload(state="none", confidence="low")
    payload["landmark"] = "不应出现"
    with pytest.raises(ContractError, match="empty landmark"):
        validate_final_output(payload)


def test_local_output_length_limits_remain_compatible(final_payload):
    payload = final_payload(title="题" * 31)
    with pytest.raises(ContractError, match="30 characters"):
        validate_final_output(payload)
    payload = final_payload()
    payload["caption"] = "文" * 601
    with pytest.raises(ContractError, match="600 characters"):
        validate_final_output(payload)


def test_probe_contract_is_separate_and_strict(probe_payload):
    assert validate_probe_output(probe_payload)["confidence_raw"] == 0.55
    bad = dict(probe_payload, title="不属于 probe")
    with pytest.raises(ContractError, match="unknown fields"):
        validate_probe_output(bad)


def test_tracked_schema_files_have_frozen_contract_identity():
    schema = json.loads(Path("schemas/llm-output.schema.v0.1.json").read_text(encoding="utf-8"))
    assert schema["additionalProperties"] is False
    assert schema["properties"]["schema_version"]["const"] == CONTRACT_VERSION
    assert {"title", "caption", "caption_en"}.issubset(schema["required"])
