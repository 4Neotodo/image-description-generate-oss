from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest

from imgdesc.contracts import (
    CONTRACT_VERSION,
    PROBE_SCHEMA_VERSION,
    ContractError,
    stage_schema_identity,
    validate_final_output,
    validate_probe_output,
)
from imgdesc.prompts import PROMPT_VERSION, build_prompt
from imgdesc.provider_adapter_common import provider_json_schema, strict_prompt_with_schema


def _payload(stage: str, *, landmark_state: str, landmark: str) -> dict[str, Any]:
    common: dict[str, Any] = {
        "schema_version": (
            PROBE_SCHEMA_VERSION if stage == "probe" else CONTRACT_VERSION
        ),
        "landmark_state": landmark_state,
        "confidence": "low",
        "confidence_raw": None,
        "landmark": landmark,
        "visual_evidence": [],
        "competing_candidates": [],
        "abstain": landmark_state != "identified",
    }
    if stage != "probe":
        common.update(
            {
                "title": "测试标题",
                "caption": "用于测试的中文描述。",
                "caption_en": "An English caption used for testing.",
            }
        )
    return common


def _matches_branch(payload: Mapping[str, Any], branch: Mapping[str, Any]) -> bool:
    required = branch.get("required", [])
    if any(field not in payload for field in required):
        return False
    properties = branch.get("properties", {})
    for field, field_schema in properties.items():
        if field not in payload:
            continue
        allowed = field_schema.get("enum")
        if allowed is not None and payload[field] not in allowed:
            return False
    return True


def _matches_any_of(payload: Mapping[str, Any], schema: Mapping[str, Any]) -> bool:
    return any(_matches_branch(payload, branch) for branch in schema["anyOf"])


def _prompt_for_stage(stage: str):
    asset_id = "sha256:" + "0" * 64
    probe_context = (
        {
            "schema_version": PROBE_SCHEMA_VERSION,
            "landmark_state": "uncertain",
            "confidence": "low",
            "confidence_raw": None,
            "landmark": "",
            "visual_evidence": [],
            "competing_candidates": [],
            "abstain": True,
        }
        if stage == "gen"
        else None
    )
    return build_prompt(stage=stage, asset_id=asset_id, probe_context=probe_context)


@pytest.mark.parametrize("stage", ["probe", "single", "gen"])
def test_provider_native_schema_encodes_none_requires_empty_landmark(stage):
    _version, _digest, tracked_schema = stage_schema_identity(stage)
    native_schema = provider_json_schema(tracked_schema)

    assert "$schema" not in native_schema
    assert "$id" not in native_schema
    assert "title" not in native_schema
    assert len(native_schema["anyOf"]) == 2

    none_branch = next(
        branch
        for branch in native_schema["anyOf"]
        if branch["properties"]["landmark_state"]["enum"] == ["none"]
    )
    non_none_branch = next(
        branch
        for branch in native_schema["anyOf"]
        if branch["properties"]["landmark_state"]["enum"]
        == ["identified", "uncertain"]
    )

    assert none_branch["properties"]["landmark"]["enum"] == [""]
    assert none_branch["required"] == ["landmark_state", "landmark"]
    assert non_none_branch["required"] == ["landmark_state"]

    valid_none = _payload(stage, landmark_state="none", landmark="")
    ea1_failure_shape = _payload(
        stage, landmark_state="none", landmark="不应出现的地标"
    )
    valid_uncertain = _payload(
        stage, landmark_state="uncertain", landmark="候选地标"
    )

    assert _matches_any_of(valid_none, native_schema)
    assert not _matches_any_of(ea1_failure_shape, native_schema)
    assert _matches_any_of(valid_uncertain, native_schema)


@pytest.mark.parametrize(
    "stage,validator",
    [
        ("probe", validate_probe_output),
        ("single", validate_final_output),
        ("gen", validate_final_output),
    ],
)
def test_local_validator_and_native_schema_keep_the_same_none_rule(stage, validator):
    valid_none = _payload(stage, landmark_state="none", landmark="")
    invalid_none = _payload(
        stage, landmark_state="none", landmark="不应出现的地标"
    )

    assert validator(valid_none)["landmark"] == ""
    with pytest.raises(ContractError, match="empty landmark"):
        validator(invalid_none)

    _version, _digest, tracked_schema = stage_schema_identity(stage)
    native_schema = provider_json_schema(tracked_schema)
    assert _matches_any_of(valid_none, native_schema)
    assert not _matches_any_of(invalid_none, native_schema)


@pytest.mark.parametrize("stage", ["probe", "single", "gen"])
def test_prompt_json_strict_schema_embedding_inherits_the_cross_field_rule(stage):
    _version, _digest, tracked_schema = stage_schema_identity(stage)
    prompt = _prompt_for_stage(stage)
    effective_prompt = strict_prompt_with_schema(prompt.user, tracked_schema)
    marker = "严格按以下 JSON Schema 输出唯一 JSON 对象："

    assert prompt.version == PROMPT_VERSION
    assert marker in effective_prompt
    embedded_schema = json.loads(effective_prompt.split(marker, 1)[1])
    assert embedded_schema == provider_json_schema(tracked_schema)
    assert len(embedded_schema["anyOf"]) == 2
    assert any(
        branch["properties"].get("landmark", {}).get("enum") == [""]
        for branch in embedded_schema["anyOf"]
    )


def test_schema_contract_versions_are_unchanged_while_content_hashes_are_stage_bound():
    probe_version, probe_digest, _probe = stage_schema_identity("probe")
    single_version, single_digest, _single = stage_schema_identity("single")
    gen_version, gen_digest, _gen = stage_schema_identity("gen")

    assert probe_version == PROBE_SCHEMA_VERSION
    assert single_version == CONTRACT_VERSION
    assert gen_version == CONTRACT_VERSION
    assert probe_digest != single_digest
    assert gen_digest == single_digest
