from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

import img_desc_main
from imgdesc.gf1_prompts import (
    MAIN_ALLOWED_PLACEHOLDERS,
    MAIN_PROMPT_SHA256,
    MAIN_ROUTE_IDS,
    MainPromptAuthority,
    RetryPromptAuthority,
    normalize_route_id,
)


REPO = Path(__file__).resolve().parents[1]
MAIN_PROMPT = REPO / "prompts_main_gf1_v3_0.yaml"
RETRY_IDENTITIES = {
    "probe": {
        "file": "prompts_retry_probe.yaml",
        "sha256": "e14c354b3da43aefc2a2e743397816460b54692c753165f8b68bafd391948ee6",
        "prompt_id": "probe_landmark_detect_v1",
        "version": "1.9",
    },
    "none": {
        "file": "prompts_retry_none.yaml",
        "sha256": "eff9127528103a20aa5c3b6df2a9a968c577cebc7b7f87f9416c62a3d6ce1f2b",
        "prompt_id": "retry_non_landmark_style_random_v1",
        "version": "2.8",
    },
    "single": {
        "file": "prompts_retry_single.yaml",
        "sha256": "faad480d47b1abc8e26df565c008684dff9148e770a438d617a3ac8089ef8fb9",
        "prompt_id": "retry_landmark_dual_cn_v1_1",
        "version": "2.8",
    },
    "multi": {
        "file": "prompts_retry_multi.yaml",
        "sha256": "a91e02d540110383704edb8936a0b0c259032d3aee0c33c87e1dcf0678960bdc",
        "prompt_id": "retry_landmark_multi_cn_v1_0",
        "version": "2.8",
    },
}


def _values() -> dict[str, str]:
    return {
        "landmark": "Landmark A",
        "landmarks": "Landmark A;Landmark B",
        "labels": "light;stone",
        "hints": "light;stone",
        "place_full": "Test Place",
        "ok_flag": "TRUE",
        "title_existing": "Old Title",
        "include_en": "true",
    }


def test_main_prompt_bytes_and_runtime_route_identity_are_frozen() -> None:
    raw = MAIN_PROMPT.read_bytes()
    authority = MainPromptAuthority(MAIN_PROMPT)

    assert hashlib.sha256(raw).hexdigest() == MAIN_PROMPT_SHA256
    assert authority.source_sha256 == MAIN_PROMPT_SHA256
    assert authority.canonical_route_ids == MAIN_ROUTE_IDS
    assert len(authority.canonical_route_ids) == 3
    assert authority.collisions == []
    assert all("\\" not in value for value in authority.canonical_route_ids.values())
    assert normalize_route_id(r"main\_route") == "main_route"


@pytest.mark.parametrize("route", ["none", "single", "multi"])
def test_main_prompt_synthetic_render_replaces_only_allowed_placeholders(
    route: str,
) -> None:
    authority = MainPromptAuthority(MAIN_PROMPT)
    rendered = authority.render(route, _values())

    raw_data = yaml.safe_load(MAIN_PROMPT.read_text(encoding="utf-8-sig"))
    prompt_sets = {
        normalize_route_id(str(key)): value
        for key, value in raw_data["prompt_sets"].items()
    }
    source = prompt_sets[MAIN_ROUTE_IDS[route]]
    for field in ("system", "user"):
        expected = str(source[field])
        for name in MAIN_ALLOWED_PLACEHOLDERS[route]:
            expected = expected.replace("{" + name + "}", _values()[name])
        assert getattr(rendered, field) == expected

    assert rendered.prompt_id == MAIN_ROUTE_IDS[route]
    assert rendered.source_sha256 == MAIN_PROMPT_SHA256


def test_none_json_example_braces_remain_literal_after_render() -> None:
    authority = MainPromptAuthority(MAIN_PROMPT)
    rendered = authority.render("none", _values())

    assert '{"title":"…","caption":"…","caption\\_en":"…"}' in rendered.system
    assert "{labels}" not in rendered.system
    assert "{labels}" not in rendered.user


def test_retry_prompt_identity_records_probe_and_all_active_main_gen_routes() -> None:
    authority = RetryPromptAuthority(REPO)
    identity = authority.identity_record()

    assert identity["authority"] == "RetryPromptAuthority"
    assert identity["probe"] == {
        "file": RETRY_IDENTITIES["probe"]["file"],
        "source_sha256": RETRY_IDENTITIES["probe"]["sha256"],
        "prompt_id": RETRY_IDENTITIES["probe"]["prompt_id"],
        "version": RETRY_IDENTITIES["probe"]["version"],
        "prompt_version": "gf1-retry-probe-v1.9",
    }
    assert set(identity["generation_routes"]) == {"none", "single", "multi"}
    for route in ("none", "single", "multi"):
        expected = RETRY_IDENTITIES[route]
        assert identity["generation_routes"][route] == {
            "file": expected["file"],
            "source_sha256": expected["sha256"],
            "prompt_id": expected["prompt_id"],
            "version": expected["version"],
            "prompt_version": f"gf1-retry-{route}-v2.8",
        }

    serialized = json.dumps(identity, ensure_ascii=False, sort_keys=True)
    assert MAIN_PROMPT_SHA256 not in serialized
    assert "gf1-main-v3.0" not in serialized
    assert authority.runtime_prompt_version == (
        f"gf1-retry-route-set-sha256:{authority.identity_sha256}"
    )


def test_main_cli_exposes_only_the_active_retry_prompt_root() -> None:
    args = img_desc_main.build_parser().parse_args(
        [
            "--provider",
            "gemini",
            "--model-id",
            "gemini-3.6-flash",
            "--run-id",
            "fixture",
        ]
    )

    assert args.retry_prompts_root == "."
    assert "main_prompts" not in vars(args)


def test_main_cli_persists_only_active_retry_route_prompt_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "pics_ready"
    input_dir.mkdir()
    (input_dir / "fixture.jpg").write_bytes(b"offline-fixture")
    captured: dict[str, object] = {}

    class FakeRuntime:
        client = object()

        def __enter__(self) -> "FakeRuntime":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    def fake_runtime(**kwargs: object) -> FakeRuntime:
        captured.update(kwargs)
        return FakeRuntime()

    async def fake_workflow(**_kwargs: object) -> dict[str, object]:
        return {"failed_count": 0, "success_count": 1, "records": []}

    monkeypatch.setattr(img_desc_main, "build_persistent_runtime", fake_runtime)
    monkeypatch.setattr(img_desc_main, "run_main_workflow", fake_workflow)

    exit_code = img_desc_main.main(
        [
            "--input-dir",
            str(input_dir),
            "--provider",
            "gemini",
            "--model-id",
            "gemini-3.6-flash",
            "--run-id",
            "offline-identity-fixture",
            "--call-budget",
            "1",
            "--allow-provider-send",
            "--retry-prompts-root",
            str(REPO),
        ]
    )

    assert exit_code == 0
    identity = captured["input_identity"]
    assert isinstance(identity, dict)
    prompt_identity = identity["active_prompt_route_identity"]
    assert prompt_identity == RetryPromptAuthority(REPO).identity_record()
    assert identity["active_prompt_route_identity_sha256"] == (
        RetryPromptAuthority(REPO).identity_sha256
    )
    assert captured["prompt_version"] == (
        RetryPromptAuthority(REPO).runtime_prompt_version
    )
    serialized = json.dumps(identity, ensure_ascii=False, sort_keys=True)
    assert MAIN_PROMPT_SHA256 not in serialized
    assert "gf1-main-v3.0" not in serialized
