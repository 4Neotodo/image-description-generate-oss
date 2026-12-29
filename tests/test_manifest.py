from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from imgdesc.manifest import (
    AssetEntry,
    ManifestError,
    inventory,
    load_manifest,
    resolve_asset_path,
    save_manifest,
    sha256_file,
)


def test_same_content_different_names_are_aliases(tmp_path, make_image, copy_file):
    root = tmp_path / "input"
    first = make_image(root / "a.jpg")
    copy_file(first, root / "nested" / "别名.jpg")
    manifest = inventory(root)
    assert len(manifest.assets) == 1
    assert manifest.assets[0].aliases == ["a.jpg", "nested/别名.jpg"]
    assert manifest.assets[0].asset_id == f"sha256:{sha256_file(first)}"


def test_same_filename_different_content_are_distinct_assets(tmp_path, make_image):
    root = tmp_path / "input"
    make_image(root / "one" / "same.jpg", color=(1, 2, 3))
    make_image(root / "two" / "same.jpg", color=(3, 2, 1))
    manifest = inventory(root)
    assert len(manifest.assets) == 2
    assert len({asset.asset_id for asset in manifest.assets}) == 2


def test_invalid_image_is_explicit_manifest_fact(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    (root / "broken.jpg").write_bytes(b"not an image")
    asset = inventory(root).assets[0]
    assert asset.valid_image is False
    assert asset.inventory_error


def test_manifest_round_trip_and_identity_ignore_created_time(tmp_path, make_image):
    root = tmp_path / "input"
    make_image(root / "a.png")
    first = inventory(root)
    second = inventory(root)
    assert first.created_at != second.created_at or first.manifest_id == second.manifest_id
    assert first.manifest_id == second.manifest_id
    path = save_manifest(first, tmp_path / "manifest.json")
    assert load_manifest(path).manifest_id == first.manifest_id


def test_manifest_tamper_is_rejected(tmp_path, make_image):
    root = tmp_path / "input"
    make_image(root / "a.jpg")
    path = save_manifest(inventory(root), tmp_path / "manifest.json")
    text = path.read_text(encoding="utf-8").replace("a.jpg", "b.jpg")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ManifestError, match="identity mismatch"):
        load_manifest(path)


def test_manifest_unknown_top_level_field_is_rejected(tmp_path, make_image):
    root = tmp_path / "input"
    make_image(root / "a.jpg")
    path = save_manifest(inventory(root), tmp_path / "manifest.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["unexpected"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ManifestError, match="frozen shape"):
        load_manifest(path)


def test_manifest_duplicate_asset_identity_is_rejected(tmp_path, make_image):
    root = tmp_path / "input"
    make_image(root / "a.jpg")
    original = inventory(root)
    duplicate_manifest = replace(original, assets=[original.assets[0], original.assets[0]])
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps(duplicate_manifest.to_dict()), encoding="utf-8")
    with pytest.raises(ManifestError, match="duplicate asset_id"):
        load_manifest(path)


def test_asset_path_cannot_escape_manifest_root(tmp_path, make_image):
    root = tmp_path / "input"
    make_image(root / "a.jpg")
    manifest = inventory(root)
    escaped = replace(manifest.assets[0], primary_path="../outside.jpg")
    with pytest.raises(ManifestError, match="escapes"):
        resolve_asset_path(manifest, escaped)


def test_inventory_does_not_modify_source_bytes(tmp_path, make_image):
    source = make_image(tmp_path / "input" / "a.jpg")
    before = sha256_file(source)
    inventory(source.parent)
    assert sha256_file(source) == before


def test_tracked_manifest_schema_freezes_sha256_identity():
    schema = json.loads(
        Path("schemas/asset-manifest.schema.v0.1.json").read_text(encoding="utf-8")
    )
    assert schema["additionalProperties"] is False
    assert schema["properties"]["version"]["const"] == "imgdesc-manifest-v0.1"
    item = schema["properties"]["assets"]["items"]
    assert item["additionalProperties"] is False
    assert item["properties"]["asset_id"]["pattern"].startswith("^sha256:")
