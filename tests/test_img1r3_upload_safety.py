from __future__ import annotations

import asyncio
import base64
import hashlib
from pathlib import Path

import pytest
from PIL import Image

import imgdesc.imaging as imaging
from imgdesc.call_budget import PersistentCallBudget
from imgdesc.imaging import (
    image_encoder_identity,
    image_preparation_policy_identity,
    prepared_image_sync,
    scan_image_metadata,
)
from imgdesc.manifest import inventory, resolve_asset_path
from imgdesc.pipeline import EvaluationGate, PipelineRunner, RunOptions
from imgdesc.provider_factory import build_provider_adapter, load_provider_factory_spec
from imgdesc.provider_http import BudgetedHTTPTransport, FakeHTTPTransport, HTTPResponse
from imgdesc.provider_identity import sha256_canonical
from imgdesc.response_evidence import RawResponseEvidenceWriter
from imgdesc.state import StateStore

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = REPO_ROOT / "models.yaml"


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _jpeg_segment(marker: int, payload: bytes) -> bytes:
    return b"\xff" + bytes([marker]) + (len(payload) + 2).to_bytes(2, "big") + payload


def _append_synthetic_gps_and_thumbnail_to_exif(content: bytes) -> bytes:
    payload_start = content.index(b"Exif\x00\x00")
    if content[payload_start - 4 : payload_start - 2] != b"\xff\xe1":
        raise AssertionError("Pillow did not emit an EXIF APP1 segment")
    length_offset = payload_start - 2
    segment_length = int.from_bytes(content[length_offset:payload_start], "big")
    segment_end = length_offset + segment_length
    sentinel = b"synthetic-gps-thumbnail\x25\x88\x01\x02\xff\xd8\xff\xd9"
    new_length = segment_length + len(sentinel)
    return (
        content[:length_offset]
        + new_length.to_bytes(2, "big")
        + content[payload_start:segment_end]
        + sentinel
        + content[segment_end:]
    )


def _make_metadata_jpeg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (6, 4), (20, 40, 60))
    for x in range(3):
        for y in range(4):
            image.putpixel((x, y), (220, 30, 20))
    exif = Image.Exif()
    exif[0x0112] = 6
    exif[0x010E] = "synthetic source description"
    exif[0x9286] = b"ASCII\x00\x00\x00synthetic user comment"
    image.save(
        path,
        format="JPEG",
        quality=95,
        exif=exif,
        icc_profile=b"synthetic-icc-profile",
    )
    image.close()

    original = _append_synthetic_gps_and_thumbnail_to_exif(path.read_bytes())
    injected = b"".join(
        (
            _jpeg_segment(
                0xE1,
                b"http://ns.adobe.com/xap/1.0/\x00"
                b"<x:xmpmeta>synthetic-xmp</x:xmpmeta>",
            ),
            _jpeg_segment(0xED, b"Photoshop 3.0\x00synthetic-iptc"),
            _jpeg_segment(0xFE, b"synthetic-jpeg-comment"),
        )
    )
    path.write_bytes(original[:2] + injected + original[2:])
    return path


def test_upload_safe_derivative_reencodes_small_rgb_and_strips_all_metadata(
    tmp_path,
):
    source = _make_metadata_jpeg(tmp_path / "inputs" / "private-source-name.jpg")
    source_sha256 = _sha256(source)
    source_scan = scan_image_metadata(source)
    assert source_scan["exif"] is True
    assert source_scan["gps"] is True
    assert source_scan["xmp"] is True
    assert source_scan["iptc"] is True
    assert source_scan["comment"] is True
    assert source_scan["embedded_thumbnail"] is True
    assert source_scan["icc_profile"] is True

    temp_root = tmp_path / "prepared-images"
    with prepared_image_sync(source, source_sha256, temp_root=temp_root) as prepared:
        derivative_path = prepared.path
        derivative_bytes = derivative_path.read_bytes()
        assert derivative_path.resolve() != source.resolve()
        assert derivative_path.is_relative_to(temp_root)
        assert derivative_bytes != source.read_bytes()
        assert source.name.encode("utf-8") not in derivative_bytes
        assert prepared.media_mime == "image/jpeg"
        assert prepared.byte_length == len(derivative_bytes)
        assert prepared.sha256 == "sha256:" + hashlib.sha256(
            derivative_bytes
        ).hexdigest()
        assert prepared.profile == image_preparation_policy_identity()
        assert dict(prepared.encoder_identity) == image_encoder_identity()
        assert prepared.metadata_scan == {
            "exif": False,
            "xmp": False,
            "iptc": False,
            "comment": False,
            "embedded_thumbnail": False,
            "icc_profile": False,
            "gps": False,
            "metadata_free": True,
        }
        with Image.open(derivative_path) as derivative:
            derivative.load()
            assert derivative.format == "JPEG"
            assert derivative.mode == "RGB"
            assert derivative.size == (4, 6)
        identity = prepared.identity_record(
            asset_id=source_sha256,
            source_sha256=source_sha256,
        )
        assert identity["source_sha256"] == source_sha256
        assert identity["upload_derivative_sha256"] == prepared.sha256

    assert list(temp_root.iterdir()) == []
    assert _sha256(source) == source_sha256


def test_upload_derivative_cleanup_holds_on_consumer_failure(tmp_path, make_image):
    source = make_image(tmp_path / "inputs" / "small.jpg")
    asset_id = _sha256(source)
    temp_root = tmp_path / "prepared-images"
    with pytest.raises(RuntimeError, match="synthetic consumer failure"):
        with prepared_image_sync(source, asset_id, temp_root=temp_root) as prepared:
            derivative_path = prepared.path
            raise RuntimeError("synthetic consumer failure")
    assert list(temp_root.iterdir()) == []
    assert _sha256(source) == asset_id


def test_encoder_runtime_change_forms_a_new_identity(monkeypatch):
    baseline = image_encoder_identity()
    monkeypatch.setattr(imaging.PIL, "__version__", "synthetic-next-version")
    changed = image_encoder_identity()
    assert changed != baseline
    assert changed["pillow_version"] == "synthetic-next-version"


def test_real_provider_pipeline_uses_frozen_derivative_and_one_effective_retry(
    tmp_path, make_image, monkeypatch
):
    def forbidden_socket(*_args, **_kwargs):
        raise AssertionError("external network connection attempted")

    monkeypatch.setattr("socket.create_connection", forbidden_socket)
    source = make_image(tmp_path / "inputs" / "sample.jpg")
    source_bytes = source.read_bytes()
    manifest = inventory(source.parent)
    asset = manifest.assets[0]
    with prepared_image_sync(
        resolve_asset_path(manifest, asset),
        asset.asset_id,
        temp_root=tmp_path / "freeze" / "prepared-images",
    ) as prepared:
        upload_record = prepared.identity_record(
            asset_id=asset.asset_id,
            source_sha256=asset.asset_id,
        )
    upload_by_asset = {asset.asset_id: upload_record}

    spec = load_provider_factory_spec(
        MODELS_PATH,
        provider="gemini",
        model_id="gemini-3.6-flash",
    )
    inner = FakeHTTPTransport(
        [HTTPResponse(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})]
    )
    plan_sha256 = "sha256:" + "f" * 64
    with StateStore(tmp_path / "state.sqlite3") as state:
        budget = PersistentCallBudget(state)
        provider = build_provider_adapter(
            spec,
            transport=BudgetedHTTPTransport(inner, budget),
            secret_resolver=lambda: "synthetic-placeholder-not-a-real-key",
            effective_retry_attempts=1,
        )
        options = RunOptions(
            mode="single_call",
            concurrency=1,
            probe_concurrency=1,
            gen_concurrency=1,
            batch_size=1,
            retry_attempts=1,
            runtime_retry_attempts_max=spec.retry_attempts,
            call_budget=1,
            temp_root=tmp_path / "run" / "prepared-images",
            processed_dir=None,
            sample_manifest_sha256=manifest.manifest_id,
            evaluation_plan_sha256=plan_sha256,
            image_preparation_profile=image_preparation_policy_identity(),
            upload_derivative_identity_by_asset=upload_by_asset,
        )
        gate = EvaluationGate(
            evaluation_plan_sha256=plan_sha256,
            network_authorized=True,
            provider=spec.provider,
            protocol=spec.protocol,
            model_id=spec.model_id,
            resolved_endpoint=spec.resolved_endpoint,
            provider_factory_config_sha256=spec.config_identity_sha256,
            call_budget=1,
            runtime_retry_attempts_max=spec.retry_attempts,
            effective_retry_attempts=1,
            upload_derivative_identity_sha256=sha256_canonical(upload_by_asset),
        )
        summary = asyncio.run(
            PipelineRunner(
                provider,
                options,
                evaluation_gate=gate,
                call_budget=budget,
                raw_evidence_writer=RawResponseEvidenceWriter(
                    tmp_path / "run" / "raw-responses"
                ),
            ).run(manifest, state)
        )
        evidence = state.provider_evidence(
            summary["run_id"], asset_id=asset.asset_id
        )

    assert summary["counts"] == {"failed": 1}
    assert summary["call_budget"]["budget_used"] == 1
    assert len(inner.requests) == 1
    inline = inner.requests[0].json_body["contents"][0]["parts"][0][
        "inlineData"
    ]
    uploaded_bytes = base64.b64decode(inline["data"])
    assert uploaded_bytes != source_bytes
    assert "sha256:" + hashlib.sha256(uploaded_bytes).hexdigest() == upload_record[
        "upload_derivative_sha256"
    ]
    request_identity = evidence[0]["request_identity"]
    assert request_identity["source_sha256"] == asset.asset_id
    assert request_identity["upload_derivative_sha256"] == upload_record[
        "upload_derivative_sha256"
    ]
    assert request_identity["upload_byte_length"] == len(uploaded_bytes)
    assert request_identity["runtime_retry_attempts_max"] == 2
    assert request_identity["effective_retry_attempts"] == 1
    assert list((tmp_path / "run" / "prepared-images").iterdir()) == []
    assert source.read_bytes() == source_bytes
