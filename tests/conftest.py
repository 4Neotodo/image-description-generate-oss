from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image

from imgdesc.contracts import CONTRACT_VERSION, PROBE_SCHEMA_VERSION


@pytest.fixture
def make_image():
    def _make(
        path: Path,
        *,
        color: tuple[int, int, int] = (20, 40, 60),
        size: tuple[int, int] = (32, 24),
    ) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", size, color)
        image.save(path)
        return path

    return _make


@pytest.fixture
def copy_file():
    def _copy(source: Path, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        return destination

    return _copy


@pytest.fixture
def final_payload():
    def _payload(
        *,
        title: str = "测试标题",
        state: str = "identified",
        confidence: str = "high",
    ) -> dict:
        identified = state == "identified"
        return {
            "schema_version": CONTRACT_VERSION,
            "landmark_state": state,
            "confidence": confidence,
            "confidence_raw": 0.91 if identified else None,
            "landmark": "测试地标" if identified else "",
            "visual_evidence": ["石质立面", "拱门"],
            "competing_candidates": [],
            "abstain": not identified,
            "title": title,
            "caption": "用于测试的中文描述。",
            "caption_en": "An English caption used for testing.",
        }

    return _payload


@pytest.fixture
def probe_payload():
    return {
        "schema_version": PROBE_SCHEMA_VERSION,
        "landmark_state": "uncertain",
        "confidence": "medium",
        "confidence_raw": 0.55,
        "landmark": "候选地标",
        "visual_evidence": ["轮廓相似"],
        "competing_candidates": ["候选二"],
        "abstain": True,
    }
