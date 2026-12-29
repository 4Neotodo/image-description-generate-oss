"""只读输入盘点、SHA-256 身份与确定性 manifest。"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

MANIFEST_VERSION = "imgdesc-manifest-v0.1"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_ASSET_ID = re.compile(r"^sha256:[0-9a-f]{64}$")


class ManifestError(ValueError):
    """Manifest 或源文件事实无效。"""


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class AssetEntry:
    asset_id: str
    primary_path: str
    aliases: list[str]
    byte_length: int
    image_format: str
    width: int | None
    height: int | None
    valid_image: bool
    inventory_error: str


@dataclass(frozen=True)
class Manifest:
    root: str
    assets: list[AssetEntry]
    created_at: str
    version: str = MANIFEST_VERSION

    def identity_payload(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "assets": [asdict(asset) for asset in self.assets],
        }

    @property
    def manifest_id(self) -> str:
        encoded = json.dumps(
            self.identity_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "manifest_id": self.manifest_id,
            "root": self.root,
            "created_at": self.created_at,
            "assets": [asdict(asset) for asset in self.assets],
        }


def _image_facts(path: Path) -> tuple[bool, str, int | None, int | None, str]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return True, (image.format or "").upper(), image.width, image.height, ""
    except Exception as exc:  # Pillow 的具体异常类型随格式而变
        return False, "", None, None, f"{type(exc).__name__}: {exc}"


def inventory(input_dir: str | Path, *, limit: int | None = None) -> Manifest:
    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise ManifestError(f"input directory not found: {root}")
    if limit is not None and limit < 1:
        raise ManifestError("limit must be positive")

    grouped: dict[str, list[Path]] = {}
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            digest = sha256_file(path)
            grouped.setdefault(digest, []).append(path)

    assets: list[AssetEntry] = []
    for digest, paths in sorted(grouped.items()):
        paths = sorted(paths, key=lambda item: item.relative_to(root).as_posix().casefold())
        primary = paths[0]
        valid, image_format, width, height, error = _image_facts(primary)
        assets.append(
            AssetEntry(
                asset_id=f"sha256:{digest}",
                primary_path=primary.relative_to(root).as_posix(),
                aliases=[path.relative_to(root).as_posix() for path in paths],
                byte_length=primary.stat().st_size,
                image_format=image_format,
                width=width,
                height=height,
                valid_image=valid,
                inventory_error=error,
            )
        )
    assets.sort(key=lambda item: item.primary_path.casefold())
    if limit is not None:
        assets = assets[:limit]
    return Manifest(
        root=str(root),
        assets=assets,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def save_manifest(manifest: Manifest, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def load_manifest(path: str | Path) -> Manifest:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot load manifest: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError("manifest root must be an object")
    expected_top = {"version", "manifest_id", "root", "created_at", "assets"}
    if set(data) != expected_top:
        raise ManifestError("manifest fields do not match the frozen shape")
    if data.get("version") != MANIFEST_VERSION:
        raise ManifestError(f"unsupported manifest version: {data.get('version')}")
    if not isinstance(data.get("assets"), list):
        raise ManifestError("manifest assets must be a list")
    try:
        assets = [AssetEntry(**item) for item in data["assets"]]
        manifest = Manifest(
            root=data["root"],
            assets=assets,
            created_at=data["created_at"],
            version=data["version"],
        )
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"invalid manifest shape: {exc}") from exc
    seen: set[str] = set()
    for asset in assets:
        if not _ASSET_ID.fullmatch(asset.asset_id):
            raise ManifestError(f"invalid asset_id: {asset.asset_id}")
        if asset.asset_id in seen:
            raise ManifestError(f"duplicate asset_id: {asset.asset_id}")
        seen.add(asset.asset_id)
        if type(asset.valid_image) is not bool:
            raise ManifestError("valid_image must be a boolean")
        if not isinstance(asset.aliases, list) or not asset.aliases or any(
            not isinstance(alias, str) for alias in asset.aliases
        ):
            raise ManifestError("aliases must be a non-empty list of strings")
        if asset.primary_path not in asset.aliases:
            raise ManifestError("primary_path must be present in aliases")
        for relative in asset.aliases:
            candidate = Path(relative)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ManifestError(f"invalid relative asset path: {relative}")
    if data.get("manifest_id") != manifest.manifest_id:
        raise ManifestError("manifest identity mismatch")
    return manifest


def resolve_asset_path(manifest: Manifest, asset: AssetEntry) -> Path:
    root = Path(manifest.root).resolve()
    path = (root / Path(asset.primary_path)).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ManifestError(f"asset path escapes manifest root: {asset.primary_path}") from exc
    return path
