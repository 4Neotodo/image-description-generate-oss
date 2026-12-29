"""原图只读、隔离的 upload-safe 重编码和原子本地输出。"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, Mapping

import PIL
from PIL import Image, ImageOps

_ILLEGAL_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


class ImagePreparationError(RuntimeError):
    pass


IMAGE_PREPARATION_PROFILE = "imgdesc-upload-safe-jpeg-v0.1"
DEFAULT_MAX_LONG_SIDE = 2048
JPEG_QUALITY = 88
JPEG_OPTIMIZE = True
JPEG_PROGRESSIVE = False
JPEG_SUBSAMPLING = 2
JPEG_SUBSAMPLING_IDENTITY = "4:2:0"
METADATA_POLICY = "strip-exif-gps-xmp-iptc-comment-thumbnail"
ICC_POLICY = "strip"
_SHA256_ID = re.compile(r"^sha256:[0-9a-f]{64}$")


def _sha256_path(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


@dataclass(frozen=True)
class PreparedImage:
    path: Path
    media_mime: str
    sha256: str
    byte_length: int
    profile: str
    encoder_identity: Mapping[str, Any]
    metadata_scan: Mapping[str, bool]

    def identity_record(self, *, asset_id: str, source_sha256: str) -> dict[str, Any]:
        return {
            "asset_id": asset_id,
            "source_sha256": source_sha256,
            "upload_derivative_sha256": self.sha256,
            "upload_media_mime": self.media_mime,
            "upload_byte_length": self.byte_length,
            "image_preparation_profile": self.profile,
            "image_encoder_identity": dict(self.encoder_identity),
        }


def image_preparation_policy_identity(
    *, max_long_side: int = DEFAULT_MAX_LONG_SIDE
) -> str:
    if max_long_side < 1:
        raise ValueError("max_long_side must be positive")
    return f"{IMAGE_PREPARATION_PROFILE}:max-long-side={max_long_side}"


def image_encoder_identity(
    *, max_long_side: int = DEFAULT_MAX_LONG_SIDE
) -> dict[str, Any]:
    if max_long_side < 1:
        raise ValueError("max_long_side must be positive")
    return {
        "profile_version": IMAGE_PREPARATION_PROFILE,
        "encoder_library": "Pillow",
        "pillow_version": PIL.__version__,
        "output_format": "JPEG",
        "quality": JPEG_QUALITY,
        "optimize": JPEG_OPTIMIZE,
        "progressive": JPEG_PROGRESSIVE,
        "subsampling": JPEG_SUBSAMPLING_IDENTITY,
        "max_long_side": max_long_side,
        "orientation_policy": "apply-exif-orientation",
        "color_mode": "RGB",
        "resize_filter": "LANCZOS",
        "metadata_policy": METADATA_POLICY,
        "icc_policy": ICC_POLICY,
    }


def _jpeg_metadata_markers(content: bytes) -> dict[str, bool]:
    markers = {
        "exif": False,
        "gps": False,
        "xmp": False,
        "iptc": False,
        "comment": False,
        "embedded_thumbnail": False,
        "icc_profile": False,
    }
    if not content.startswith(b"\xff\xd8"):
        return markers
    offset = 2
    while offset + 1 < len(content):
        if content[offset] != 0xFF:
            offset += 1
            continue
        while offset < len(content) and content[offset] == 0xFF:
            offset += 1
        if offset >= len(content):
            break
        marker = content[offset]
        offset += 1
        if marker in {0x01, *range(0xD0, 0xD9)}:
            continue
        if marker == 0xDA or offset + 2 > len(content):
            break
        segment_length = int.from_bytes(content[offset : offset + 2], "big")
        if segment_length < 2 or offset + segment_length > len(content):
            break
        payload = content[offset + 2 : offset + segment_length]
        if marker == 0xE1 and payload.startswith(b"Exif\x00\x00"):
            markers["exif"] = True
            tiff = payload[6:]
            markers["embedded_thumbnail"] = (
                b"\x01\x02" in tiff or b"\x02\x01" in tiff
            )
            markers["gps"] = b"\x25\x88" in tiff or b"\x88\x25" in tiff
        if marker == 0xE1 and (
            payload.startswith(b"http://ns.adobe.com/xap/1.0/\x00")
            or b"<x:xmpmeta" in payload
        ):
            markers["xmp"] = True
        if marker == 0xED:
            markers["iptc"] = True
        if marker == 0xFE:
            markers["comment"] = True
        if marker == 0xE2 and payload.startswith(b"ICC_PROFILE\x00"):
            markers["icc_profile"] = True
        offset += segment_length
    return markers


def scan_image_metadata(path: Path) -> dict[str, bool]:
    """以 Pillow 信息和 JPEG marker 双重检查非像素元数据。"""

    try:
        content = path.read_bytes()
        markers = _jpeg_metadata_markers(content)
        with Image.open(path) as image:
            image.load()
            info = {str(key).lower(): value for key, value in image.info.items()}
            exif = image.getexif()
            markers["exif"] = markers["exif"] or bool(exif) or "exif" in info
            markers["gps"] = markers["gps"] or bool(exif.get(0x8825))
            markers["xmp"] = markers["xmp"] or any(
                key in info for key in ("xmp", "xml", "photoshop")
            )
            markers["iptc"] = markers["iptc"] or "iptc" in info
            markers["comment"] = markers["comment"] or "comment" in info
            markers["icc_profile"] = (
                markers["icc_profile"] or "icc_profile" in info
            )
    except Exception as exc:
        raise ImagePreparationError(
            f"cannot scan prepared image metadata: {type(exc).__name__}: {exc}"
        ) from exc
    metadata_keys = (
        "exif",
        "gps",
        "xmp",
        "iptc",
        "comment",
        "embedded_thumbnail",
        "icc_profile",
    )
    markers["metadata_free"] = not any(markers[key] for key in metadata_keys)
    return markers


def _cleanup_temporary_directory(directory: tempfile.TemporaryDirectory[str]) -> None:
    path = Path(directory.name)
    directory.cleanup()

    def still_exists() -> bool:
        try:
            return path.exists()
        except PermissionError:
            return True

    if not still_exists():
        return
    for _attempt in range(50):
        time.sleep(0.01)
        if not still_exists():
            return
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return
    if still_exists():
        raise ImagePreparationError("prepared image temporary directory was not cleaned")


def safe_output_name(title: str, asset_id: str, source_suffix: str) -> str:
    clean = _ILLEGAL_FILENAME.sub(" ", title).strip().rstrip(". ")
    clean = re.sub(r"\s+", " ", clean)[:80] or "untitled"
    digest = asset_id.removeprefix("sha256:")[:8]
    suffix = source_suffix.lower() if source_suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"
    return f"{clean}_{digest}{suffix}"


@contextmanager
def prepared_image_sync(
    source: Path,
    asset_id: str,
    *,
    temp_root: Path | None = None,
    max_long_side: int = DEFAULT_MAX_LONG_SIDE,
) -> Iterator[PreparedImage]:
    """始终生成独立、无元数据的 JPEG upload derivative。"""

    if not _SHA256_ID.fullmatch(asset_id):
        raise ImagePreparationError("asset_id must be a sha256 identity")
    if not source.is_file():
        raise ImagePreparationError("source image does not exist")
    source_sha256 = _sha256_path(source)
    if source_sha256 != asset_id:
        raise ImagePreparationError("source SHA-256 does not match asset_id")
    if temp_root is not None:
        temp_root.mkdir(parents=True, exist_ok=True)
    directory = tempfile.TemporaryDirectory(
        prefix="imgdesc-upload-", dir=str(temp_root) if temp_root is not None else None
    )
    try:
        try:
            with Image.open(source) as opened:
                opened.load()
                oriented = ImageOps.exif_transpose(opened)
                try:
                    rgb = oriented.convert("RGB")
                finally:
                    oriented.close()
            try:
                rgb.thumbnail(
                    (max_long_side, max_long_side),
                    resample=Image.Resampling.LANCZOS,
                )
                clean = Image.new("RGB", rgb.size)
                try:
                    clean.paste(rgb)
                    provider_path = (
                        Path(directory.name)
                        / f"{asset_id.removeprefix('sha256:')[:16]}.jpg"
                    )
                    clean.save(
                        provider_path,
                        format="JPEG",
                        quality=JPEG_QUALITY,
                        optimize=JPEG_OPTIMIZE,
                        progressive=JPEG_PROGRESSIVE,
                        subsampling=JPEG_SUBSAMPLING,
                    )
                finally:
                    clean.close()
            finally:
                rgb.close()
        except Exception as exc:
            raise ImagePreparationError(
                f"cannot prepare image: {type(exc).__name__}: {exc}"
            ) from exc
        content = provider_path.read_bytes()
        metadata_scan = scan_image_metadata(provider_path)
        if not metadata_scan["metadata_free"]:
            raise ImagePreparationError("prepared image retained non-pixel metadata")
        with Image.open(provider_path) as prepared:
            prepared.load()
            if (
                prepared.format != "JPEG"
                or prepared.mode != "RGB"
                or max(prepared.size) > max_long_side
            ):
                raise ImagePreparationError("prepared image violates upload profile")
        if _sha256_path(source) != source_sha256:
            raise ImagePreparationError("source image changed during preparation")
        yield PreparedImage(
            path=provider_path,
            media_mime="image/jpeg",
            sha256="sha256:" + hashlib.sha256(content).hexdigest(),
            byte_length=len(content),
            profile=image_preparation_policy_identity(max_long_side=max_long_side),
            encoder_identity=image_encoder_identity(max_long_side=max_long_side),
            metadata_scan=metadata_scan,
        )
    finally:
        _cleanup_temporary_directory(directory)


@asynccontextmanager
async def prepared_image(
    source: Path,
    asset_id: str,
    *,
    temp_root: Path | None = None,
    max_long_side: int = DEFAULT_MAX_LONG_SIDE,
) -> AsyncIterator[PreparedImage]:
    with prepared_image_sync(
        source,
        asset_id,
        temp_root=temp_root,
        max_long_side=max_long_side,
    ) as prepared:
        yield prepared


def atomic_copy_source(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temp_path = Path(temp_name)
    try:
        shutil.copyfile(source, temp_path)
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)
    return destination
