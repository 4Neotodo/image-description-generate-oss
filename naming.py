# naming.py
import re, hashlib
from datetime import datetime
from slugify import slugify
import os

SLUG_MODE = os.getenv("SLUG_MODE", "pinyin").lower()
INCLUDE_DATE = (os.getenv("INCLUDE_DATE", "1") == "1")
INCLUDE_HASH = (os.getenv("INCLUDE_HASH", "1") == "1")
DATE_FMT = os.getenv("DATE_FMT", "%Y%m%d")
PREFIX = os.getenv("FILENAME_PREFIX", "").strip()
SUFFIX = os.getenv("FILENAME_SUFFIX", "").strip()

_illegal = re.compile(r'[\\/:*?"<>|]+')

def _slug_title(title: str) -> str:
    title = title.strip()
    if SLUG_MODE == "keep":
        # 保留中文，仅去非法字符和多空格
        t = _illegal.sub(" ", title)
        t = re.sub(r"\s+", " ", t).strip()
        return t
    elif SLUG_MODE == "ascii":
        return slugify(title, max_length=80, lowercase=True)
    else:
        # pinyin / 默认
        return slugify(title, max_length=80, lowercase=True)

def make_new_name(title: str, img_bytes: bytes, now: datetime) -> str:
    parts = []
    if PREFIX:
        parts.append(PREFIX)
    parts.append(_slug_title(title) or "untitled")
    if INCLUDE_DATE:
        parts.append(now.strftime(DATE_FMT))
    if INCLUDE_HASH:
        h8 = hashlib.md5(img_bytes).hexdigest()[:8]
        parts.append(h8)
    if SUFFIX:
        parts.append(SUFFIX)
    base = "_".join([p for p in parts if p])
    return f"{base}.jpg"
