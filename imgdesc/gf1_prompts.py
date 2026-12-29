"""GF1 Prompt authority loading and literal-safe rendering.

    The tracked main Prompt file is a byte-for-byte copy of the frozen local
authority.  Its legacy route keys are normalized only in memory; the source
payload is never rewritten.  Rendering replaces only simple, explicitly
allowed ``{placeholder}`` tokens so JSON examples keep their literal braces.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


MAIN_PROMPT_FILE = "prompts_main_gf1_v3_0.yaml"
MAIN_PROMPT_SHA256 = (
    "b08e5723284ee4111d9fe5eb4bb93fd7208e17f0bb3779265271eb0b180355b5"
)
MAIN_ROUTE_IDS = {
    "none": "main_non_landmark_onep_cn_en_v1_0",
    "single": "main_landmark_dual_cn_en_v1_0",
    "multi": "main_landmark_multi_cn_en_v1_0",
}
MAIN_ALLOWED_PLACEHOLDERS = {
    "none": frozenset(
        {"labels", "place_full", "ok_flag", "title_existing", "include_en"}
    ),
    "single": frozenset(
        {
            "landmark",
            "labels",
            "place_full",
            "ok_flag",
            "title_existing",
            "include_en",
        }
    ),
    "multi": frozenset(
        {
            "landmarks",
            "hints",
            "ok_flag",
            "title_existing",
            "place_full",
            "include_en",
        }
    ),
}

RETRY_PROMPT_FILES = {
    "probe": ("prompts_retry_probe.yaml", "probe_landmark_detect_v1"),
    "single": ("prompts_retry_single.yaml", "retry_landmark_dual_cn_v1_1"),
    "multi": ("prompts_retry_multi.yaml", "retry_landmark_multi_cn_v1_0"),
    "none": ("prompts_retry_none.yaml", "retry_non_landmark_style_random_v1"),
}

_SIMPLE_PLACEHOLDER = re.compile(
    r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)\}(?!\})"
)


class PromptAuthorityError(ValueError):
    """The frozen Prompt payload cannot be loaded or rendered safely."""


@dataclass(frozen=True)
class RenderedPrompt:
    route: str
    prompt_id: str
    prompt_version: str
    system: str
    user: str
    source_sha256: str


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalize_route_id(value: str) -> str:
    r"""Normalize only the legacy literal ``\_`` route-key spelling."""

    return value.replace("\\_", "_")


def placeholder_names(*values: str) -> frozenset[str]:
    names: set[str] = set()
    for value in values:
        names.update(_SIMPLE_PLACEHOLDER.findall(value))
    return frozenset(names)


def render_allowed_placeholders(
    template: str,
    values: Mapping[str, Any],
    *,
    allowed: frozenset[str],
) -> str:
    """Replace allowed simple placeholders while preserving all other braces."""

    present = placeholder_names(template)
    unexpected = sorted(present - allowed)
    if unexpected:
        raise PromptAuthorityError(
            "Prompt contains non-authorized placeholders: " + ", ".join(unexpected)
        )
    missing = sorted(present - set(values))
    if missing:
        raise PromptAuthorityError(
            "Prompt render values are missing: " + ", ".join(missing)
        )

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in allowed:
            return match.group(0)
        return str(values[name])

    return _SIMPLE_PLACEHOLDER.sub(replace, template)


class MainPromptAuthority:
    """Load the frozen main Prompt and expose exactly three canonical routes."""

    def __init__(self, path: str | Path = MAIN_PROMPT_FILE) -> None:
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.source_sha256 = sha256_bytes(raw)
        if self.source_sha256 != MAIN_PROMPT_SHA256:
            raise PromptAuthorityError(
                "main Prompt bytes do not match the frozen SHA-256 authority"
            )
        try:
            data = yaml.safe_load(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise PromptAuthorityError(f"cannot parse main Prompt YAML: {exc}") from exc
        if not isinstance(data, Mapping):
            raise PromptAuthorityError("main Prompt YAML root must be a mapping")
        prompt_sets = data.get("prompt_sets")
        if not isinstance(prompt_sets, Mapping):
            raise PromptAuthorityError("main Prompt YAML has no prompt_sets mapping")

        normalized: dict[str, Mapping[str, Any]] = {}
        raw_key_by_normalized: dict[str, str] = {}
        collisions: list[dict[str, str]] = []
        for raw_key, prompt_set in prompt_sets.items():
            raw_id = str(raw_key)
            canonical = normalize_route_id(raw_id)
            if canonical in normalized:
                collisions.append(
                    {
                        "normalized": canonical,
                        "first": raw_key_by_normalized[canonical],
                        "second": raw_id,
                    }
                )
                continue
            if not isinstance(prompt_set, Mapping):
                raise PromptAuthorityError(f"Prompt set {raw_id} must be a mapping")
            normalized[canonical] = prompt_set
            raw_key_by_normalized[canonical] = raw_id
        if collisions:
            raise PromptAuthorityError(f"normalized route-key collision: {collisions}")

        expected = set(MAIN_ROUTE_IDS.values())
        if set(normalized) != expected:
            missing = sorted(expected - set(normalized))
            extra = sorted(set(normalized) - expected)
            raise PromptAuthorityError(
                f"canonical route set mismatch; missing={missing}, extra={extra}"
            )

        self.version = str(data.get("version", "3.0"))
        self._sets = normalized
        self.raw_key_by_canonical = raw_key_by_normalized
        self.collisions = collisions

        for route, prompt_id in MAIN_ROUTE_IDS.items():
            prompt_set = self._sets[prompt_id]
            system = prompt_set.get("system")
            user = prompt_set.get("user")
            if not isinstance(system, str) or not isinstance(user, str):
                raise PromptAuthorityError(
                    f"Prompt route {route} must contain string system/user scalars"
                )
            actual = placeholder_names(system, user)
            if actual != MAIN_ALLOWED_PLACEHOLDERS[route]:
                raise PromptAuthorityError(
                    f"Prompt route {route} placeholder contract mismatch: {sorted(actual)}"
                )

    @property
    def canonical_route_ids(self) -> dict[str, str]:
        return dict(MAIN_ROUTE_IDS)

    def render(self, route: str, values: Mapping[str, Any]) -> RenderedPrompt:
        if route not in MAIN_ROUTE_IDS:
            raise PromptAuthorityError(f"unsupported main Prompt route: {route}")
        prompt_id = MAIN_ROUTE_IDS[route]
        prompt_set = self._sets[prompt_id]
        allowed = MAIN_ALLOWED_PLACEHOLDERS[route]
        system = render_allowed_placeholders(
            str(prompt_set["system"]), values, allowed=allowed
        )
        user = render_allowed_placeholders(
            str(prompt_set["user"]), values, allowed=allowed
        )
        return RenderedPrompt(
            route=route,
            prompt_id=prompt_id,
            prompt_version=f"gf1-main-v{self.version}",
            system=system,
            user=user,
            source_sha256=self.source_sha256,
        )

    def identity_record(self) -> dict[str, Any]:
        routes: dict[str, Any] = {}
        for route, prompt_id in MAIN_ROUTE_IDS.items():
            prompt_set = self._sets[prompt_id]
            system = str(prompt_set["system"])
            user = str(prompt_set["user"])
            routes[route] = {
                "canonical_id": prompt_id,
                "raw_id": self.raw_key_by_canonical[prompt_id],
                "placeholders": sorted(placeholder_names(system, user)),
                "system_sha256": sha256_bytes(system.encode("utf-8")),
                "user_sha256": sha256_bytes(user.encode("utf-8")),
            }
        return {
            "source_path": self.path.as_posix(),
            "source_sha256": self.source_sha256,
            "runtime_canonical_route_ids": dict(MAIN_ROUTE_IDS),
            "route_normalization_collision_count": len(self.collisions),
            "routes": routes,
        }


class RetryPromptAuthority:
    """Load the frozen split retry Probe and route-specific Gen Prompts."""

    def __init__(self, root: str | Path = ".") -> None:
        self.root = Path(root)
        self._loaded: dict[str, tuple[str, str, str, str]] = {}
        self._source_sha256: dict[str, str] = {}
        for route, (file_name, prompt_id) in RETRY_PROMPT_FILES.items():
            path = self.root / file_name
            raw = path.read_bytes()
            try:
                data = yaml.safe_load(raw.decode("utf-8-sig"))
            except (UnicodeDecodeError, yaml.YAMLError) as exc:
                raise PromptAuthorityError(f"cannot parse {file_name}: {exc}") from exc
            prompt_sets = data.get("prompt_sets") if isinstance(data, Mapping) else None
            prompt_set = prompt_sets.get(prompt_id) if isinstance(prompt_sets, Mapping) else None
            if not isinstance(prompt_set, Mapping):
                raise PromptAuthorityError(
                    f"retry Prompt {file_name} is missing {prompt_id}"
                )
            system = prompt_set.get("system")
            user = prompt_set.get("user")
            if not isinstance(system, str) or not isinstance(user, str):
                raise PromptAuthorityError(
                    f"retry Prompt {file_name}:{prompt_id} needs string scalars"
                )
            version = str(data.get("version", ""))
            self._loaded[route] = (
                prompt_id,
                version,
                system,
                user,
            )
            self._source_sha256[route] = sha256_bytes(raw)

    def route_identity(self, route: str) -> dict[str, str]:
        try:
            prompt_id, version, _system, _user = self._loaded[route]
        except KeyError as exc:
            raise PromptAuthorityError(
                f"unsupported retry Prompt route: {route}"
            ) from exc
        file_name = RETRY_PROMPT_FILES[route][0]
        return {
            "file": file_name,
            "source_sha256": self._source_sha256[route],
            "prompt_id": prompt_id,
            "version": version,
            "prompt_version": f"gf1-retry-{route}-v{version}",
        }

    def identity_record(self) -> dict[str, Any]:
        return {
            "authority": type(self).__name__,
            "probe": self.route_identity("probe"),
            "generation_routes": {
                route: self.route_identity(route)
                for route in ("none", "single", "multi")
            },
        }

    @property
    def identity_sha256(self) -> str:
        payload = json.dumps(
            self.identity_record(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return sha256_bytes(payload)

    @property
    def runtime_prompt_version(self) -> str:
        return f"gf1-retry-route-set-sha256:{self.identity_sha256}"

    def render(self, route: str, values: Mapping[str, Any]) -> RenderedPrompt:
        try:
            prompt_id, version, system, user = self._loaded[route]
        except KeyError as exc:
            raise PromptAuthorityError(f"unsupported retry Prompt route: {route}") from exc
        allowed = placeholder_names(system, user)
        rendered_system = render_allowed_placeholders(system, values, allowed=allowed)
        rendered_user = render_allowed_placeholders(user, values, allowed=allowed)
        return RenderedPrompt(
            route=route,
            prompt_id=prompt_id,
            prompt_version=f"gf1-retry-{route}-v{version}",
            system=rendered_system,
            user=rendered_user,
            source_sha256=self._source_sha256[route],
        )
