"""Route-aware loader and literal-safe renderer for GF1 polish Prompts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


ROUTE_PREFIXES = {"single": "S-", "multi": "M-", "none": "N-"}
DEFAULT_PROMPTS = {
    "single": "S-1-标准多样性版",
    "multi": "M-1-标准多样性版",
    "none": "N-1-标准多样性版",
}


class PromptLoader:
    """Load one of the nine historical polish Prompt payloads by route."""

    def __init__(self, prompts_dir: str | Path = "polish_prompts") -> None:
        self.prompts_dir = Path(prompts_dir)
        self._prompt_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def load_prompt_file(self, filepath: str | Path) -> dict[str, Any]:
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Prompt file not found: {path}")
        try:
            value = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        except yaml.YAMLError as exc:
            raise yaml.YAMLError(f"Error parsing YAML file {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Prompt root must be a mapping: {path}")
        missing = [
            field
            for field in ("version", "prompt_info", "prompt_sets")
            if field not in value
        ]
        if missing:
            raise ValueError(f"Missing required fields in {path}: {', '.join(missing)}")
        if not isinstance(value["prompt_info"], dict) or not isinstance(
            value["prompt_sets"], dict
        ):
            raise ValueError(f"Prompt metadata and prompt_sets must be mappings: {path}")
        return value

    def get_available_prompts(self, route_type: str | None = None) -> list[str]:
        if not self.prompts_dir.is_dir():
            return []
        pattern = "*.yaml"
        if route_type is not None:
            try:
                pattern = ROUTE_PREFIXES[route_type.casefold()] + "*.yaml"
            except KeyError as exc:
                raise ValueError(f"Invalid route type: {route_type}") from exc
        return sorted(path.stem for path in self.prompts_dir.glob(pattern) if path.is_file())

    @staticmethod
    def get_default_prompt(route_type: str) -> str:
        try:
            return DEFAULT_PROMPTS[route_type.casefold()]
        except KeyError as exc:
            raise ValueError(f"Invalid route type: {route_type}") from exc

    def load_prompt_by_route(
        self, route_type: str, prompt_name: str | None = None
    ) -> dict[str, Any]:
        route = route_type.casefold()
        if route not in ROUTE_PREFIXES:
            raise ValueError(f"Invalid route type: {route_type}")
        selected = prompt_name or self.get_default_prompt(route)
        cache_key = (route, selected)
        if cache_key in self._prompt_cache:
            return self._prompt_cache[cache_key]
        path = self.prompts_dir / f"{selected}.yaml"
        try:
            config = self.load_prompt_file(path)
        except FileNotFoundError:
            default = self.get_default_prompt(route)
            if selected == default:
                raise FileNotFoundError(
                    f"Default Prompt not found for route type: {route}"
                )
            config = self.load_prompt_file(self.prompts_dir / f"{default}.yaml")
            selected = default
            cache_key = (route, selected)
        declared = str(config["prompt_info"].get("route_type", "")).casefold()
        if declared != route:
            raise ValueError(
                f"Prompt route mismatch for {selected}: expected {route}, got {declared}"
            )
        config = dict(config)
        config["_source_prompt_name"] = selected
        config["_route_type"] = route
        self._prompt_cache[cache_key] = config
        return config

    @staticmethod
    def get_prompt_text(
        prompt_config: dict[str, Any], prompt_set_key: str | None = None
    ) -> tuple[str, str]:
        prompt_sets = prompt_config.get("prompt_sets")
        if not isinstance(prompt_sets, dict) or not prompt_sets:
            raise ValueError("No prompt sets found in configuration")
        selected = prompt_set_key or next(iter(prompt_sets))
        prompt_set = prompt_sets.get(selected)
        if not isinstance(prompt_set, dict):
            raise ValueError(f"Prompt set {selected!r} not found")
        system = prompt_set.get("system")
        user = prompt_set.get("user")
        if not isinstance(system, str) or not isinstance(user, str):
            raise ValueError("Prompt set system/user values must be text")
        return system, user

    @staticmethod
    def format_user_prompt(
        user_prompt: str,
        title: str,
        caption: str,
        caption_en: str,
    ) -> str:
        """Replace only content fields and preserve unrelated literal braces."""

        left_brace = "\uf000GF1_LEFT_BRACE\uf000"
        right_brace = "\uf000GF1_RIGHT_BRACE\uf000"
        values = {"title": title, "caption": caption, "caption_en": caption_en}
        if any(
            marker in value
            for marker in (left_brace, right_brace)
            for value in (user_prompt, *values.values())
        ):
            raise ValueError("Prompt input contains an internal rendering sentinel")
        rendered = user_prompt.replace("{{", left_brace).replace("}}", right_brace)
        for name, value in values.items():
            rendered = rendered.replace("{" + name + "}", value)
        return rendered.replace(left_brace, "{").replace(right_brace, "}")

    def validate_prompt_directory(self) -> bool:
        files = list(self.prompts_dir.glob("*.yaml")) if self.prompts_dir.is_dir() else []
        if not files:
            return False
        try:
            for path in files:
                self.load_prompt_file(path)
        except (OSError, ValueError, yaml.YAMLError):
            return False
        return True
