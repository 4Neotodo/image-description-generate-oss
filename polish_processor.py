"""GF1 text-only polish processor with bounded same-provider retries."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any

from prompt_loader import PromptLoader


class PolishProcessor:
    def __init__(
        self,
        client: Any,
        *,
        concurrency: int = 4,
        prompts_dir: str = "polish_prompts",
        max_attempts: int = 4,
    ) -> None:
        if concurrency < 1 or max_attempts < 1:
            raise ValueError("concurrency and max_attempts must be positive")
        self.client = client
        self.concurrency = concurrency
        self.max_attempts = max_attempts
        self.semaphore = asyncio.Semaphore(concurrency)
        self.prompt_loader = PromptLoader(prompts_dir)
        if not self.prompt_loader.validate_prompt_directory():
            raise RuntimeError(f"invalid polish Prompt directory: {prompts_dir}")

    @staticmethod
    def determine_route_type(record: Mapping[str, Any]) -> str:
        route = str(record.get("route_auto", "")).strip().casefold()
        if route in {"single", "multi", "none"}:
            return route
        landmark = str(record.get("landmark", "") or "").strip()
        if not landmark:
            return "none"
        return "multi" if ";" in landmark or "；" in landmark else "single"

    @staticmethod
    def _writing_payload(value: Any) -> dict[str, str]:
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError("polish response is not strict JSON") from exc
        elif isinstance(value, Mapping):
            parsed = dict(value)
        else:
            raise ValueError("polish response must be a JSON object")
        expected = {"title", "caption", "caption_en"}
        if set(parsed) != expected:
            raise ValueError("polish response must contain writing fields only")
        result = {name: str(parsed[name]).strip() for name in expected}
        if not all(result.values()):
            raise ValueError("polish response contains blank writing fields")
        return result

    @staticmethod
    def _paragraph_count(value: str) -> int:
        return len([part for part in value.splitlines() if part.strip()])

    async def process_row(
        self,
        record: Mapping[str, Any],
        *,
        polish_title: bool = True,
        prompt_name: str | None = None,
    ) -> dict[str, Any]:
        async with self.semaphore:
            row = dict(record)
            title = str(row.get("title", "") or "").strip()
            caption = str(row.get("caption", "") or "").strip()
            caption_en = str(row.get("caption_en", "") or "").strip()
            if not title or not caption:
                row.update(
                    {
                        "r_title": "",
                        "r_caption": "",
                        "r_caption_en": "",
                        "polish_error": "[DATA_ERROR] title/caption is required",
                    }
                )
                return row

            route = self.determine_route_type(row)
            selected = prompt_name or str(row.get("polish_prompt", "") or "").strip()
            if selected.casefold() == "none":
                row.update(
                    {
                        "r_title": title,
                        "r_caption": caption,
                        "r_caption_en": caption_en,
                        "polish_prompt": "none",
                        "polish_error": "",
                    }
                )
                return row
            prompt_config = self.prompt_loader.load_prompt_by_route(
                route, selected or None
            )
            used_prompt = str(
                prompt_config.get("_source_prompt_name")
                or selected
                or self.prompt_loader.get_default_prompt(route)
            )
            system_prompt, user_template = self.prompt_loader.get_prompt_text(
                prompt_config
            )
            user_prompt = self.prompt_loader.format_user_prompt(
                user_template,
                title,
                caption,
                caption_en,
            )

            last_error: Exception | None = None
            for attempt in range(1, self.max_attempts + 1):
                try:
                    payload = await self.client.polish(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        prompt_version=f"gf1-polish:{used_prompt}",
                    )
                    writing = self._writing_payload(payload)
                    if route in {"single", "multi"}:
                        if self._paragraph_count(writing["caption"]) < 2:
                            raise ValueError("FORMAT_ERROR: Chinese caption needs two paragraphs")
                        if self._paragraph_count(writing["caption_en"]) < 2:
                            raise ValueError("FORMAT_ERROR: English caption needs two paragraphs")
                    row.update(
                        {
                            "r_title": writing["title"] if polish_title else title,
                            "r_caption": writing["caption"],
                            "r_caption_en": writing["caption_en"],
                            "polish_prompt": used_prompt,
                            "polish_error": "",
                            "polish_attempts": attempt,
                        }
                    )
                    return row
                except Exception as exc:
                    last_error = exc
                    if attempt < self.max_attempts:
                        await asyncio.sleep(0)

            assert last_error is not None
            row.update(
                {
                    "r_title": "",
                    "r_caption": "",
                    "r_caption_en": "",
                    "polish_prompt": used_prompt,
                    "polish_error": f"[{type(last_error).__name__}] {last_error}",
                    "polish_attempts": self.max_attempts,
                }
            )
            return row

    async def process_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        polish_title: bool = True,
        prompt_name: str | None = None,
    ) -> list[dict[str, Any]]:
        tasks = [
            self.process_row(
                record,
                polish_title=polish_title,
                prompt_name=prompt_name,
            )
            for record in records
        ]
        return list(await asyncio.gather(*tasks))

    async def process_dataframe(
        self,
        dataframe: Any,
        polish_title: bool = True,
        prompt_name: str | None = None,
    ) -> Any:
        records = [row.to_dict() for _, row in dataframe.iterrows()]
        result = await self.process_records(
            records,
            polish_title=polish_title,
            prompt_name=prompt_name,
        )
        import pandas as pd

        return pd.DataFrame(result, index=dataframe.index)
