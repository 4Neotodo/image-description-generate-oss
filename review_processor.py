"""Apply explicit YES/NO polish review choices without any LLM dependency."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class ReviewProcessor:
    REQUIRED_COLUMNS = frozenset(
        {
            "title",
            "caption",
            "caption_en",
            "r_title",
            "r_caption",
            "r_caption_en",
            "r_YN_title",
            "r_YN_caption",
        }
    )

    @staticmethod
    def normalize_review_value(value: Any) -> str:
        normalized = str(value or "").strip().upper()
        if normalized not in {"YES", "NO"}:
            raise ValueError(f"review choice must be YES or NO, got {value!r}")
        return normalized

    def validate_review_data(
        self, records: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        errors: list[str] = []
        for index, record in enumerate(records, start=2):
            missing = sorted(self.REQUIRED_COLUMNS - set(record))
            if missing:
                errors.append(f"row {index} missing columns: {', '.join(missing)}")
                continue
            try:
                title_choice = self.normalize_review_value(record["r_YN_title"])
                caption_choice = self.normalize_review_value(record["r_YN_caption"])
            except ValueError as exc:
                errors.append(f"row {index}: {exc}")
                continue
            if title_choice == "YES" and not str(record.get("r_title", "") or "").strip():
                errors.append(f"row {index}: r_title is blank for YES")
            if caption_choice == "YES" and not str(record.get("r_caption", "") or "").strip():
                errors.append(f"row {index}: r_caption is blank for YES")
        return errors

    def apply_review_choice(self, record: Mapping[str, Any]) -> dict[str, Any]:
        row = dict(record)
        title_choice = self.normalize_review_value(row.get("r_YN_title"))
        caption_choice = self.normalize_review_value(row.get("r_YN_caption"))
        if title_choice == "YES":
            polished_title = str(row.get("r_title", "") or "").strip()
            if not polished_title:
                raise ValueError("r_title is blank for YES")
            row["title"] = polished_title
        if caption_choice == "YES":
            polished_caption = str(row.get("r_caption", "") or "").strip()
            polished_caption_en = str(row.get("r_caption_en", "") or "").strip()
            if not polished_caption:
                raise ValueError("r_caption is blank for YES")
            row["caption"] = polished_caption
            if polished_caption_en:
                row["caption_en"] = polished_caption_en
        return row

    def process_records(
        self, records: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        errors = self.validate_review_data(records)
        if errors:
            raise ValueError("review validation failed:\n" + "\n".join(errors))
        return [self.apply_review_choice(record) for record in records]

    def process_review_results(self, data: Any) -> Any:
        if hasattr(data, "iterrows"):
            records = [row.to_dict() for _, row in data.iterrows()]
            result = self.process_records(records)
            import pandas as pd

            return pd.DataFrame(result, index=data.index)
        return self.process_records(list(data))

    def get_review_summary(self, data: Any) -> dict[str, Any]:
        records = (
            [row.to_dict() for _, row in data.iterrows()]
            if hasattr(data, "iterrows")
            else list(data)
        )
        title = {"YES": 0, "NO": 0}
        caption = {"YES": 0, "NO": 0}
        for record in records:
            title[self.normalize_review_value(record.get("r_YN_title"))] += 1
            caption[self.normalize_review_value(record.get("r_YN_caption"))] += 1
        total = len(records)
        return {
            "total": total,
            "title": title,
            "caption": caption,
            "title_acceptance_rate": (title["YES"] / total * 100 if total else 0.0),
            "caption_acceptance_rate": (caption["YES"] / total * 100 if total else 0.0),
        }


def process_review_dataframe(data: Any) -> Any:
    return ReviewProcessor().process_review_results(data)


def get_review_summary(data: Any) -> dict[str, Any]:
    return ReviewProcessor().get_review_summary(data)
