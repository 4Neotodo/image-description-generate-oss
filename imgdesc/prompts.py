"""IMG1 冻结 Prompt 版本与两种模式的请求文本。"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .provider_identity import sha256_canonical

PROMPT_VERSION = "imgdesc-gcv-free-v0.1"
PROMPT_IDENTITY_VERSION = "imgdesc-prompt-content-identity-v0.1"


@dataclass(frozen=True)
class PromptBundle:
    version: str
    system: str
    user: str


_SYSTEM = """你是摄影图片的视觉分析与双语编辑。只根据图像证据回答；不确定时必须 abstain。\
输出必须是一个完整 JSON 对象，不得使用 Markdown 代码围栏、说明文字或额外字段。\
confidence_raw 只作模型自报审计，不等同于任何旧 GCV 阈值。"""

_FINAL_FIELDS = """schema_version, landmark_state, confidence, confidence_raw, landmark,\
visual_evidence, competing_candidates, abstain, title, caption, caption_en"""

_PROBE_FIELDS = """schema_version, landmark_state, confidence, confidence_raw, landmark,\
visual_evidence, competing_candidates, abstain"""


def build_prompt(
    *, stage: str, asset_id: str, probe_context: dict[str, Any] | None = None
) -> PromptBundle:
    if stage == "probe":
        user = (
            "执行轻量地标判断，不生成标题或描述。"
            "schema_version 必须为 imgdesc-probe-v0.1。"
            f"字段必须且只能为：{_PROBE_FIELDS}。"
            f"本地资产身份：{asset_id}。"
        )
    elif stage in {"single", "gen"}:
        context = ""
        if stage == "gen":
            context = (
                "上一步 Probe 仅为路由与审计上下文，不得覆盖当前图像证据："
                + json.dumps(probe_context or {}, ensure_ascii=False, sort_keys=True)
                + "。"
            )
        user = (
            context
            + "生成本地审核所需的中文标题、中文描述和英文描述；标题不超过30字符，"
            "中英文描述各不超过600字符。"
            "schema_version 必须为 photosite-p1-contract-v0.1。"
            f"字段必须且只能为：{_FINAL_FIELDS}。"
            f"本地资产身份：{asset_id}。"
        )
    else:
        raise ValueError(f"unsupported prompt stage: {stage}")
    return PromptBundle(version=PROMPT_VERSION, system=_SYSTEM, user=user)


def prompt_sha256_by_stage(
    *,
    user_prompt_transform: Callable[[str, str], str] | None = None,
) -> dict[str, str]:
    """冻结实际模板内容；版本字符串未变时，文本变化仍改变 run identity。"""

    sentinel_asset = "sha256:" + ("0" * 64)
    sentinel_probe = {
        "identity_sentinel": True,
        "landmark_state": "uncertain",
    }
    output: dict[str, str] = {}
    for stage in ("single", "probe", "gen"):
        prompt = build_prompt(
            stage=stage,
            asset_id=sentinel_asset,
            probe_context=sentinel_probe if stage == "gen" else None,
        )
        effective_user = (
            user_prompt_transform(stage, prompt.user)
            if user_prompt_transform is not None
            else prompt.user
        )
        output[stage] = sha256_canonical(
            {
                "prompt_identity_version": PROMPT_IDENTITY_VERSION,
                "prompt_version": prompt.version,
                "system_prompt": prompt.system,
                "user_prompt": effective_user,
            }
        )
    return output
