"""GCV-free Provider 合同的兼容导出。

旧版在 import 时读取 API key 并动态绑定 HTTP 请求；默认管线现在只依赖显式
``VisionProvider``，IMG1 阶段仅启用不会联网的 ``MockVisionProvider``。
"""

from imgdesc.providers import (
    CapabilityError,
    MockVisionProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderHTTPError,
    ProviderTimeoutError,
    TransientProviderError,
    VisionProvider,
    VisionRequest,
)

__all__ = [
    "CapabilityError",
    "MockVisionProvider",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderHTTPError",
    "ProviderTimeoutError",
    "TransientProviderError",
    "VisionProvider",
    "VisionRequest",
]
