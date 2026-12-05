"""不额外管理上下文，直接使用 BaseHarness 的模型 API 与默认工具循环。"""

from core.base import BaseHarness
from core.registry import register_harness


@register_harness("none")
class NoHarness(BaseHarness):
    """默认裸模型调用，不添加额外的上下文或记忆管理。"""
