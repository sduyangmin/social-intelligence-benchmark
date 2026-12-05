"""自定义上下文/记忆 Harness 模板：复制后修改注册名与前后处理逻辑即可。

默认沿用 BaseHarness.call_model 的模型 API 与 Bench / Harness 两层工具循环。
记忆采用 JSON 字符串数组；未指定 memory_path 时仅在当前实例内保留。
"""

from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

from core.base import BaseHarness
from core.registry import register_harness
from core.types import HarnessOutput, ModelRequest


@register_harness("memory_demo")
class MemoryContextHarness(BaseHarness):
    """在题目前注入近期作答摘记，题目完成后持久化简短经验。"""

    sequential = True  # 确保逐样本累积持久化记忆的顺序；只读 Prompt 工程可设 False 以高并发运行。

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._memories: list[str] = []

    # 可选：取消以下注释，暴露 Harness 辅助工具；base 赛道自动禁用，无需改 Bench 环境。
    # def get_harness_tools(self, request: ModelRequest) -> list[dict[str, Any]]:
    #     return [{"type": "function", "function": {
    #         "name": "search_memory", "description": "按关键词查询历史作答摘记",
    #         "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
    #                        "required": ["query"]},
    #     }}]
    #
    # async def execute_harness_tool(
    #     self, tool_name: str, arguments: dict[str, Any], request: ModelRequest,
    # ) -> str:
    #     if tool_name != "search_memory":
    #         return await super().execute_harness_tool(tool_name, arguments, request)
    #     async with self.memory_lock:
    #         matches = [m for m in self._load_memories() if arguments.get("query", "") in m]
    #     return json.dumps(matches[-5:], ensure_ascii=False)

    def _load_memories(self) -> list[str]:
        """调用方持有 memory_lock；已有文件优先于实例缓存。"""
        if self.memory_path is not None and self.memory_path.exists():
            entries = json.loads(self.memory_path.read_text(encoding="utf-8"))
            if not isinstance(entries, list) or not all(isinstance(x, str) for x in entries):
                raise ValueError("记忆文件必须是 JSON 字符串数组")
            return entries
        return list(self._memories)

    async def pre_process(self, request: ModelRequest) -> ModelRequest:
        async with self.memory_lock:
            self._memories = self._load_memories()
            recent = self._memories[-5:]

        # 复制消息，避免改变原题；replace 保留 tools、max_turns、freeze_time 等字段。
        messages = [dict(message) for message in request.messages]
        if recent:
            messages.insert(0, {
                "role": "system",
                "content": "历史作答摘记（模型生成、未经验证，仅供参考，以当前题目要求为准）：\n"
                           + "\n".join(f"- {note}" for note in recent),
            })
        return replace(request, messages=messages)

    async def post_process(self, request: ModelRequest, output: HarnessOutput) -> HarnessOutput:
        # ModelRequest 不含 ground_truth；只从模型回答与题目类别提炼，不读取评分标签。
        takeaway = " ".join(output.content.split())[:240]
        if not takeaway:
            return output

        async with self.memory_lock:
            entries = self._load_memories()
            entries.append(f"[{request.subset}] {takeaway}")
            if self.memory_path is not None:
                self.memory_path.parent.mkdir(parents=True, exist_ok=True)
                self.memory_path.write_text(
                    json.dumps(entries, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            self._memories = entries
        return output
