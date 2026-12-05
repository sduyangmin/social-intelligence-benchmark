"""被测模型/Agent（Solver）统一适配层。

职责：
1. 屏蔽底层是本地 vLLM、远程商业 API、自由 Agent 工作流还是快决策模型（jev）；
2. 自动剥离慢推理模型的 <think>...</think> 标签，防止思考草稿污染下游答案解析正则；
3. 自动统计单步延迟（ms）与 Token 消耗。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from .types import ModelRequest, SolverStepOutput

_THINK_CLOSED_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL)


def split_think_content(raw_content: str, raw_reasoning: str = "") -> tuple[str, str]:
    """分离模型输出中的思考过程与最终正式回复。

    兼容三种常见返回形式：
    1. 服务端（如 vLLM reasoning-parser）已拆好 reasoning_content 字段；
    2. 模型把 <think>...</think> 直接输出在 content 开头；
    3. 模型因 max_tokens 截断导致只有 <think> 没有闭合 </think>（此时正式回复置空，防误匹配）。
    """
    content = raw_content or ""
    reasoning_parts: list[str] = []
    if raw_reasoning and raw_reasoning.strip():
        reasoning_parts.append(raw_reasoning.strip())

    if "<think>" in content:
        if "</think>" in content:
            found = _THINK_CLOSED_RE.findall(content)
            for item in found:
                if item.strip():
                    reasoning_parts.append(item.strip())
            # 取最后一个 </think> 之后的内容作为正式回答
            content = content.rsplit("</think>", 1)[-1]
        else:
            # 思考未闭合（生成截断）：全部归入思考，正式答案置空以防正则误抓思考中的选项字母
            before, unfinished = content.split("<think>", 1)
            if unfinished.strip():
                reasoning_parts.append(unfinished.strip())
            content = before

    return content.strip(), "\n\n".join(reasoning_parts).strip()


class BaseSolver(ABC):
    """参评模型或 Agent Harness 的统一抽象接口。"""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abstractmethod
    async def generate_step(self, request: ModelRequest) -> SolverStepOutput:
        """给定当前对话上下文与可用工具，生成下一步模型回复（或工具调用）。"""


class OpenAICompatibleSolver(BaseSolver):
    """兼容所有 OpenAI Chat Completions 协议的服务端（vLLM / SGLang / Qwen API / OpenAI）。"""

    def __init__(
        self,
        model_name: str,
        api_base: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout: float = 180.0,
        max_retries: int = 3,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name=model_name)
        self.endpoint = api_base.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_body = extra_body or {}

    def _sync_post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                err_detail = e.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"HTTP {e.code}: {err_detail}") from e
            except Exception as e:
                last_err = e
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise
        raise RuntimeError(f"请求模型接口失败: {last_err}")

    async def generate_step(self, request: ModelRequest) -> SolverStepOutput:
        clean_messages = []
        for m in request.messages:
            msg: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
            if m.get("tool_call_id"):
                msg["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                msg["name"] = m["name"]
            clean_messages.append(msg)

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": clean_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        if request.tools:
            payload["tools"] = request.tools

        t0 = time.perf_counter()
        data = await asyncio.to_thread(self._sync_post, payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choice = data["choices"][0]
        message = choice.get("message") or {}
        raw_content = message.get("content") or ""
        raw_reasoning = message.get("reasoning_content") or ""
        answer_text, reasoning_text = split_think_content(raw_content, raw_reasoning)

        raw_tc = message.get("tool_calls")
        norm_tc = None
        if raw_tc:
            norm_tc = []
            for idx, tc in enumerate(raw_tc):
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                norm_tc.append(
                    {
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args_str},
                    }
                )

        usage = data.get("usage") or {}
        return SolverStepOutput(
            content=answer_text,
            reasoning_content=reasoning_text,
            tool_calls=norm_tc,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
        )


class MockSolver(BaseSolver):
    """本地零依赖干跑测试器（供各子模块负责人本地验通评测链路使用）。"""

    def __init__(self, model_name: str = "mock-social-reasoner") -> None:
        super().__init__(model_name=model_name)

    async def generate_step(self, request: ModelRequest) -> SolverStepOutput:
        await asyncio.sleep(0.005)
        user_turns = [m for m in request.messages if m["role"] == "user"]
        tool_turns = [m for m in request.messages if m["role"] == "tool"]
        last_user = user_turns[-1]["content"] if user_turns else ""

        # 若带工具且尚未调过工具，模拟先调一次工具
        if request.tools and not tool_turns:
            first_tool = request.tools[0]["function"]
            fn_name = first_tool["name"]
            props = (first_tool.get("parameters") or {}).get("properties") or {}
            dummy_args = {k: "ls" if k == "cmd" else "test" for k in props}
            return SolverStepOutput(
                content="",
                reasoning_content="先调用沙盒工具检查环境与数据产物。",
                tool_calls=[
                    {
                        "id": "call_mock_0",
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(dummy_args, ensure_ascii=False),
                        },
                    }
                ],
                prompt_tokens=120,
                completion_tokens=35,
                latency_ms=5.0,
            )

        # 根据不同模块模拟对应格式输出（含 <think> 标签测试自动剥离）
        if request.ability == "future" or "概率" in last_user or "probability" in last_user.lower():
            if "options" in last_user.lower() or "多选" in last_user or '"A"' in last_user:
                raw = '<think>综合基准率与冻结期前正反证据，A 略占优。</think>\n{"A": 0.55, "B": 0.30, "C": 0.15}'
            elif "数值" in last_user or "区间" in last_user:
                raw = '<think>参考近期宏观指标中枢，预计落在中间档位。</think>\n{"<2.5%": 0.20, "2.5%-3.0%": 0.55, ">3.0%": 0.25}'
            else:
                raw = '<think>评估事件截止前公开信号与历史基准率（注意排除选项 B 干扰词）。</think>\n{"probability": 0.68}'
        elif "<<" in last_user or "Psych" in last_user or "press" in last_user.lower():
            raw = "<think>该被试呈现风险规避倾向，倾向稳定回报项。</think>\nYou press <<A>>."
        elif tool_turns:
            raw = f"<think>根据工具返回结果 {tool_turns[-1]['content'][:40]}，核对一致。</think>\n{{\"reproducibility_score\": 4, \"coef\": 0.142}}"
        else:
            raw = "<think>排除干扰项 C 和 D，根据社会学基本概念应选 B。</think>\nB"

        ans, reason = split_think_content(raw)
        return SolverStepOutput(
            content=ans,
            reasoning_content=reason,
            prompt_tokens=150,
            completion_tokens=48,
            latency_ms=5.0,
        )
