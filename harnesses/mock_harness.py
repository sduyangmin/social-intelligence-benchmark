"""本地零依赖 Mock Harness（供开发阶段快速验通全部评测链路）。"""

from __future__ import annotations

import json
from typing import Any

from core.base import BaseHarness, BaseTaskEnv
from core.registry import register_harness
from core.solver import MockSolver
from core.types import HarnessOutput, ModelRequest


@register_harness("mock")
class MockHarness(BaseHarness):
    def __init__(self, model_name: str | None = None, **kwargs: Any) -> None:
        resolved_model = model_name or "mock-social-reasoner"
        super().__init__(model_name=resolved_model, **kwargs)
        self.solver = MockSolver(model_name=resolved_model)

    async def call_model(
        self,
        request: ModelRequest,
        env: BaseTaskEnv | None = None,
        step_timeout: float = 120.0,
    ) -> HarnessOutput:
        history = [dict(m) for m in request.messages]
        env_tools = env.get_tools() if env is not None else request.tools
        turns = 0
        total_lat = 0.0
        last_content = ""
        last_reason = ""

        for idx in range(max(1, request.max_turns)):
            turns = idx + 1
            step_req = ModelRequest(
                sample_id=request.sample_id,
                ability=request.ability,
                module=request.module,
                subset=request.subset,
                eval_mode=request.eval_mode,
                messages=history,
                tools=env_tools,
                max_turns=request.max_turns,
                freeze_time=request.freeze_time,
            )
            out = await self.solver.generate_step(step_req)
            total_lat += out.latency_ms
            last_content = out.content
            last_reason = out.reasoning_content
            history.append(
                {
                    "role": "assistant",
                    "content": out.content,
                    "reasoning_content": out.reasoning_content,
                    "tool_calls": out.tool_calls,
                }
            )
            if not out.tool_calls or env is None:
                break
            for tc in out.tool_calls:
                fn = tc["function"]
                obs = await env.step(fn["name"], json.loads(fn["arguments"]))
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "name": fn["name"],
                        "content": str(obs),
                        "reasoning_content": "",
                        "tool_calls": None,
                    }
                )

        return HarnessOutput(
            content=last_content,
            reasoning_content=last_reason,
            messages=history,
            turns_used=turns,
            prompt_tokens=150 * turns,
            completion_tokens=48 * turns,
            latency_ms=total_lat,
            harness_meta={"harness_type": "mock"},
        )
