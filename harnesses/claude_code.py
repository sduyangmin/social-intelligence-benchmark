"""Claude Code CLI Harness 适配器（`claude -p --output-format json` 无头批处理模式）。

核心工程保障：
1. 物理防泄题隔离：
   - 静态题在 `/tmp` 空白目录启动，且 Base 赛道自动传 `--tools ""` 禁用内置文件/联网工具；
   - 代码复现 / AgentSociety2 任务自动在 `env.get_workspace_dir()` 隔离目录内开启非交互自主执行（`--permission-mode bypassPermissions`），避免批量评测卡在人工确认提示。
2. 同时支持两种测法：
   - 测官方 Claude Code（如 `sonnet` / `opus`）：直接 `--harness claude_code --model sonnet`；
   - 用 Claude Code Harness 套你们自己训的模型（通过 vLLM / LiteLLM 暴露的 Anthropic `/v1/messages` 接口）：传入 `--api-base http://127.0.0.1:8000 --model Qwen3.5-27B-Social`。
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from core.base import BaseHarness, BaseTaskEnv
from core.registry import register_harness
from core.solver import split_think_content
from core.types import EvalMode, HarnessOutput, ModelRequest
from .codex_cli import _format_prompt_from_request


def _resolve_claude_bin(explicit_bin: str = "") -> str:
    if explicit_bin:
        return explicit_bin
    env_bin = os.environ.get("CLAUDE_BIN", "").strip()
    if env_bin:
        return env_bin
    found = shutil.which("claude")
    if found:
        return found
    for cand in (
        str(Path.home() / ".local" / "bin" / "claude"),
        str(Path.home() / ".npm-global" / "bin" / "claude"),
    ):
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "未找到可用的 claude 可执行文件，请通过 --harness-bin /path/to/claude 或环境变量 CLAUDE_BIN 指定。"
    )


@register_harness("claude_code")
class ClaudeCodeHarness(BaseHarness):
    """调用真实 `claude -p` CLI 完成评测，自动解析官方 JSON 结果中的答案、轮数与真实美元开销。"""

    def __init__(
        self,
        model_name: str | None = None,
        api_base: str | None = None,
        api_key: str = "",
        harness_bin: str = "",
        harness_args: str = "",
        timeout: float = 600.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model_name=model_name or "claude-default", **kwargs)
        self.explicit_model = model_name
        self.api_base = (api_base or "").strip()
        self.api_key = (api_key or "").strip()
        self.harness_bin = harness_bin.strip()
        self.extra_args = shlex.split(harness_args) if harness_args else []
        self.timeout = timeout

    def _get_bin(self) -> str:
        return _resolve_claude_bin(self.harness_bin)

    async def call_model(
        self,
        request: ModelRequest,
        env: BaseTaskEnv | None = None,
        step_timeout: float = 120.0,
    ) -> HarnessOutput:
        claude_bin = self._get_bin()
        tmp_root = Path(tempfile.mkdtemp(prefix=f"claude_eval_{request.sample_id}_"))
        try:
            env_ws = env.get_workspace_dir() if env is not None else None
            work_dir = env_ws if env_ws is not None else (tmp_root / "isolated_cwd")
            work_dir.mkdir(parents=True, exist_ok=True)

            prompt_text = _format_prompt_from_request(request)

            cmd: list[str] = [
                claude_bin,
                "-p",
                "--output-format",
                "json",
            ]
            if self.explicit_model and self.explicit_model != "default":
                cmd.extend(["--model", self.explicit_model])

            if request.eval_mode == EvalMode.BASE.value and env is None:
                cmd.extend(["--tools", ""])
            else:
                cmd.extend(["--permission-mode", "bypassPermissions", "--add-dir", str(work_dir)])

            cmd.extend(self.extra_args)

            proc_env = dict(os.environ)
            if self.api_base:
                proc_env["ANTHROPIC_BASE_URL"] = self.api_base
                if self.api_key:
                    proc_env["ANTHROPIC_AUTH_TOKEN"] = self.api_key

            t0 = time.perf_counter()
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(work_dir),
                env=proc_env,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=prompt_text.encode("utf-8")),
                    timeout=self.timeout,
                )
            except asyncio.TimeoutError:
                proc.kill()
                raise TimeoutError(f"claude -p 执行超过 {self.timeout}s 超时")

            latency_ms = (time.perf_counter() - t0) * 1000.0
            stdout_text = stdout_b.decode("utf-8", errors="ignore").strip()
            stderr_text = stderr_b.decode("utf-8", errors="ignore").strip()

            if proc.returncode != 0 and not stdout_text:
                raise RuntimeError(f"claude -p 退出码 {proc.returncode}: {stderr_text[-800:]}")

            raw_result = stdout_text
            turns = 1
            cost_usd = 0.0
            in_toks = 0
            out_toks = 0

            try:
                payload = json.loads(stdout_text)
                if isinstance(payload, list):
                    for item in reversed(payload):
                        if isinstance(item, dict) and ("result" in item or item.get("type") == "result"):
                            payload = item
                            break
                if isinstance(payload, dict):
                    if payload.get("is_error"):
                        raise RuntimeError(f"Claude Code 返回错误: {payload.get('result')}")
                    raw_result = str(payload.get("result") or "")
                    turns = int(payload.get("num_turns") or 1)
                    cost_usd = float(payload.get("total_cost_usd") or 0.0)
                    usage = payload.get("usage") or {}
                    in_toks = int(usage.get("input_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0)
                    out_toks = int(usage.get("output_tokens") or 0)
            except json.JSONDecodeError:
                pass

            ans, reason = split_think_content(raw_result)
            trace = list(request.messages) + [
                {
                    "role": "assistant",
                    "content": ans,
                    "reasoning_content": reason,
                    "tool_calls": None,
                }
            ]
            return HarnessOutput(
                content=ans,
                reasoning_content=reason,
                messages=trace,
                turns_used=turns,
                prompt_tokens=in_toks,
                completion_tokens=out_toks,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                harness_meta={"harness": "claude_code_cli"},
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
