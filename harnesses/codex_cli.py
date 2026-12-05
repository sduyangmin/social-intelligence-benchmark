"""OpenAI Codex CLI Harness 适配器（`codex exec` 无头批处理模式）。

核心工程保障：
1. 物理防泄题隔离：
   - 静态题 / 预测题自动在 `/tmp` 创建空白临时目录作为 `-C <cwd>`，严防 Codex 用内置 `rg/cat` 翻看仓库里的 `data/` 真值；
   - 代码复现 / 仿真沙盒题自动挂载 `env.get_workspace_dir()` 独立副本目录，由 Codex 原生 Bash/文件工具自主完成多步复现。
2. 同时支持两种测法：
   - 测官方 Codex（如 GPT 系列）：直接 `--harness codex`（或指定 `--model gpt-5.4`）；
   - 用 Codex Harness 套你们自己的基座（如本地 vLLM 部署的 `Qwen3.5-27B-Social`）：传入 `--api-base http://127.0.0.1:8000/v1 --model Qwen3.5-27B-Social`。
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

_CANDIDATE_CODEX_BINS = [
    "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex",
    str(Path.home() / ".local" / "bin" / "codex"),
]


def _resolve_codex_bin(explicit_bin: str = "") -> str:
    if explicit_bin:
        return explicit_bin
    env_bin = os.environ.get("CODEX_BIN", "").strip()
    if env_bin:
        return env_bin
    for cand in _CANDIDATE_CODEX_BINS:
        if Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which("codex")
    if found:
        return found
    raise FileNotFoundError(
        "未找到可用的 codex 可执行文件，请通过 --harness-bin /path/to/codex 或环境变量 CODEX_BIN 指定。"
    )


def _format_prompt_from_request(request: ModelRequest) -> str:
    parts: list[str] = []
    if request.freeze_time:
        parts.append(
            f"[STRICT TEMPORAL CUTOFF] 本题信息冻结截止时点为 {request.freeze_time}。"
            "若使用任何检索或外部知识，严禁引用该时点之后的事件或结果。"
        )
    if request.eval_mode == EvalMode.BASE.value and not request.tools:
        parts.append("[EVALUATION RULE] 当前为 Base 模式：请勿执行外部搜索或无关命令，仅依据题目给定信息直接推理作答。")

    for m in request.messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"[System]\n{content}")
        else:
            parts.append(content)
    return "\n\n".join(parts)


@register_harness("codex")
class CodexCLIHarness(BaseHarness):
    """调用真实 `codex exec` CLI 完成评测（支持静态推理与工作目录沙盒多步执行）。"""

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
        super().__init__(model_name=model_name or "codex-default", **kwargs)
        self.explicit_model = model_name
        self.api_base = (api_base or "").strip()
        self.api_key = (api_key or "").strip()
        self.harness_bin = harness_bin.strip()
        self.extra_args = shlex.split(harness_args) if harness_args else []
        self.timeout = timeout

    def _get_bin(self) -> str:
        return _resolve_codex_bin(self.harness_bin)

    async def call_model(
        self,
        request: ModelRequest,
        env: BaseTaskEnv | None = None,
        step_timeout: float = 120.0,
    ) -> HarnessOutput:
        codex_bin = self._get_bin()
        tmp_root = Path(tempfile.mkdtemp(prefix=f"codex_eval_{request.sample_id}_"))
        try:
            env_ws = env.get_workspace_dir() if env is not None else None
            work_dir = env_ws if env_ws is not None else (tmp_root / "isolated_cwd")
            work_dir.mkdir(parents=True, exist_ok=True)

            out_msg_file = tmp_root / "last_message.txt"
            prompt_text = _format_prompt_from_request(request)

            sandbox_mode = (
                "workspace-write"
                if (env is not None or request.eval_mode != EvalMode.BASE.value)
                else "read-only"
            )

            cmd: list[str] = [
                codex_bin,
                "exec",
                "--json",
                "--skip-git-repo-check",
                "-C",
                str(work_dir),
                "-s",
                sandbox_mode,
                "-o",
                str(out_msg_file),
            ]

            if self.explicit_model and self.explicit_model != "default":
                cmd.extend(["-m", self.explicit_model])

            proc_env = dict(os.environ)
            if self.api_base:
                provider_cfg = (
                    f'model_providers.bench_custom={{name="bench_custom",'
                    f'base_url="{self.api_base}",env_key="BENCH_OPENAI_KEY",wire_api="chat"}}'
                )
                cmd.extend(["-c", provider_cfg, "-c", 'model_provider="bench_custom"'])
                proc_env["BENCH_OPENAI_KEY"] = self.api_key or "EMPTY"

            if request.eval_mode == EvalMode.BASE.value and env is None:
                cmd.extend(["-c", 'web_search="disabled"'])

            cmd.extend(self.extra_args)
            cmd.append("-")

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
                raise TimeoutError(f"codex exec 执行超过 {self.timeout}s 超时")

            latency_ms = (time.perf_counter() - t0) * 1000.0
            stdout_text = stdout_b.decode("utf-8", errors="ignore")
            stderr_text = stderr_b.decode("utf-8", errors="ignore")

            if proc.returncode != 0 and not out_msg_file.exists():
                raise RuntimeError(f"codex exec 退出码 {proc.returncode}: {stderr_text[-800:]}")

            in_toks = 0
            out_toks = 0
            steps = 0
            reasoning_chunks: list[str] = []
            streamed_last_msg = ""

            for line in stdout_text.splitlines():
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                ev_type = ev.get("type", "")
                if ev_type == "turn.completed":
                    usage = ev.get("usage") or {}
                    in_toks += int(usage.get("input_tokens") or 0)
                    out_toks += int(usage.get("output_tokens") or 0)
                elif ev_type == "item.completed":
                    item = ev.get("item") or {}
                    itype = item.get("type", "")
                    if itype == "command_execution":
                        steps += 1
                    elif itype == "reasoning" and item.get("text"):
                        reasoning_chunks.append(str(item["text"]).strip())
                    elif itype in ("agent_message", "message") and item.get("text"):
                        streamed_last_msg = str(item["text"])

            final_raw = (
                out_msg_file.read_text(encoding="utf-8").strip()
                if out_msg_file.exists()
                else streamed_last_msg
            )
            ans, inline_reason = split_think_content(final_raw, "\n".join(reasoning_chunks))

            trace = list(request.messages) + [
                {
                    "role": "assistant",
                    "content": ans,
                    "reasoning_content": inline_reason,
                    "tool_calls": None,
                }
            ]
            return HarnessOutput(
                content=ans,
                reasoning_content=inline_reason,
                messages=trace,
                turns_used=max(1, steps + 1),
                prompt_tokens=in_toks,
                completion_tokens=out_toks,
                latency_ms=latency_ms,
                harness_meta={
                    "harness": "codex_cli",
                    "sandbox_mode": sandbox_mode,
                    "shell_commands_executed": steps,
                },
            )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
