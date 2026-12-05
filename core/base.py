"""社会智能 Benchmark 抽象基类定义。

设计原则：
1. 静态题、多轮沙盒题、未来动态结算题共用同一个 BaseBenchmark 基类。
2. 生命周期拆分为三段解耦接口：
   - sync()             : [可选] 动态题库增量收题与平台结算结果回收（仅未来预测模块需重写）
   - load_samples() + create_env() + parse_prediction() : 题目加载、可选沙盒交互与模型输出解析
   - score_sample() + compute_group_metrics()           : 离线/重算判分（单题指标 + 数据集级分布/校准指标）
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .types import BenchSample, EvalMode, HarnessOutput, ModelRequest, PredictionRecord


class BaseHarness(ABC):
    """参评系统（上下文/记忆管理 Harness）统一抽象基类。

    核心设计：把 Harness 抽象为“上下文与记忆管理器”，主流程固定为三段式流水线：
        `pre_process(request)` -> `call_model(prepared, env)` -> `post_process(prepared, output)`

    使用方式：
    - `--harness none`：不添加任何上下文管理，直接调用模型 API；
    - `--harness codex` / `claude_code`：调用外部 CLI Harness；
    - 自定义 Harness：继承 `BaseHarness`，按需重写 `pre_process`（调 Prompt / 检索记忆）和
      `post_process`（持久化记忆 / 更新 Prompt 组件），`call_model` 默认已接好标准模型 API（含多轮沙盒工具循环）。
    """

    name: str = ""
    sequential: bool = False  # 若 post_process 需按样本顺序累积持久化记忆，子类可设为 True 自动串行调度
    default_tool_max_turns: int = 6  # 静态题挂载 Harness 辅助工具时，至少允许这些模型调用轮次

    def __init__(
        self,
        model_name: str | None = None,
        api_base: str | None = None,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        timeout: float = 180.0,
        memory_path: str = "",
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name or "Qwen3.5-27B-Social"
        self.api_base = api_base or "http://127.0.0.1:8000/v1"
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.memory_path = Path(memory_path) if memory_path else None
        self.memory_lock = asyncio.Lock()
        self.config = kwargs
        self._llm_client: Any = None

    @property
    def llm(self):
        """延迟构造标准 OpenAI/vLLM 模型调用客户端，仅在真正调 API 时实例化。"""
        if self._llm_client is None:
            from .solver import OpenAICompatibleSolver

            self._llm_client = OpenAICompatibleSolver(
                model_name=self.model_name,
                api_base=self.api_base,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
            )
        return self._llm_client

    async def pre_process(self, request: ModelRequest) -> ModelRequest:
        """前处理（可选重写）：在调用模型 API 前调整 Prompt、注入系统指令或检索持久化记忆。"""
        return request

    def get_harness_tools(self, request: ModelRequest) -> list[dict[str, Any]]:
        """返回 Harness 侧辅助工具的 OpenAI Function Tool Schema（如搜索、计算器、记忆/Skill 工具）。

        request.eval_mode == "base" 时自动禁用。
        """
        return []

    async def execute_harness_tool(
        self, tool_name: str, arguments: dict[str, Any], request: ModelRequest,
    ) -> str:
        """执行 Harness 侧辅助工具，返回传给模型的字符串观察结果。"""
        raise KeyError(f"未实现的 Harness 工具: {tool_name}")

    async def call_model(
        self,
        request: ModelRequest,
        env: BaseTaskEnv | None = None,
        step_timeout: float = 120.0,
    ) -> HarnessOutput:
        """模型调用核心：标准 OpenAI/vLLM API 对话与 Bench / Harness 两层工具的统一路由。"""
        history = [dict(m) for m in request.messages]
        env_tools = list(env.get_tools() if env is not None else (request.tools or []))
        env_tool_names = {
            name for t in env_tools
            if isinstance(name := (t.get("function") or {}).get("name"), str) and name
        }
        harness_tools = [] if request.eval_mode == EvalMode.BASE.value else list(self.get_harness_tools(request) or [])
        harness_tool_names = {
            name for t in harness_tools
            if isinstance(name := (t.get("function") or {}).get("name"), str) and name
        }
        collisions = env_tool_names & harness_tool_names
        if collisions:
            raise ValueError(f"Bench 工具与 Harness 工具重名冲突: {sorted(collisions)}")
        merged_tools = (env_tools + harness_tools) or None
        max_turns = max(request.max_turns, self.default_tool_max_turns) if harness_tools else max(1, request.max_turns)

        total_latency = 0.0
        total_prompt = 0
        total_comp = 0
        turns_used = 0
        last_content = ""
        last_reasoning = ""
        last_probs: dict[str, float] | None = None

        for turn_idx in range(max_turns):
            turns_used = turn_idx + 1
            step_req = ModelRequest(
                sample_id=request.sample_id,
                ability=request.ability,
                module=request.module,
                subset=request.subset,
                eval_mode=request.eval_mode,
                messages=history,
                tools=merged_tools,
                max_turns=max_turns,
                freeze_time=request.freeze_time,
            )
            step_out = await self.llm.generate_step(step_req)
            total_latency += step_out.latency_ms
            total_prompt += step_out.prompt_tokens
            total_comp += step_out.completion_tokens
            last_content = step_out.content
            last_reasoning = step_out.reasoning_content
            last_probs = step_out.choice_probs

            history.append(
                {
                    "role": "assistant",
                    "content": step_out.content,
                    "reasoning_content": step_out.reasoning_content,
                    "tool_calls": step_out.tool_calls,
                }
            )

            if not step_out.tool_calls or not merged_tools:
                break

            for tc in step_out.tool_calls:
                fn = tc.get("function") or {}
                fn_name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {"_raw": str(raw_args)}
                if not isinstance(parsed_args, dict):
                    parsed_args = {"_raw": str(raw_args)}

                try:
                    if fn_name in env_tool_names and env is not None:
                        obs = await asyncio.wait_for(env.step(fn_name, parsed_args), timeout=step_timeout)
                    elif fn_name in harness_tool_names:
                        obs = await asyncio.wait_for(
                            self.execute_harness_tool(fn_name, parsed_args, request), timeout=step_timeout,
                        )
                    else:
                        obs = f"[UnknownToolError] 未知或当前赛道禁用的工具: {fn_name}"
                except asyncio.TimeoutError:
                    obs = f"[ToolTimeoutError] 工具 {fn_name} 执行超过 {step_timeout}s 超时。"
                except Exception as err:
                    obs = f"[ToolExecutionError] {err}"

                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "name": fn_name,
                        "content": str(obs),
                        "reasoning_content": "",
                        "tool_calls": None,
                    }
                )

        harness_meta: dict[str, Any] = {"harness_type": self.name or type(self).__name__}
        if harness_tools:
            harness_meta["harness_tools"] = sorted(harness_tool_names)
        return HarnessOutput(
            content=last_content,
            reasoning_content=last_reasoning,
            choice_probs=last_probs,
            messages=history,
            turns_used=turns_used,
            prompt_tokens=total_prompt,
            completion_tokens=total_comp,
            latency_ms=total_latency,
            harness_meta=harness_meta,
        )

    async def post_process(self, request: ModelRequest, output: HarnessOutput) -> HarnessOutput:
        """后处理（可选重写）：模型调用完成后更新持久化记忆、提炼经验或调整后续 Prompt 组件。"""
        return output

    async def run_task(
        self,
        request: ModelRequest,
        env: BaseTaskEnv | None = None,
        step_timeout: float = 120.0,
    ) -> HarnessOutput:
        """Harness 主入口：前处理 -> 调用模型 API -> 后处理（子类通常无需重写此方法）。"""
        prepared = await self.pre_process(request)
        output = await self.call_model(prepared, env=env, step_timeout=step_timeout)
        return await self.post_process(prepared, output)


class BaseTaskEnv(ABC):
    """多轮交互任务沙盒环境基类（仅 REPRO-Bench-S 与 AgentSociety2 等交互模块需实现）。"""

    @abstractmethod
    def get_tools(self) -> list[dict[str, Any]]:
        """返回当前沙盒暴露给模型的 OpenAI Function Tool Schema 列表。"""

    @abstractmethod
    async def step(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """执行单步工具调用，返回传给 tool 角色的字符串观察结果。"""

    def get_workspace_dir(self) -> Path | None:
        """返回该题目独立的本地工作目录（供 Codex / Claude Code 等自带原生 Bash/文件工具的 CLI Harness 作为 cwd 运行）。"""
        return None

    async def collect_artifacts(self) -> dict[str, Any]:
        """任务结束交卷时，从沙盒收集用于判分的运行产物（如生成的回归表数值、仿真日志）。"""
        return {}

    async def close(self) -> None:
        """销毁容器或释放仿真资源（Runner 保证在 finally 中调用）。"""
        return None


class BaseBenchmark(ABC):
    """所有 Benchmark 子模块统一继承的抽象基类。"""

    # 子类必须声明的两个类属性
    name: str = ""      # 全局唯一模块标识，如 "mmlu_soc", "ssdatabench", "psych201", "repro_bench", "forecast"
    ability: str = ""   # 所属能力维度："past" | "present" | "future"

    def __init__(self, data_dir: str | Path | None = None, **kwargs: Any) -> None:
        self.data_dir = Path(data_dir) if data_dir else Path(__file__).resolve().parent.parent / "data" / self.name
        self.config = kwargs

    def read_records(
        self,
        split: str = "test",
        fallback: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """通用辅助读取器：优先读取 data/<module>/<split>.parquet，其次 .jsonl；未放数据时回退示例样本。"""
        parquet_path = self.data_dir / f"{split}.parquet"
        jsonl_path = self.data_dir / f"{split}.jsonl"
        if parquet_path.exists():
            import pandas as pd

            def _normalize_py_obj(val: Any) -> Any:
                if val is None:
                    return None
                if isinstance(val, dict):
                    return {k: _normalize_py_obj(v) for k, v in val.items()}
                if isinstance(val, (list, tuple)):
                    return [_normalize_py_obj(v) for v in val]
                if hasattr(val, "tolist"):
                    return _normalize_py_obj(val.tolist())
                try:
                    if bool(pd.isna(val)):
                        return None
                except (TypeError, ValueError):
                    pass
                return val

            rows = pd.read_parquet(parquet_path).to_dict(orient="records")
            return [_normalize_py_obj(row) for row in rows]
        if jsonl_path.exists():
            with open(jsonl_path, "r", encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
        if fallback is not None:
            return [dict(x) for x in fallback]
        raise FileNotFoundError(f"[{self.name}] 未找到题库文件: {parquet_path} 或 {jsonl_path}")

    # ------------------------------------------------------------------
    # 阶段 0（可选）：动态题库增量抓取与结算状态同步（未来预测模块专用）
    # ------------------------------------------------------------------
    def sync(self, **kwargs: Any) -> dict[str, Any]:
        """同步外部平台的新增题目与已结算结果。

        静态数据集无需重写（默认返回 static 提示）；
        未来预测模块在此实现：拉取新题归并入库 + 刷新在途 pending 题目的最新结算状态。
        """
        return {"module": self.name, "dynamic": False, "message": "静态数据集，无需同步"}

    # ------------------------------------------------------------------
    # 阶段 1：加载题目与（可选）创建多轮交互环境
    # ------------------------------------------------------------------
    @abstractmethod
    def load_samples(self, split: str = "test", limit: int | None = None) -> list[BenchSample]:
        """读取并返回标准化后的 BenchSample 列表。"""

    def create_env(self, sample: BenchSample) -> BaseTaskEnv | None:
        """若为多轮工具/沙盒任务，返回该题对应的 BaseTaskEnv 实例；静态单轮任务保持默认返回 None。"""
        return None

    # ------------------------------------------------------------------
    # 阶段 2：解析模型输出（框架已提前剥离 <think> 思考块）
    # ------------------------------------------------------------------
    @abstractmethod
    def parse_prediction(
        self,
        sample: BenchSample,
        response_text: str,
        choice_probs: dict[str, float] | None = None,
    ) -> Any:
        """从模型剥离 <think> 后的正式回答文本（或快决策模型的选项概率）中提取结构化预测值。"""

    # ------------------------------------------------------------------
    # 阶段 3：判分与聚合（与模型推理解耦，支持结算后随时重算）
    # ------------------------------------------------------------------
    @abstractmethod
    def score_sample(
        self,
        sample: BenchSample,
        prediction: PredictionRecord,
    ) -> dict[str, float]:
        """对单道【已判定 (status == 'resolved')】题目计算数值指标字典，如 {'acc': 1.0, 'brier': 0.09}。

        注：status != 'resolved'（如 pending / cancelled / disputed）的题目由外层 Runner 自动分流统计，
        不会进入此函数，子模块无需重复判断未决状态。
        """

    def compute_group_metrics(
        self,
        resolved_pairs: list[tuple[BenchSample, PredictionRecord, dict[str, float]]],
        all_samples: list[BenchSample],
        all_predictions: dict[str, PredictionRecord],
    ) -> dict[str, Any]:
        """计算无法靠单题简单平均得到的【数据集级/群体级】聚合指标（可选重写）。

        典型用途：
        - SSDataBench / AttitudeSurvey：计算群体选项分布偏差（JSD/L1）、两变量关联误差；
        - Forecast（未来预测）：计算整体校准度（ECE）、跨平台独立事件（event_id）去重得分、按平台/期限细分榜单。
        """
        return {}
