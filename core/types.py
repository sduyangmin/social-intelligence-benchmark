"""社会智能 Benchmark 核心数据结构定义。

与 SFT 数据规范保持同构（共用 ability / messages / tools 格式），
并通过 ModelRequest 在物理层剥离 ground_truth，防止评测时真值泄漏。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Ability(str, Enum):
    PAST = "past"        # 过去：社会知识、经验规律与社科实验
    PRESENT = "present"  # 现在：人类行为、态度价值观与长期消费决策
    FUTURE = "future"    # 未来：社会事件与未来变化预测


class EvalMode(str, Enum):
    BASE = "base"                  # 仅用大模型自身能力直答，不挂外部检索或额外工作流
    FREE = "free"                  # 自由组合多模型、检索、工具与 Agent Harness
    AGENTSOCIETY = "agentsociety"  # 通过 Skill 接入 AgentSociety 仿真推演作答


class ResolutionStatus(str, Enum):
    """题目结算状态（静态数据集恒为 RESOLVED；未来预测数据集随平台结算动态流转）。"""

    RESOLVED = "resolved"          # 已正常判定，参与误差与准确率计分
    PENDING = "pending"            # 尚未判定（持续跟踪中），保存预测但不计入当前误差
    CANCELLED = "cancelled"        # 平台取消/退盘，单独记录不计分
    RULE_CHANGED = "rule_changed"  # 判定规则变更，单独记录不计分
    DISPUTED = "disputed"          # 争议事件，单独记录不计分


@dataclass
class BenchSample:
    """单道评测题目的统一标准结构（由各子模块 load_samples 产出）。"""

    sample_id: str
    ability: str                                # "past" | "present" | "future"
    module: str                                 # 子模块注册名，如 "mmlu_soc" / "repro_bench" / "forecast"
    subset: str = "default"                     # 子类名称，如具体学科、行为机制、预测领域
    messages: list[dict[str, Any]] = field(default_factory=list)  # 初始对话输入（通常为 system + user）
    tools: list[dict[str, Any]] | None = None   # 任务内生工具定义（静态题为 None，沙盒题由环境提供）
    max_turns: int = 1                          # 静态单轮题为 1；多轮沙盒/仿真题设为允许的最大交互步数
    status: str = ResolutionStatus.RESOLVED.value
    ground_truth: Any = None                    # 真值（静态题必填；未来预测未决题填 None）
    freeze_time: str | None = None              # 信息冻结截止时点（ISO-8601，防联网检索穿越）
    metadata: dict[str, Any] = field(default_factory=dict)  # 子模块自由扩展字段（如 event_id, market_prob, sample_weight）

    def to_model_request(self, eval_mode: str, env_tools: list[dict[str, Any]] | None = None) -> ModelRequest:
        """构造传给被测模型/Agent 的请求对象，物理剔除 ground_truth 等敏感字段。"""
        merged_tools = env_tools if env_tools is not None else self.tools
        copied_msgs = [dict(m) for m in self.messages]
        return ModelRequest(
            sample_id=self.sample_id,
            ability=self.ability,
            module=self.module,
            subset=self.subset,
            eval_mode=eval_mode,
            messages=copied_msgs,
            tools=merged_tools,
            max_turns=self.max_turns,
            freeze_time=self.freeze_time,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchSample:
        return cls(**data)


@dataclass
class ModelRequest:
    """暴露给被测模型（Solver）的只读安全输入（不含真值与内部评分元数据）。"""

    sample_id: str
    ability: str
    module: str
    subset: str
    eval_mode: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    max_turns: int = 1
    freeze_time: str | None = None


@dataclass
class SolverStepOutput:
    """被测模型单步响应结果。"""

    content: str = ""                                  # 剥离 <think> 后的正式回复正文
    reasoning_content: str = ""                        # 思考过程纯文本（不带 <think> 标签）
    tool_calls: list[dict[str, Any]] | None = None     # OpenAI 标准格式工具调用列表
    choice_probs: dict[str, float] | None = None       # 可选：快决策模型通过 Logprobs 提取的选项概率
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class HarnessOutput:
    """任意 Harness 框架完成单道题目（含内部多步推理/检索/沙盒工具交互）后的统一交卷结构。"""

    content: str = ""                                  # 剥离 <think> 后的最终提交正文
    reasoning_content: str = ""                        # 思考链或工作流中间推理摘要
    choice_probs: dict[str, float] | None = None       # 可选：选项概率分布
    messages: list[dict[str, Any]] = field(default_factory=list)  # 完整交互/工作流轨迹
    turns_used: int = 1                                # 模型/工具交互总步数
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0                              # 可选：多模型 API 调用成本记录
    harness_meta: dict[str, Any] = field(default_factory=dict)  # 记录模型组合、外挂工具配置等


@dataclass
class PredictionRecord:
    """落盘保存的单题预测记录（predictions.jsonl 每行对应一条，与判分阶段完全解耦）。"""

    sample_id: str
    module: str
    subset: str
    eval_mode: str
    model_name: str
    predicted_at: str                                  # 预测生成时间（UTC ISO-8601，用于核验先预测后判定）
    raw_content: str                                   # 模型最终轮正式输出文本（已剥离 <think>）
    harness_name: str = "none"                         # 参评 Harness 名称（如 none / codex / claude_code / memory_demo）
    reasoning_content: str = ""                        # 模型最终轮思考文本
    parsed_prediction: Any = None                      # 子模块 parse_prediction 解析后的结构化预测值
    choice_probs: dict[str, float] | None = None       # 可选：Logprobs 概率分布
    messages: list[dict[str, Any]] = field(default_factory=list)  # 完整交互轨迹（训评同构格式）
    env_artifacts: dict[str, Any] = field(default_factory=dict)   # 沙盒运行产物摘要（代码复现/仿真使用）
    harness_meta: dict[str, Any] = field(default_factory=dict)    # Harness 配置与模型组合元数据
    turns_used: int = 1
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PredictionRecord:
        return cls(**data)


@dataclass
class ModuleEvalReport:
    """单个评测子模块的评分汇总报告。"""

    module: str
    ability: str
    eval_mode: str
    model_name: str
    evaluated_at: str
    counts: dict[str, int]                             # total / resolved / pending / cancelled / rule_changed / disputed / missing_pred / error_pred
    overall_metrics: dict[str, float]                  # 核心主指标与辅指标汇总
    subset_metrics: dict[str, dict[str, float]]        # 按 subset 分组指标
    harness_name: str = "none"
    extra_metrics: dict[str, Any] = field(default_factory=dict)  # 群体分布指标、校准度、按平台/期限分榜等
    efficiency: dict[str, float] = field(default_factory=dict)   # 平均延迟、平均 Token 消耗、平均轮数、成本

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
