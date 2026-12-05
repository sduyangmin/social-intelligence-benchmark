"""过去 2.3(2)：基于 AgentSociety2 的社会仿真实验（多轮 Skill/Tool 交互模板）。

负责人：李松蔚
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from core.base import BaseBenchmark, BaseTaskEnv
from core.metrics import parse_json_object
from core.registry import register_benchmark
from core.types import Ability, BenchSample, PredictionRecord

_DEMO = [
    {
        "sample_id": "as2_exp_001",
        "subset": "information_diffusion",
        "prompt": (
            "请围绕‘算法推荐强度对群体观点极化的影响’配置对照组与实验组仿真并运行，"
            '最后输出实验结论 JSON：{"effect_direction": "positive|negative|null", "reproducibility_score": 4}'
        ),
        "max_turns": 10,
        "ground_truth": {"effect_direction": "positive"},
    }
]


class AgentSocietySkillEnv(BaseTaskEnv):
    """负责人实现点：在此封装 AgentSociety2 场景初始化、仿真运行与结果读取 Skill。"""

    def __init__(self, sample: BenchSample) -> None:
        self.sample = sample
        self.sim_runs = 0
        self._tmp_dir = Path(tempfile.mkdtemp(prefix=f"{sample.module}_{sample.sample_id}_"))

    def get_workspace_dir(self) -> Path | None:
        return self._tmp_dir

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "run_agentsociety_experiment",
                    "description": "初始化社会仿真群体参数并执行实验返回统计指标",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "condition": {"type": "string", "description": "实验组或对照组参数配置"},
                        },
                        "required": ["condition"],
                    },
                },
            }
        ]

    async def step(self, tool_name: str, arguments: dict[str, Any]) -> str:
        self.sim_runs += 1
        # TODO: 转发至 AgentSociety2 Runtime 执行仿真
        return '{"control_polarization": 0.31, "treatment_polarization": 0.49, "p_value": 0.002}'

    async def collect_artifacts(self) -> dict[str, Any]:
        files = [str(p.relative_to(self._tmp_dir)) for p in self._tmp_dir.rglob("*") if p.is_file()]
        return {
            "simulation_calls": self.sim_runs,
            "workspace_files_count": len(files),
            "workspace_files": files[:50],
        }

    async def close(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)


@register_benchmark("agentsociety2")
class AgentSociety2Benchmark(BaseBenchmark):
    ability = Ability.PAST.value

    def load_samples(self, split: str = "test", limit: int | None = None) -> list[BenchSample]:
        rows = self.read_records(split=split, fallback=_DEMO)
        if limit is not None:
            rows = rows[:limit]
        return [
            BenchSample(
                sample_id=str(r["sample_id"]),
                ability=self.ability,
                module=self.name,
                subset=str(r.get("subset", "simulation")),
                messages=r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                max_turns=int(r.get("max_turns", 10)),
                ground_truth=r["ground_truth"],
            )
            for r in rows
        ]

    def create_env(self, sample: BenchSample) -> BaseTaskEnv | None:
        return AgentSocietySkillEnv(sample)

    def parse_prediction(
        self,
        sample: BenchSample,
        response_text: str,
        choice_probs: dict[str, float] | None = None,
    ) -> Any:
        return parse_json_object(response_text) or {}

    def score_sample(self, sample: BenchSample, prediction: PredictionRecord) -> dict[str, float]:
        pred = prediction.parsed_prediction or {}
        gt = sample.ground_truth or {}
        exec_ok = 1.0 if prediction.env_artifacts.get("simulation_calls", 0) > 0 else 0.0
        finding_match = 1.0 if pred.get("effect_direction") == gt.get("effect_direction") else 0.0
        return {"execution_complete": exec_ok, "finding_acc": finding_match}
