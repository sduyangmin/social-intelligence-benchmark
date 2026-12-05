"""过去 2.3(1)：社科论文计算复现 REPRO-Bench-S（多轮沙盒工具交互模板）。

负责人：常佳毅

演示如何通过重写 `create_env(sample)` 将多轮 Bash/Docker 复现任务接入统一评测引擎。
Runner 会自动将其路由至受限并发池（sandbox_concurrency），并在任务结束时回收沙盒。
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
        "sample_id": "repro_econ_001",
        "subset": "easy",
        "prompt": (
            "请检查工作目录下的社科回归脚本并复现论文表 2 主效应系数，"
            '完成后在最终回复输出 JSON：{"reproducibility_score": 1~4, "coef": 数值}'
        ),
        "workspace_dir": "/tmp/mock_repro_001",
        "max_turns": 8,
        "ground_truth": {"reproducibility_score": 4, "coef": 0.142, "tol": 0.005},
    }
]


class ReproSandboxEnv(BaseTaskEnv):
    """负责人实现点：将此处替换为真实的 Docker 容器命令执行器（如 docker exec）。"""

    def __init__(self, sample: BenchSample) -> None:
        self.sample = sample
        self.executed_cmds: list[str] = []
        self._tmp_dir = Path(tempfile.mkdtemp(prefix=f"{sample.module}_{sample.sample_id}_"))
        src_dir = sample.metadata.get("workspace_dir")
        if src_dir and Path(src_dir).exists():
            shutil.copytree(src_dir, self._tmp_dir, dirs_exist_ok=True)

    def get_workspace_dir(self) -> Path | None:
        return self._tmp_dir

    def get_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "在当前论文复现容器工作目录内执行终端命令",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string", "description": "Shell 命令字符串"}},
                        "required": ["cmd"],
                    },
                },
            }
        ]

    async def step(self, tool_name: str, arguments: dict[str, Any]) -> str:
        cmd = str(arguments.get("cmd", ""))
        self.executed_cmds.append(cmd)
        # TODO: 接入真实沙盒容器执行命令并返回 stdout + stderr
        return "run_table2.py  data.dta\n[Mock Output] treat_coef = 0.1421 (p=0.0001)"

    async def collect_artifacts(self) -> dict[str, Any]:
        files = [str(p.relative_to(self._tmp_dir)) for p in self._tmp_dir.rglob("*") if p.is_file()]
        return {
            "executed_commands_count": len(self.executed_cmds),
            "workspace_files_count": len(files),
            "workspace_files": files[:50],
        }

    async def close(self) -> None:
        shutil.rmtree(self._tmp_dir, ignore_errors=True)


@register_benchmark("repro_bench")
class ReproBenchBenchmark(BaseBenchmark):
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
                subset=str(r.get("subset", "medium")),
                messages=r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                max_turns=int(r.get("max_turns", 15)),
                ground_truth=r["ground_truth"],
                metadata={"workspace_dir": r.get("workspace_dir", "")},
            )
            for r in rows
        ]

    def create_env(self, sample: BenchSample) -> BaseTaskEnv | None:
        return ReproSandboxEnv(sample)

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
        level_exact = 1.0 if pred.get("reproducibility_score") == gt.get("reproducibility_score") else 0.0

        coef_ok = 0.0
        if "coef" in gt and "coef" in pred:
            try:
                tol = float(gt.get("tol", 0.01))
                coef_ok = 1.0 if abs(float(pred["coef"]) - float(gt["coef"])) <= tol else 0.0
            except (TypeError, ValueError):
                coef_ok = 0.0

        return {"level_acc": level_exact, "item_repro_success": coef_ok}
