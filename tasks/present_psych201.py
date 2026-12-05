"""现在 3.1：短期行为与即时决策 Psych-201（10 类行为机制）评测子模块。

负责人：依蔓

同时支持：
- 慢推理模型：输出 <<Choice>> 选择准确率；
- 快决策模型（如 jev）或概率输出模式：同时评估选项概率预测质量（Brier / NLL）。
"""

from __future__ import annotations

import math
from typing import Any

from core.base import BaseBenchmark
from core.metrics import multiclass_brier_score, normalize_prob_dict, parse_choice_answer
from core.registry import register_benchmark
from core.types import Ability, BenchSample, PredictionRecord

_DEMO = [
    {
        "sample_id": "psych201_risk_0001",
        "subset": "risk_choice",
        "prompt": (
            "Option A guarantees 30 points. Option B delivers 100 points with 30% chance, or 0 points with 70% chance.\n"
            "Previous trials: Participant chose <<A>> and received 30 points.\n"
            "Predict which option the participant will press next in <<X>> format."
        ),
        "options": ["A", "B"],
        "ground_truth": "A",
        "has_history": True,
    }
]


@register_benchmark("psych201")
class Psych201Benchmark(BaseBenchmark):
    ability = Ability.PRESENT.value

    def load_samples(self, split: str = "test", limit: int | None = None) -> list[BenchSample]:
        rows = self.read_records(split=split, fallback=_DEMO)
        if limit is not None:
            rows = rows[:limit]
        return [
            BenchSample(
                sample_id=str(r["sample_id"]),
                ability=self.ability,
                module=self.name,
                subset=str(r.get("subset", "decision")),
                messages=r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                ground_truth=str(r["ground_truth"]).strip().upper(),
                metadata={
                    "options": r.get("options", ["A", "B"]),
                    "has_history": bool(r.get("has_history", True)),
                    "generalization_split": r.get("generalization_split", "unseen_subject"),
                },
            )
            for r in rows
        ]

    def parse_prediction(
        self,
        sample: BenchSample,
        response_text: str,
        choice_probs: dict[str, float] | None = None,
    ) -> Any:
        return parse_choice_answer(response_text, sample.metadata.get("options"), choice_probs)

    def score_sample(self, sample: BenchSample, prediction: PredictionRecord) -> dict[str, float]:
        gt = str(sample.ground_truth).upper()
        acc = 1.0 if prediction.parsed_prediction == gt else 0.0
        scores: dict[str, float] = {"acc": acc}

        # 若快决策模型提供了选项概率分布，同时计算概率预测质量（Brier 与 NLL）
        if prediction.choice_probs:
            opts = sample.metadata.get("options") or list(prediction.choice_probs.keys())
            norm_p = normalize_prob_dict(prediction.choice_probs, opts)
            scores["prob_brier"] = multiclass_brier_score(norm_p, gt, opts)
            scores["nll"] = -math.log(max(norm_p.get(gt, 1e-6), 1e-6))
        return scores
