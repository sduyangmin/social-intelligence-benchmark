"""过去 2.1：社会科学知识（SocialIQA + MMLU_QA 社科 12 子类）评测子模块。

负责人：王硕
"""

from __future__ import annotations

from typing import Any

from core.base import BaseBenchmark
from core.metrics import parse_choice_answer
from core.registry import register_benchmark
from core.types import Ability, BenchSample, PredictionRecord

_DEMO = [
    {
        "sample_id": "mmlu_microecon_0001",
        "subset": "high_school_microeconomics",
        "prompt": "当某种商品的需求价格弹性大于 1 时，厂商适度降价会使总收益如何变化？\nA. 减少\nB. 增加\nC. 不变\nD. 先减后增\n请直接给出最终选项字母。",
        "options": ["A", "B", "C", "D"],
        "ground_truth": "B",
    }
]


@register_benchmark("social_knowledge")
class SocialKnowledgeBenchmark(BaseBenchmark):
    """负责人实现点：将清洗好的 SocialIQA 与 MMLU 社科 12 科放入 data/social_knowledge/test.jsonl。"""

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
                subset=str(r.get("subset", "general")),
                messages=r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                ground_truth=str(r["ground_truth"]).strip().upper(),
                metadata={"options": r.get("options", ["A", "B", "C", "D"]), "question_type": r.get("question_type", "concept")},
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
        acc = 1.0 if prediction.parsed_prediction == sample.ground_truth else 0.0
        return {"acc": acc}
