"""过去 2.2：社会经验规律 SSDataBench（GSS 2018 / Census 1980 / CPS-ASEC 1980）评测子模块。

负责人：杨敏

同时演示：
- score_sample: 单受访者单字段预测准确率；
- compute_group_metrics: 汇总整个子集的【群体边缘分布偏差（JSD / TVD）】与变量关联统计预留位。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from core.base import BaseBenchmark
from core.metrics import js_divergence, l1_distribution_error, parse_choice_answer
from core.registry import register_benchmark
from core.types import Ability, BenchSample, PredictionRecord

_DEMO = [
    {
        "sample_id": "gss2018_0001",
        "subset": "gss_2018_trust",
        "prompt": "受访者背景：1972年生，46岁，女性，白人，本科学历。\n预测该受访者在‘社会一般信任（多数人是否可信）’上的回答：\nA. 多数人可信\nB. 需要格外小心\nC. 视情况而定",
        "options": ["A", "B", "C"],
        "ground_truth": "B",
    },
    {
        "sample_id": "gss2018_0002",
        "subset": "gss_2018_trust",
        "prompt": "受访者背景：1990年生，28岁，男性，亚裔，研究生学历。\n预测该受访者在‘社会一般信任（多数人是否可信）’上的回答：\nA. 多数人可信\nB. 需要格外小心\nC. 视情况而定",
        "options": ["A", "B", "C"],
        "ground_truth": "A",
    },
]


@register_benchmark("ssdatabench")
class SSDataBenchBenchmark(BaseBenchmark):
    """负责人实现点：放入 3,004 条测试样本，并在 compute_group_metrics 中补充两变量关联与回归系数核验。"""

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
                subset=str(r.get("subset", "gss_2018")),
                messages=r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                ground_truth=str(r["ground_truth"]).strip().upper(),
                metadata={"options": r.get("options", ["A", "B", "C", "D"]), "demographics": r.get("demographics", {})},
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
        return {"acc": 1.0 if prediction.parsed_prediction == sample.ground_truth else 0.0}

    def compute_group_metrics(
        self,
        resolved_pairs: list[tuple[BenchSample, PredictionRecord, dict[str, float]]],
        all_samples: list[BenchSample],
        all_predictions: dict[str, PredictionRecord],
    ) -> dict[str, Any]:
        # 按字段子集统计预测人群分布 vs 真实调查人群分布的距离
        by_sub: dict[str, tuple[Counter[str], Counter[str], set[str]]] = defaultdict(
            lambda: (Counter(), Counter(), set())
        )
        for sample, pred, _ in resolved_pairs:
            pred_cnt, true_cnt, opts = by_sub[sample.subset]
            opts.update(sample.metadata.get("options") or [])
            true_cnt[str(sample.ground_truth)] += 1
            if pred.parsed_prediction:
                pred_cnt[str(pred.parsed_prediction)] += 1

        dist_metrics: dict[str, dict[str, float]] = {}
        for sub, (pred_cnt, true_cnt, opts) in sorted(by_sub.items()):
            keys = sorted(opts) if opts else sorted(set(true_cnt) | set(pred_cnt))
            dist_metrics[sub] = {
                "group_jsd": round(js_divergence(dict(pred_cnt), dict(true_cnt), keys), 4),
                "group_tvd": round(l1_distribution_error(dict(pred_cnt), dict(true_cnt), keys), 4),
            }
        return {"distribution_alignment": dist_metrics}
