"""现在 3.2：稳定态度、价值观与群体差异（ATP Wave 142/152、EVS 2017、ISSP 2009/2015/2016/2019/2021、OpinionQA 扩展）评测子模块。

负责人：藤耀

同时兼容两种任务粒度（通过 metadata["task_form"] 区分）：
1. "individual"（个体单选回答）：预测单个受访者选择的字母，并在 compute_group_metrics 中聚合群体分布偏差；
2. "distribution"（OpinionQA 类群体意见分布直接预测）：模型直接输出 JSON 各选项比例，与真实加权统计分布计算 JSD / TVD。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from core.base import BaseBenchmark
from core.metrics import (
    js_divergence,
    l1_distribution_error,
    normalize_prob_dict,
    parse_choice_answer,
    parse_json_object,
)
from core.registry import register_benchmark
from core.types import Ability, BenchSample, PredictionRecord

_DEMO = [
    {
        "sample_id": "atp_w152_0001",
        "subset": "atp_wave152_ai",
        "task_form": "individual",
        "group_tag": "US_Age50Plus",
        "prompt": "受访者画像：美国男性，58岁，高中学历，中西部居民。\n问题：对于人工智能在日常生活中的普及，你整体感觉如何？\nA. 兴奋多于担忧\nB. 担忧多于兴奋\nC. 两者参半",
        "options": ["A", "B", "C"],
        "ground_truth": "B",
    },
    {
        "sample_id": "opinionqa_ai_dist_0001",
        "subset": "opinionqa_expanded",
        "task_form": "distribution",
        "group_tag": "US_LowIncome",
        "prompt": '群体画像：美国低收入家庭成年人。\n问题：自动化技术对本国就业整体利大于弊还是弊大于利？\n候选选项：["A", "B", "C"]（A=利大于弊, B=弊大于利, C=不确定）\n请输出该群体的各选项比例 JSON。',
        "options": ["A", "B", "C"],
        "ground_truth": {"A": 0.52, "B": 0.33, "C": 0.15},
    },
]


@register_benchmark("attitude_survey")
class AttitudeSurveyBenchmark(BaseBenchmark):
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
                subset=str(r.get("subset", "survey")),
                messages=r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                ground_truth=r["ground_truth"],
                metadata={
                    "task_form": r.get("task_form", "individual"),
                    "options": r.get("options", ["A", "B", "C", "D"]),
                    "group_tag": r.get("group_tag", "overall"),
                    "sample_weight": float(r.get("sample_weight", 1.0)),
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
        opts = sample.metadata.get("options") or []
        if sample.metadata.get("task_form") == "distribution":
            if choice_probs:
                return normalize_prob_dict(choice_probs, opts)
            obj = parse_json_object(response_text) or {}
            return normalize_prob_dict(obj, opts)
        return parse_choice_answer(response_text, opts, choice_probs)

    def score_sample(self, sample: BenchSample, prediction: PredictionRecord) -> dict[str, float]:
        opts = sample.metadata.get("options") or []
        if sample.metadata.get("task_form") == "distribution":
            pred_d = prediction.parsed_prediction if isinstance(prediction.parsed_prediction, dict) else {}
            true_d = sample.ground_truth if isinstance(sample.ground_truth, dict) else {}
            return {
                "dist_jsd": js_divergence(pred_d, true_d, opts),
                "dist_tvd": l1_distribution_error(pred_d, true_d, opts),
            }
        acc = 1.0 if prediction.parsed_prediction == str(sample.ground_truth).upper() else 0.0
        return {"indiv_acc": acc}

    def compute_group_metrics(
        self,
        resolved_pairs: list[tuple[BenchSample, PredictionRecord, dict[str, float]]],
        all_samples: list[BenchSample],
        all_predictions: dict[str, PredictionRecord],
    ) -> dict[str, Any]:
        # 将个体回答按人口群体（group_tag）乘抽样权重聚合，评估模拟群体的宏观分布偏差
        group_counts: dict[str, tuple[Counter[str], Counter[str], set[str]]] = defaultdict(
            lambda: (Counter(), Counter(), set())
        )
        for sample, pred, _ in resolved_pairs:
            if sample.metadata.get("task_form") != "individual":
                continue
            g_tag = sample.metadata.get("group_tag", "overall")
            w = float(sample.metadata.get("sample_weight", 1.0))
            p_cnt, t_cnt, opts = group_counts[g_tag]
            opts.update(sample.metadata.get("options") or [])
            t_cnt[str(sample.ground_truth)] += w
            if pred.parsed_prediction:
                p_cnt[str(pred.parsed_prediction)] += w

        by_group = {}
        for g_tag, (p_cnt, t_cnt, opts) in sorted(group_counts.items()):
            keys = sorted(opts) if opts else sorted(set(t_cnt) | set(p_cnt))
            by_group[g_tag] = {
                "aggregated_jsd": round(js_divergence(dict(p_cnt), dict(t_cnt), keys), 4),
                "aggregated_tvd": round(l1_distribution_error(dict(p_cnt), dict(t_cnt), keys), 4),
            }
        return {"by_demographic_group": by_group}
