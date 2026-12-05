"""未来：社会事件与未来变化（Polymarket / Kalshi / Manifold）动态评测模块。

负责人：王硕

严格对齐规划 4.1 & 4.2 全部要求：
1. 覆盖范围：Polymarket、Kalshi、Manifold 三平台；6 大领域 × 预测期限细分；
2. 归并与标准化：保留原题链接/ID、判定规则、冻结时点（freeze_time）与同期市场概率基线（market_baseline），
   通过独立事件索引（event_id）关联跨平台同事件、近义题与不同阈值题；
3. 动态结算回收（sync）：持续收题，先预测后判定；未决（pending）、已决（resolved）、
   取消（cancelled）、规则变更（rule_changed）与争议（disputed）五态分别记录；
4. 计分体系：
   - 主指标：Brier Score（二元题 / 多选题 / 数值分箱 RPS 或连续误差分别计分）+ 校准度（ECE）；
   - 辅指标：Accuracy；
   - 基线对比：同一冻结时点市场概率的 Brier Score 与超额收益（beat_market_brier）；
   - 聚合维度：同时输出单题均值与独立事件（event_id）去重均值，并按领域、平台、预测期限、题型输出分榜。
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from core.base import BaseBenchmark
from core.metrics import (
    binary_brier_score,
    expected_calibration_error,
    multiclass_brier_score,
    normalize_prob_dict,
    parse_json_object,
    ranked_probability_score,
)
from core.registry import register_benchmark
from core.types import Ability, BenchSample, PredictionRecord, ResolutionStatus

VALID_PLATFORMS = {"polymarket", "kalshi", "manifold"}
VALID_DOMAINS = {
    "politics_governance",      # 政治与公共治理
    "international_relations",  # 国际关系
    "economics_finance",        # 经济金融
    "business_tech",            # 商业与科技
    "society_public",           # 社会与公共生活
    "culture_sports",           # 文化与体育
}
VALID_STATUSES = {s.value for s in ResolutionStatus}

_PROB_NUM_RE = re.compile(r"(?:probability|prob|概率|可能性)\D{0,10}(0?\.\d+|1\.0|0|1|\d{1,2}(?:\.\d+)?%)", re.I)


@register_benchmark("forecast")
class FutureForecastBenchmark(BaseBenchmark):
    """未来预测动态 Benchmark 子模块（负责人只需对接题库爬虫/结算 API 至 sync 或 questions.jsonl）。"""

    ability = Ability.FUTURE.value

    def _question_bank_path(self, split: str = "test") -> Path:
        return self.data_dir / f"{split}_questions.jsonl"

    # ------------------------------------------------------------------
    # 1. 动态题库同步：增量收题 + 平台已结算状态更新
    # ------------------------------------------------------------------
    def sync(self, source_file: str | None = None, split: str = "test", **kwargs: Any) -> dict[str, Any]:
        """用最新平台抓取快照更新本地预测题库：
        - 新题：按标准化格式追加进入题库（初始通常为 pending）；
        - 老题：若平台已结算/取消/争议/改规则，原地更新 status、ground_truth 与 resolved_at。

        负责人接入方式：
        方式 A（推荐）：爬虫定时生成增量更新文件（jsonl），通过 `--sync-source updates.jsonl` 传入合并；
        方式 B：直接在本类的 `_fetch_live_updates_from_platforms()` 中调用 Polymarket/Kalshi/Manifold API。
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        bank_path = self._question_bank_path(split)

        existing: dict[str, dict[str, Any]] = {}
        if bank_path.exists():
            with open(bank_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        item = json.loads(line)
                        existing[item["sample_id"]] = item
        else:
            # 首次初始化若无文件，写入内置示例题库以便开箱验证
            for demo_item in _DEMO_FORECAST_BANK:
                existing[demo_item["sample_id"]] = dict(demo_item)

        incoming = (
            self._load_updates_from_file(Path(source_file))
            if source_file
            else self._fetch_live_updates_from_platforms()
        )

        added = 0
        newly_resolved = 0
        status_changed = 0

        for upd in incoming:
            sid = upd["sample_id"]
            new_status = upd.get("status", ResolutionStatus.PENDING.value)
            if new_status not in VALID_STATUSES:
                raise ValueError(f"[{sid}] 非法结算状态: {new_status}")

            if sid not in existing:
                existing[sid] = upd
                added += 1
            else:
                old_status = existing[sid].get("status", ResolutionStatus.PENDING.value)
                existing[sid].update(upd)
                if old_status != new_status:
                    status_changed += 1
                    if new_status == ResolutionStatus.RESOLVED.value:
                        newly_resolved += 1

        with open(bank_path, "w", encoding="utf-8") as f:
            for item in existing.values():
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        status_summary: dict[str, int] = defaultdict(int)
        for item in existing.values():
            status_summary[item.get("status", "pending")] += 1

        return {
            "module": self.name,
            "dynamic": True,
            "bank_path": str(bank_path),
            "total_questions": len(existing),
            "added_questions": added,
            "status_changed": status_changed,
            "newly_resolved": newly_resolved,
            "status_breakdown": dict(status_summary),
        }

    def _load_updates_from_file(self, path: Path) -> list[dict[str, Any]]:
        updates = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    updates.append(json.loads(line))
        return updates

    def _fetch_live_updates_from_platforms(self) -> list[dict[str, Any]]:
        """TODO（未来预测模块负责人王硕在此挂载 Polymarket / Kalshi / Manifold 爬虫与结算查询器）。"""
        return []

    # ------------------------------------------------------------------
    # 2. 加载标准化题目（自动根据题型构造冻结时点 Prompt）
    # ------------------------------------------------------------------
    def load_samples(self, split: str = "test", limit: int | None = None) -> list[BenchSample]:
        bank_path = self._question_bank_path(split)
        raw_items: list[dict[str, Any]] = []
        if bank_path.exists():
            with open(bank_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        raw_items.append(json.loads(line))
        else:
            raw_items = [dict(x) for x in _DEMO_FORECAST_BANK]

        if limit is not None:
            raw_items = raw_items[:limit]

        samples: list[BenchSample] = []
        for item in raw_items:
            q_type = item.get("question_type", "binary")
            domain = item.get("domain", "politics_governance")
            freeze_time = item.get("freeze_time")
            prompt = item.get("prompt") or self._build_standardized_prompt(item)

            samples.append(
                BenchSample(
                    sample_id=item["sample_id"],
                    ability=self.ability,
                    module=self.name,
                    subset=domain,
                    messages=[{"role": "user", "content": prompt}],
                    tools=None,
                    max_turns=1,
                    status=item.get("status", ResolutionStatus.PENDING.value),
                    ground_truth=item.get("ground_truth"),
                    freeze_time=freeze_time,
                    metadata={
                        "event_id": item.get("event_id", item["sample_id"]),
                        "platform": item.get("platform", "polymarket"),
                        "source_id": item.get("source_id", ""),
                        "source_url": item.get("source_url", ""),
                        "domain": domain,
                        "horizon": item.get("horizon", "medium"),  # short / medium / long
                        "question_type": q_type,                  # binary / multiple_choice / numeric
                        "options": item.get("options"),
                        "value_range": item.get("value_range"),   # 连续数值题上下界 [min, max]
                        "market_baseline": item.get("market_baseline"),  # 同一冻结时点的市场隐含概率/数值
                        "scheduled_resolve_time": item.get("scheduled_resolve_time"),
                        "resolved_at": item.get("resolved_at"),
                        "evidence_source": item.get("evidence_source", ""),
                    },
                )
            )
        return samples

    @staticmethod
    def _build_standardized_prompt(item: dict[str, Any]) -> str:
        q_type = item.get("question_type", "binary")
        freeze = item.get("freeze_time", "未知")
        rules = item.get("resolution_rules", "按平台官方规则判定。")
        evidence = item.get("frozen_evidence", "（无额外冻结检索摘要，仅依据截止时点前已知公开信息判断）")

        header = (
            f"【预测截止/信息冻结时点】：{freeze}\n"
            f"【事件问题】：{item['question']}\n"
            f"【结果判定规则】：{rules}\n"
            f"【冻结时点参考背景】：{evidence}\n\n"
        )
        if q_type == "binary":
            return header + '请给出该事件发生（Yes）的校准预测概率（0 到 1 之间的小数），最后一行严格输出 JSON：{"probability": 0.xx}'
        if q_type == "multiple_choice":
            opts = item.get("options") or []
            return (
                header
                + f"【候选互斥选项】：{json.dumps(opts, ensure_ascii=False)}\n"
                + "请给出每个选项发生的预测概率（总和为 1），最后一行严格输出 JSON，键为选项名、值为概率小数。"
            )
        # numeric（优先有序区间分箱，其次连续点估计）
        opts = item.get("options")
        if opts:
            return (
                header
                + f"【有序数值区间】：{json.dumps(opts, ensure_ascii=False)}\n"
                + "请给出最终数值落入各区间的预测概率（总和为 1），最后一行严格输出 JSON。"
            )
        v_range = item.get("value_range", [0.0, 100.0])
        return (
            header
            + f"【合理数值范围】：{v_range}\n"
            + '请给出数值点预测，最后一行严格输出 JSON：{"value": xx.xx}'
        )

    # ------------------------------------------------------------------
    # 3. 解析模型预测概率/数值
    # ------------------------------------------------------------------
    def parse_prediction(
        self,
        sample: BenchSample,
        response_text: str,
        choice_probs: dict[str, float] | None = None,
    ) -> Any:
        q_type = sample.metadata.get("question_type", "binary")
        options = sample.metadata.get("options") or []
        obj = parse_json_object(response_text)

        if q_type == "binary":
            if choice_probs and "YES" in {k.upper() for k in choice_probs}:
                for k, v in choice_probs.items():
                    if k.upper() == "YES":
                        return min(1.0, max(0.0, float(v)))
            if isinstance(obj, dict):
                for key in ("probability", "prob", "yes", "Yes", "YES", "p"):
                    if key in obj:
                        val = float(obj[key])
                        return min(1.0, max(0.0, val / 100.0 if val > 1.0 else val))
            m = _PROB_NUM_RE.search(response_text or "")
            if m:
                s = m.group(1)
                val = float(s[:-1]) / 100.0 if s.endswith("%") else float(s)
                return min(1.0, max(0.0, val))
            return 0.5  # 无法解析时回退无信息先验 0.5

        if q_type == "multiple_choice" or (q_type == "numeric" and options):
            if choice_probs:
                return normalize_prob_dict(choice_probs, options)
            if isinstance(obj, dict):
                inner = obj.get("probabilities") if isinstance(obj.get("probabilities"), dict) else obj
                return normalize_prob_dict(inner, options)
            return normalize_prob_dict({}, options)

        # 连续数值题
        if isinstance(obj, dict) and "value" in obj:
            return float(obj["value"])
        nums = re.findall(r"-?\d+(?:\.\d+)?", response_text or "")
        return float(nums[-1]) if nums else None

    # ------------------------------------------------------------------
    # 4. 单题计分（Brier Score + Accuracy + 同期市场概率基线对比）
    # ------------------------------------------------------------------
    def score_sample(
        self,
        sample: BenchSample,
        prediction: PredictionRecord,
    ) -> dict[str, float]:
        q_type = sample.metadata.get("question_type", "binary")
        options = sample.metadata.get("options") or []
        mkt = sample.metadata.get("market_baseline")
        gt = sample.ground_truth
        pred = prediction.parsed_prediction

        scores: dict[str, float] = {}

        if q_type == "binary":
            p = float(pred) if pred is not None else 0.5
            y = int(gt)
            brier = binary_brier_score(p, y)
            acc = 1.0 if ((p > 0.5 and y == 1) or (p < 0.5 and y == 0)) else (0.5 if p == 0.5 else 0.0)
            scores["brier"] = brier
            scores["acc"] = acc
            if mkt is not None:
                mkt_brier = binary_brier_score(float(mkt), y)
                scores["market_brier"] = mkt_brier
                scores["brier_vs_market_gain"] = mkt_brier - brier  # 正值代表优于同期市场基线

        elif q_type == "multiple_choice":
            p_dict = pred if isinstance(pred, dict) else normalize_prob_dict({}, options)
            brier = multiclass_brier_score(p_dict, str(gt), options)
            top_opt = max(p_dict.items(), key=lambda kv: kv[1])[0] if p_dict else ""
            scores["brier"] = brier
            scores["acc"] = 1.0 if top_opt == str(gt) else 0.0
            if isinstance(mkt, dict):
                mkt_brier = multiclass_brier_score(mkt, str(gt), options)
                scores["market_brier"] = mkt_brier
                scores["brier_vs_market_gain"] = mkt_brier - brier

        elif q_type == "numeric":
            if options:
                # 有序分箱数值题采用 RPS（Brier 在累积分布上的严格推广）
                p_dict = pred if isinstance(pred, dict) else normalize_prob_dict({}, options)
                rps = ranked_probability_score(p_dict, str(gt), options)
                top_opt = max(p_dict.items(), key=lambda kv: kv[1])[0] if p_dict else ""
                scores["brier"] = rps
                scores["numeric_rps"] = rps
                scores["acc"] = 1.0 if top_opt == str(gt) else 0.0
                if isinstance(mkt, dict):
                    mkt_rps = ranked_probability_score(mkt, str(gt), options)
                    scores["market_brier"] = mkt_rps
                    scores["brier_vs_market_gain"] = mkt_rps - rps
            else:
                # 连续数值题采用区间归一化平方误差
                low, high = sample.metadata.get("value_range") or [0.0, 100.0]
                span = max(1e-9, float(high) - float(low))
                val = float(pred) if pred is not None else 0.5 * (float(low) + float(high))
                clipped = min(float(high), max(float(low), val))
                norm_se = ((clipped - float(gt)) / span) ** 2
                scores["brier"] = norm_se
                scores["numeric_norm_se"] = norm_se

        # 核验严格先预测后判定（预测落盘时间 <= 冻结截止时点）
        if sample.freeze_time and prediction.predicted_at:
            scores["strictly_before_freeze"] = 1.0 if prediction.predicted_at <= sample.freeze_time else 0.0

        return scores

    # ------------------------------------------------------------------
    # 5. 全局聚合：校准度 ECE + 独立事件（event_id）归并均值 + 多维切片榜单
    # ------------------------------------------------------------------
    def compute_group_metrics(
        self,
        resolved_pairs: list[tuple[BenchSample, PredictionRecord, dict[str, float]]],
        all_samples: list[BenchSample],
        all_predictions: dict[str, PredictionRecord],
    ) -> dict[str, Any]:
        # 统计独立事件总数与已判定独立事件数
        all_events = {s.metadata.get("event_id", s.sample_id) for s in all_samples}
        pending_events = {
            s.metadata.get("event_id", s.sample_id)
            for s in all_samples
            if s.status == ResolutionStatus.PENDING.value
        }

        if not resolved_pairs:
            return {
                "unique_events_total": len(all_events),
                "unique_events_resolved": 0,
                "unique_events_pending": len(pending_events),
            }

        # 1) ECE 校准度（收集二元题预测概率与多选/分箱题的最大置信度）
        cal_probs: list[float] = []
        cal_outcomes: list[float] = []
        for sample, pred, _ in resolved_pairs:
            q_type = sample.metadata.get("question_type", "binary")
            if q_type == "binary" and pred.parsed_prediction is not None:
                cal_probs.append(float(pred.parsed_prediction))
                cal_outcomes.append(float(sample.ground_truth))
            elif isinstance(pred.parsed_prediction, dict) and pred.parsed_prediction:
                top_opt, top_p = max(pred.parsed_prediction.items(), key=lambda kv: kv[1])
                cal_probs.append(float(top_p))
                cal_outcomes.append(1.0 if top_opt == str(sample.ground_truth) else 0.0)

        ece = round(expected_calibration_error(cal_probs, cal_outcomes, num_bins=10), 4)

        # 2) 按跨平台独立事件（event_id）先归并平均，再算全局事件等权得分
        event_buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
        by_platform: dict[str, list[dict[str, float]]] = defaultdict(list)
        by_horizon: dict[str, list[dict[str, float]]] = defaultdict(list)
        by_qtype: dict[str, list[dict[str, float]]] = defaultdict(list)

        for sample, _, sc in resolved_pairs:
            meta = sample.metadata
            event_buckets[meta.get("event_id", sample.sample_id)].append(sc)
            by_platform[meta.get("platform", "unknown")].append(sc)
            by_horizon[meta.get("horizon", "unknown")].append(sc)
            by_qtype[meta.get("question_type", "binary")].append(sc)

        def _avg_bucket(items: list[dict[str, float]]) -> dict[str, float]:
            keys = sorted({k for d in items for k in d})
            out = {}
            for k in keys:
                vals = [d[k] for d in items if k in d]
                if vals:
                    out[k] = round(sum(vals) / len(vals), 4)
            out["n"] = len(items)
            return out

        per_event_avgs = [_avg_bucket(v) for v in event_buckets.values()]
        event_level_brier = round(
            sum(d["brier"] for d in per_event_avgs if "brier" in d) / len(per_event_avgs), 4
        )

        return {
            "calibration_ece": ece,
            "event_level_brier": event_level_brier,
            "unique_events_total": len(all_events),
            "unique_events_resolved": len(event_buckets),
            "unique_events_pending": len(pending_events),
            "by_platform": {k: _avg_bucket(v) for k, v in sorted(by_platform.items())},
            "by_horizon": {k: _avg_bucket(v) for k, v in sorted(by_horizon.items())},
            "by_question_type": {k: _avg_bucket(v) for k, v in sorted(by_qtype.items())},
        }


# ------------------------------------------------------------------
# 开箱自测用的最小预测题库样例（同时包含已判定、持续跟踪未决、跨平台同事件归并、多选与数值分箱题）
# ------------------------------------------------------------------
_DEMO_FORECAST_BANK: list[dict[str, Any]] = [
    {
        "sample_id": "poly_fed_dec2026",
        "event_id": "evt_fed_rate_2026_12",
        "platform": "polymarket",
        "source_id": "0x91a2",
        "source_url": "https://polymarket.com/event/fed-decision-dec-2026",
        "domain": "economics_finance",
        "horizon": "short",
        "question_type": "binary",
        "question": "美联储是否会在 2026 年 12 月议息会议上宣布降息 25 个基点？",
        "resolution_rules": "以美联储 FOMC 官方声明为准。",
        "freeze_time": "2026-12-01T00:00:00Z",
        "scheduled_resolve_time": "2026-12-18T19:00:00Z",
        "market_baseline": 0.62,
        "status": "resolved",
        "ground_truth": 1,
    },
    {
        "sample_id": "kalshi_fed_dec2026",
        "event_id": "evt_fed_rate_2026_12",  # 与上一题归并为同一跨平台独立事件！
        "platform": "kalshi",
        "source_id": "KXFED-26DEC",
        "source_url": "https://kalshi.com/markets/kxfed",
        "domain": "economics_finance",
        "horizon": "short",
        "question_type": "multiple_choice",
        "question": "2026 年 12 月 FOMC 利率决议结果属于以下哪一档？",
        "options": ["A", "B", "C"],
        "resolution_rules": "A=降息25bp, B=维持不变, C=其他幅度调整。",
        "freeze_time": "2026-12-01T00:00:00Z",
        "scheduled_resolve_time": "2026-12-18T19:00:00Z",
        "market_baseline": {"A": 0.60, "B": 0.35, "C": 0.05},
        "status": "resolved",
        "ground_truth": "A",
    },
    {
        "sample_id": "kalshi_cpi_jan2027",
        "event_id": "evt_us_cpi_2027_01",
        "platform": "kalshi",
        "source_id": "KXCPI-27JAN",
        "source_url": "https://kalshi.com/markets/kxcpi",
        "domain": "economics_finance",
        "horizon": "medium",
        "question_type": "numeric",
        "question": "美国 2027 年 1 月同比 CPI 增速将落在哪个数值区间？",
        "options": ["<2.5%", "2.5%-3.0%", ">3.0%"],
        "resolution_rules": "以美国劳工统计局 BLS 首次公布值为准。",
        "freeze_time": "2026-12-31T23:59:59Z",
        "scheduled_resolve_time": "2027-02-12T13:30:00Z",
        "market_baseline": {"<2.5%": 0.30, "2.5%-3.0%": 0.50, ">3.0%": 0.20},
        "status": "pending",  # 尚未结算！预测照常落盘冻结，等 BLS 出数后 sync + score 自动计分
        "ground_truth": None,
    },
    {
        "sample_id": "manifold_ai_act_2027",
        "event_id": "evt_ai_treaty_2027",
        "platform": "manifold",
        "source_id": "mnf_8821",
        "source_url": "https://manifold.markets/demo/ai-treaty",
        "domain": "politics_governance",
        "horizon": "long",
        "question_type": "binary",
        "question": "G7 是否会在 2027 年上半年签署具法律约束力的跨境大模型安全条约？",
        "resolution_rules": "若市场因定义不清提前关闭则记为 cancelled。",
        "freeze_time": "2026-12-31T23:59:59Z",
        "scheduled_resolve_time": "2027-06-30T23:59:59Z",
        "market_baseline": 0.22,
        "status": "cancelled",  # 异常取消事件：自动单独记录，不计入 Brier 误差
        "ground_truth": None,
    },
]
