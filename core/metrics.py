"""各子模块通用的答案解析器与标准统计/概率评分函数库。

统一封装选择题解析、JSON 概率解析、Brier Score、RPS、ECE 校准度与群体分布距离（JSD/L1），
避免各子模块负责人重复手写公式导致口径不一致。
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", flags=re.DOTALL)
_DOUBLE_ANGLE_RE = re.compile(r"<<\s*([A-Za-z0-9_+-]+)\s*>>")
_BOXED_CHOICE_RE = re.compile(
    r"(?:答案|选择|选项|answer|choice|option)\s*(?:是|为|:|：)?\s*\**([A-Z])\**",
    flags=re.IGNORECASE,
)
_STANDALONE_LETTER_RE = re.compile(r"\b([A-Z])\b")


def parse_choice_answer(
    text: str,
    valid_options: list[str] | None = None,
    choice_probs: dict[str, float] | None = None,
) -> str:
    """从模型正式输出（已剥离 <think>）中提取单选字母或 <<Option>> 标签。"""
    if choice_probs:
        best = max(choice_probs.items(), key=lambda kv: kv[1])[0]
        return best.strip().upper()

    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    # 1. Psych-201 风格 <<H>>
    m_angle = _DOUBLE_ANGLE_RE.findall(cleaned)
    if m_angle:
        cand = m_angle[-1].strip().upper()
        if not valid_options or cand in valid_options:
            return cand

    # 2. JSON 格式 {"answer": "B"} 或 {"choice": "B"}
    obj = parse_json_object(cleaned)
    if isinstance(obj, dict):
        for key in ("answer", "choice", "option", "prediction"):
            if key in obj and isinstance(obj[key], str):
                cand = obj[key].strip().upper()
                if not valid_options or cand in valid_options:
                    return cand

    # 3. 整段本身就是单个选项字母
    if len(cleaned) == 1 and cleaned.upper().isalpha():
        cand = cleaned.upper()
        if not valid_options or cand in valid_options:
            return cand

    # 4. 显式“答案：B / Answer: B”
    m_box = _BOXED_CHOICE_RE.findall(cleaned)
    if m_box:
        cand = m_box[-1].upper()
        if not valid_options or cand in valid_options:
            return cand

    # 5. 回退：取最后一个合法选项独立字母
    letters = _STANDALONE_LETTER_RE.findall(cleaned)
    if valid_options:
        valid_set = {v.upper() for v in valid_options}
        letters = [ch.upper() for ch in letters if ch.upper() in valid_set]
    return letters[-1].upper() if letters else ""


def parse_json_object(text: str) -> dict[str, Any] | None:
    """从文本中稳健提取最后一个合法 JSON 对象。"""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    try:
        val = json.loads(cleaned)
        if isinstance(val, dict):
            return val
    except Exception:
        pass

    matches = _JSON_BLOCK_RE.findall(cleaned)
    for raw in reversed(matches):
        try:
            val = json.loads(raw)
            if isinstance(val, dict):
                return val
        except Exception:
            continue
    return None


def normalize_prob_dict(raw_probs: dict[str, Any], options: list[str]) -> dict[str, float]:
    """将模型输出的各选项概率归一化为合法概率分布（缺失或全零时回退均匀分布）。"""
    k = len(options)
    if k == 0:
        return {}
    vals: dict[str, float] = {}
    for opt in options:
        v = raw_probs.get(opt)
        if v is None:
            # 大小写不敏感兜底匹配
            for rk, rv in raw_probs.items():
                if str(rk).strip().lower() == opt.strip().lower():
                    v = rv
                    break
        try:
            fv = float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            fv = 0.0
        # 兼容模型输出百分数（如 72 而非 0.72）
        vals[opt] = max(0.0, fv)

    total = sum(vals.values())
    if total <= 0.0:
        return {opt: 1.0 / k for opt in options}
    return {opt: vals[opt] / total for opt in options}


# ------------------------------------------------------------------
# 概率预测与分布对齐核心指标
# ------------------------------------------------------------------
def binary_brier_score(prob_yes: float, outcome: int | float) -> float:
    """二元事件 Brier Score: (p - y)^2，取值 [0, 1]，越小越好。"""
    p = min(1.0, max(0.0, float(prob_yes)))
    y = float(outcome)
    return (p - y) ** 2


def multiclass_brier_score(
    pred_probs: dict[str, float],
    true_option: str,
    options: list[str],
) -> float:
    """互斥多选题标准 Brier Score: 0.5 * sum_k (p_k - y_k)^2，归一化到 [0, 1]，与二元题同量纲。"""
    norm = normalize_prob_dict(pred_probs, options)
    total = 0.0
    for opt in options:
        y_k = 1.0 if opt == true_option else 0.0
        total += (norm[opt] - y_k) ** 2
    return 0.5 * total


def ranked_probability_score(
    pred_probs: dict[str, float],
    true_bucket: str,
    ordered_buckets: list[str],
) -> float:
    """有序分箱数值题的 Ranked Probability Score (RPS)，取值 [0, 1]，越小越好。

    相比普通多选 Brier，RPS 在累积分布函数（CDF）上计算平方误差，能够体现数值远近惩罚。
    """
    k = len(ordered_buckets)
    if k <= 1:
        return 0.0
    norm = normalize_prob_dict(pred_probs, ordered_buckets)
    cum_p = 0.0
    cum_y = 0.0
    sq_sum = 0.0
    for b in ordered_buckets[:-1]:
        cum_p += norm[b]
        if b == true_bucket:
            cum_y = 1.0
        sq_sum += (cum_p - cum_y) ** 2
    return sq_sum / (k - 1)


def expected_calibration_error(
    probs: list[float],
    outcomes: list[int | float],
    num_bins: int = 10,
) -> float:
    """计算预期校准误差 ECE（Expected Calibration Error），取值 [0, 1]，越小越校准。"""
    n = len(probs)
    if n == 0:
        return 0.0
    bins_p: list[list[float]] = [[] for _ in range(num_bins)]
    bins_y: list[list[float]] = [[] for _ in range(num_bins)]
    for p_raw, y_raw in zip(probs, outcomes):
        p = min(1.0, max(0.0, float(p_raw)))
        idx = min(num_bins - 1, int(p * num_bins))
        bins_p[idx].append(p)
        bins_y[idx].append(float(y_raw))

    ece = 0.0
    for bp, by in zip(bins_p, bins_y):
        if not bp:
            continue
        avg_p = sum(bp) / len(bp)
        avg_y = sum(by) / len(by)
        ece += (len(bp) / n) * abs(avg_p - avg_y)
    return ece


def js_divergence(p_dist: dict[str, float], q_dist: dict[str, float], keys: list[str]) -> float:
    """计算两个离散分布之间的 Jensen-Shannon 散度（以 2 为底，取值 [0, 1]，0 表示完全一致）。"""
    p = normalize_prob_dict(p_dist, keys)
    q = normalize_prob_dict(q_dist, keys)
    eps = 1e-12

    def _kl(a: dict[str, float], b: dict[str, float]) -> float:
        s = 0.0
        for k in keys:
            ak = a[k]
            if ak > eps:
                s += ak * math.log2(ak / max(b[k], eps))
        return s

    m = {k: 0.5 * (p[k] + q[k]) for k in keys}
    return max(0.0, min(1.0, 0.5 * _kl(p, m) + 0.5 * _kl(q, m)))


def l1_distribution_error(p_dist: dict[str, float], q_dist: dict[str, float], keys: list[str]) -> float:
    """总变差距离 TVD = 0.5 * sum |p_k - q_k|，取值 [0, 1]。"""
    p = normalize_prob_dict(p_dist, keys)
    q = normalize_prob_dict(q_dist, keys)
    return 0.5 * sum(abs(p[k] - q[k]) for k in keys)
