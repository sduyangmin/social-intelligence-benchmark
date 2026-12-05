"""Benchmark 统一调度与评测引擎（Runner）。

核心能力：
1. M × N 正交调度：7 个题目子模块（BaseBenchmark）× 任意参评框架（BaseHarness）自由组合；
2. 物理双通道并发控制：
   - 静态单轮题走高并发协程池（static_concurrency，如 64）；
   - 多轮沙盒/仿真题走容器限流池（sandbox_concurrency，如 4），并严格保证环境 close() 回收。
3. 推理（predict）与判分（score）解耦，自动分流 resolved / pending / cancelled / rule_changed / disputed。
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .base import BaseBenchmark, BaseHarness, BaseTaskEnv
from .types import (
    BenchSample,
    EvalMode,
    ModuleEvalReport,
    PredictionRecord,
    ResolutionStatus,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _uses_sandbox_env(benchmark: BaseBenchmark, sample: BenchSample) -> bool:
    return type(benchmark).create_env is not BaseBenchmark.create_env or sample.max_turns > 1


class BenchmarkRunner:
    """统一评测执行器。"""

    def __init__(
        self,
        output_root: str | Path = "outputs",
        eval_mode: str = EvalMode.BASE.value,
        static_concurrency: int = 32,
        sandbox_concurrency: int = 4,
        step_timeout: float = 120.0,
    ) -> None:
        self.output_root = Path(output_root)
        self.eval_mode = eval_mode
        self.static_concurrency = max(1, static_concurrency)
        self.sandbox_concurrency = max(1, sandbox_concurrency)
        self.step_timeout = step_timeout

    def get_module_dir(self, run_id: str, module_name: str) -> Path:
        path = self.output_root / run_id / module_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------
    # 阶段 1：调用任意 BaseHarness 执行预测并落盘
    # ------------------------------------------------------------------
    async def predict_module(
        self,
        benchmark: BaseBenchmark,
        harness: BaseHarness,
        run_id: str,
        split: str = "test",
        limit: int | None = None,
        resume: bool = False,
        sample_ids: set[str] | list[str] | None = None,
    ) -> Path:
        mod_dir = self.get_module_dir(run_id, benchmark.name)
        pred_file = mod_dir / "predictions.jsonl"

        samples = benchmark.load_samples(split=split, limit=limit)
        wanted = {str(x).strip() for x in (sample_ids or []) if str(x).strip()}
        done_ids: set[str] = set()
        if resume and not wanted and pred_file.exists():
            with open(pred_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if not rec.get("error"):
                        done_ids.add(rec["sample_id"])

        if wanted:
            todo = [s for s in samples if s.sample_id in wanted]
            selection_status = f"指定重测 {len(todo)} 题"
        else:
            todo = [s for s in samples if s.sample_id not in done_ids]
            selection_status = f"已完成跳过 {len(done_ids)} 题"
        print(
            f"[{benchmark.name} | harness={harness.name}] 题库共 {len(samples)} 题 | "
            f"{selection_status} | 本次待评测 {len(todo)} 题"
        )
        if not todo:
            return pred_file

        is_seq = bool(getattr(harness, "sequential", False))
        static_sem = asyncio.Semaphore(1 if is_seq else self.static_concurrency)
        sandbox_sem = asyncio.Semaphore(1 if is_seq else self.sandbox_concurrency)
        write_lock = asyncio.Lock()

        write_mode = "a" if (resume or bool(wanted)) and pred_file.exists() else "w"
        completed = 0

        with open(pred_file, write_mode, encoding="utf-8") as fout:

            async def _run_and_save(sample: BenchSample) -> None:
                nonlocal completed
                sem = sandbox_sem if _uses_sandbox_env(benchmark, sample) else static_sem
                async with sem:
                    record = await self._execute_single_sample(benchmark, harness, sample)
                async with write_lock:
                    fout.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
                    fout.flush()
                    completed += 1
                    if completed % 20 == 0 or completed == len(todo):
                        print(f"  -> [{benchmark.name}] 进度: {completed}/{len(todo)}")

            if is_seq:
                for s in todo:
                    await _run_and_save(s)
            else:
                await asyncio.gather(*(_run_and_save(s) for s in todo))

        return pred_file

    async def _execute_single_sample(
        self,
        benchmark: BaseBenchmark,
        harness: BaseHarness,
        sample: BenchSample,
    ) -> PredictionRecord:
        env: BaseTaskEnv | None = None
        try:
            env = benchmark.create_env(sample)
            env_tools = env.get_tools() if env is not None else sample.tools
            req = sample.to_model_request(eval_mode=self.eval_mode, env_tools=env_tools)

            out = await harness.run_task(req, env=env, step_timeout=self.step_timeout)
            artifacts = await env.collect_artifacts() if env is not None else {}
            parsed_pred = benchmark.parse_prediction(sample, out.content, out.choice_probs)

            return PredictionRecord(
                sample_id=sample.sample_id,
                module=benchmark.name,
                subset=sample.subset,
                eval_mode=self.eval_mode,
                model_name=harness.model_name,
                harness_name=harness.name or type(harness).__name__,
                predicted_at=_utc_now_iso(),
                raw_content=out.content,
                reasoning_content=out.reasoning_content,
                parsed_prediction=parsed_pred,
                choice_probs=out.choice_probs,
                messages=out.messages,
                env_artifacts=artifacts,
                harness_meta=out.harness_meta,
                turns_used=out.turns_used,
                latency_ms=round(out.latency_ms, 2),
                prompt_tokens=out.prompt_tokens,
                completion_tokens=out.completion_tokens,
                cost_usd=round(out.cost_usd, 6),
                error=None,
            )
        except Exception as exc:
            return PredictionRecord(
                sample_id=sample.sample_id,
                module=benchmark.name,
                subset=sample.subset,
                eval_mode=self.eval_mode,
                model_name=harness.model_name,
                harness_name=harness.name or type(harness).__name__,
                predicted_at=_utc_now_iso(),
                raw_content="",
                messages=list(sample.messages),
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if env is not None:
                await env.close()

    # ------------------------------------------------------------------
    # 阶段 2：判分与报告生成（兼容任意 Harness 产出的 predictions.jsonl）
    # ------------------------------------------------------------------
    def score_module(
        self,
        benchmark: BaseBenchmark,
        run_id: str,
        split: str = "test",
        limit: int | None = None,
        reparse: bool = False,
    ) -> ModuleEvalReport:
        mod_dir = self.get_module_dir(run_id, benchmark.name)
        pred_file = mod_dir / "predictions.jsonl"
        if not pred_file.exists():
            raise FileNotFoundError(f"未找到预测结果文件: {pred_file}")

        samples = benchmark.load_samples(split=split, limit=limit)
        pred_map: dict[str, PredictionRecord] = {}
        with open(pred_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = PredictionRecord.from_dict(json.loads(line))
                    pred_map[rec.sample_id] = rec

        status_counter: Counter[str] = Counter()
        missing_pred = 0
        error_pred = 0

        resolved_pairs: list[tuple[BenchSample, PredictionRecord, dict[str, float]]] = []
        subset_buckets: dict[str, list[dict[str, float]]] = defaultdict(list)

        model_name = "unknown"
        harness_name = "none"
        eval_mode = self.eval_mode
        for p in pred_map.values():
            model_name = p.model_name
            harness_name = p.harness_name
            eval_mode = p.eval_mode
            break

        for sample in samples:
            status_counter[sample.status] += 1
            pred = pred_map.get(sample.sample_id)
            if pred is None:
                missing_pred += 1
                continue
            if pred.error:
                error_pred += 1
                continue

            if reparse:
                pred.parsed_prediction = benchmark.parse_prediction(
                    sample, pred.raw_content, pred.choice_probs
                )

            if sample.status == ResolutionStatus.RESOLVED.value:
                item_scores = benchmark.score_sample(sample, pred)
                resolved_pairs.append((sample, pred, item_scores))
                subset_buckets[sample.subset].append(item_scores)

        overall_metrics = _average_score_dicts([sc for _, _, sc in resolved_pairs])
        subset_metrics = {
            sub: _average_score_dicts(sc_list) for sub, sc_list in sorted(subset_buckets.items())
        }
        extra_metrics = benchmark.compute_group_metrics(resolved_pairs, samples, pred_map)

        valid_preds = [
            pred_map[s.sample_id]
            for s in samples
            if s.sample_id in pred_map and not pred_map[s.sample_id].error
        ]
        efficiency = {}
        if valid_preds:
            n_vp = len(valid_preds)
            efficiency = {
                "avg_latency_ms": round(sum(p.latency_ms for p in valid_preds) / n_vp, 2),
                "avg_prompt_tokens": round(sum(p.prompt_tokens for p in valid_preds) / n_vp, 1),
                "avg_completion_tokens": round(sum(p.completion_tokens for p in valid_preds) / n_vp, 1),
                "avg_turns": round(sum(p.turns_used for p in valid_preds) / n_vp, 2),
                "total_cost_usd": round(sum(p.cost_usd for p in valid_preds), 4),
            }

        counts = {
            "total": len(samples),
            "resolved": status_counter[ResolutionStatus.RESOLVED.value],
            "pending": status_counter[ResolutionStatus.PENDING.value],
            "cancelled": status_counter[ResolutionStatus.CANCELLED.value],
            "rule_changed": status_counter[ResolutionStatus.RULE_CHANGED.value],
            "disputed": status_counter[ResolutionStatus.DISPUTED.value],
            "scored": len(resolved_pairs),
            "missing_pred": missing_pred,
            "error_pred": error_pred,
        }

        report = ModuleEvalReport(
            module=benchmark.name,
            ability=benchmark.ability,
            eval_mode=eval_mode,
            model_name=model_name,
            harness_name=harness_name,
            evaluated_at=_utc_now_iso(),
            counts=counts,
            overall_metrics=overall_metrics,
            subset_metrics=subset_metrics,
            extra_metrics=extra_metrics,
            efficiency=efficiency,
        )

        report_path = mod_dir / "report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)

        return report


def _average_score_dicts(score_list: list[dict[str, float]]) -> dict[str, float]:
    if not score_list:
        return {}
    sums: dict[str, float] = defaultdict(float)
    cnts: dict[str, int] = defaultdict(int)
    for d in score_list:
        for k, v in d.items():
            if v is not None:
                sums[k] += float(v)
                cnts[k] += 1
    return {k: round(sums[k] / cnts[k], 4) for k in sorted(sums.keys()) if cnts[k] > 0}


def build_summary_markdown(run_id: str, reports: list[ModuleEvalReport]) -> str:
    """将多个子模块的评测报告汇总成可读的 Markdown 总榜（同时展示模型与 Harness）。"""
    lines = [
        f"# 社会智能 Benchmark 评测报告 (`{run_id}`)",
        "",
        "| 能力维度 | 子模块 | 评测形式 | Harness | 模型 | 总题数 | 已判定(计分) | 未决 | 异常 | 核心指标摘要 | 平均延迟(ms) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for r in reports:
        c = r.counts
        abnormal = c["cancelled"] + c["disputed"] + c["rule_changed"]
        metrics_str = ", ".join(f"`{k}={v:.4f}`" for k, v in r.overall_metrics.items()) or "暂无已结算题"
        lat = r.efficiency.get("avg_latency_ms", 0.0)
        lines.append(
            f"| `{r.ability}` | **{r.module}** | `{r.eval_mode}` | `{r.harness_name}` | `{r.model_name}` | "
            f"{c['total']} | {c['scored']} | {c['pending']} | {abnormal} | {metrics_str} | {lat:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)
