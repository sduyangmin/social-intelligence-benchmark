#!/usr/bin/env python3
"""社会智能 Benchmark 统一评测入口 CLI。

支持的 6 个标准子命令：
1. list          : 查看当前已注册的所有【评测题目子模块】与【参评 Harness 框架】
2. sync          : [动态模块专用] 增量抓取未来预测新题 + 同步最新已结算结果
3. export        : 导出脱敏纯题目考卷（不含 ground_truth），供外部独立 Harness 离线跑完再交卷
4. predict       : 调用指定的 Harness + 模型生成预测并落盘
5. score         : 对任意 Harness 产出的 predictions.jsonl 统一判分出榜
6. run           : 一键串联 predict + score（日常评测最常用，每次自动建独立时间戳目录）
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime
import json
import sys
from pathlib import Path

_BENCH_ROOT = Path(__file__).resolve().parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

import harnesses  # noqa: F401  自动注册所有内置与自定义 Harness 框架
import tasks  # noqa: F401      自动注册所有 7 个评测子模块
from core import (
    BenchmarkRunner,
    EvalMode,
    ModuleEvalReport,
    build_summary_markdown,
    get_benchmark,
    get_harness,
    list_benchmarks,
    list_harnesses,
)


def _resolve_target_modules(modules_arg: str) -> list[str]:
    all_mods = list(list_benchmarks().keys())
    if not modules_arg or modules_arg == "all":
        return all_mods
    if modules_arg in ("past", "present", "future"):
        return [name for name, cls in list_benchmarks().items() if cls.ability == modules_arg]
    chosen = [m.strip() for m in modules_arg.split(",") if m.strip()]
    for m in chosen:
        if m not in list_benchmarks():
            raise KeyError(f"未知模块 {m!r}，可选模块: {all_mods}")
    return chosen


def _build_harness(args: argparse.Namespace):
    return get_harness(
        args.harness,
        model_name=args.model,
        api_base=args.api_base,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        memory_path=args.memory_path,
        harness_bin=args.harness_bin,
        harness_args=args.harness_args,
    )


def cmd_list(_args: argparse.Namespace) -> None:
    reg = list_benchmarks()
    print(f"=== 1. 已注册评测题目子模块（共 {len(reg)} 个）===")
    print(f"{'模块名 (module)':<22} {'能力维度':<10} {'交互类型':<12} {'类名'}")
    print("-" * 72)
    for name, cls in reg.items():
        has_env = cls.create_env is not cls.__mro__[1].create_env
        has_sync = cls.sync is not cls.__mro__[1].sync
        kind = "动态结算" if has_sync else ("多轮沙盒" if has_env else "静态单轮")
        print(f"{name:<22} {cls.ability:<10} {kind:<12} {cls.__name__}")

    h_reg = list_harnesses()
    print(f"\n=== 2. 已注册参评 Harness 框架（共 {len(h_reg)} 个）===")
    print(f"{'Harness 名 (--harness)':<22} {'类名':<28} {'说明'}")
    print("-" * 72)
    for h_name, h_cls in h_reg.items():
        doc_first = ((h_cls.__doc__ or "").strip().splitlines() or [""])[0]
        print(f"{h_name:<22} {h_cls.__name__:<28} {doc_first[:40]}")


def cmd_sync(args: argparse.Namespace) -> None:
    targets = _resolve_target_modules(args.modules)
    for name in targets:
        bench_kwargs = {"data_dir": Path(args.data_root) / name} if args.data_root else {}
        bench = get_benchmark(name, **bench_kwargs)
        res = bench.sync(source_file=args.sync_source)
        print(f"[sync:{name}] {json.dumps(res, ensure_ascii=False)}")


def cmd_export(args: argparse.Namespace) -> None:
    """导出物理剥离了真值的公开题目文件，方便外部异构 Harness 离线推理后交卷。"""
    targets = _resolve_target_modules(args.modules)
    out_dir = Path(args.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in targets:
        bench_kwargs = {"data_dir": Path(args.data_root) / name} if args.data_root else {}
        bench = get_benchmark(name, **bench_kwargs)
        samples = bench.load_samples(split=args.split, limit=args.limit)
        dest = out_dir / f"{name}_public.jsonl"
        with open(dest, "w", encoding="utf-8") as f:
            for s in samples:
                req = s.to_model_request(eval_mode=args.eval_mode)
                f.write(json.dumps(asdict(req), ensure_ascii=False) + "\n")
        print(f"[export:{name}] 已导出 {len(samples)} 道脱敏题目 -> {dest}")


async def _async_predict(args: argparse.Namespace, targets: list[str]) -> list[str]:
    """校验指定题目后预测，返回实际运行的模块供后续判分。"""
    wanted_ids = [s.strip() for s in (args.sample_ids or "").split(",") if s.strip()]
    wanted = set(wanted_ids)
    found_ids: set[str] = set()
    benchmarks = []
    for name in targets:
        bench_kwargs = {"data_dir": Path(args.data_root) / name} if args.data_root else {}
        bench = get_benchmark(name, **bench_kwargs)
        if wanted:
            samples = bench.load_samples(split=args.split, limit=args.limit)
            matched_ids = wanted & {sample.sample_id for sample in samples}
            found_ids.update(matched_ids)
            if not matched_ids:
                continue
        benchmarks.append((name, bench))

    if wanted - found_ids:
        raise KeyError(f"在目标模块 {targets} 中未找到指定的 sample_id: {sorted(wanted - found_ids)}")

    harness = _build_harness(args)
    runner = BenchmarkRunner(
        output_root=args.output_dir,
        eval_mode=args.eval_mode,
        static_concurrency=args.concurrency,
        sandbox_concurrency=args.sandbox_concurrency,
    )
    for name, bench in benchmarks:
        pred_path = await runner.predict_module(
            benchmark=bench,
            harness=harness,
            run_id=args.run_id,
            split=args.split,
            limit=args.limit,
            resume=args.resume,
            sample_ids=wanted,
        )
        print(f"[predict:{name}] 预测已落盘 -> {pred_path}")
    return [name for name, _ in benchmarks]


def _run_score(args: argparse.Namespace, targets: list[str]) -> None:
    runner = BenchmarkRunner(
        output_root=args.output_dir,
        eval_mode=args.eval_mode,
    )
    reports = []
    for name in targets:
        bench_kwargs = {"data_dir": Path(args.data_root) / name} if args.data_root else {}
        bench = get_benchmark(name, **bench_kwargs)
        rep = runner.score_module(
            benchmark=bench,
            run_id=args.run_id,
            split=args.split,
            limit=args.limit,
            reparse=args.reparse,
        )
        reports.append(rep)
        print(f"[score:{name}] counts={rep.counts} | overall={rep.overall_metrics}")

    run_dir = Path(args.output_dir) / args.run_id
    merged_by_mod = {}
    for existing_rep in sorted(run_dir.glob("*/report.json")):
        data = json.loads(existing_rep.read_text(encoding="utf-8"))
        merged_by_mod[data["module"]] = data
    for rep in reports:
        merged_by_mod[rep.module] = rep.to_dict()

    all_reports = [ModuleEvalReport(**merged_by_mod[k]) for k in sorted(merged_by_mod.keys())]
    summary_md = build_summary_markdown(args.run_id, all_reports)
    summary_path = run_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    all_json_path = run_dir / "summary.json"
    all_json_path.write_text(
        json.dumps([r.to_dict() for r in all_reports], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n✅ 汇总榜单已生成：\n  - {summary_path}\n  - {all_json_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="社会智能 Benchmark 统一评测入口")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="列出所有已注册的评测题目模块与参评 Harness 框架")

    def _add_common_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--modules",
            default="all",
            help="要运行的模块名（逗号分隔，或填 all / past / present / future）",
        )
        p.add_argument("--data-root", default=None, help="题库根目录（默认使用 benchmark/data/<module>）")
        p.add_argument("--output-dir", default=str(_BENCH_ROOT / "outputs"), help="评测结果输出根目录")
        p.add_argument("--split", default="test", help="评测数据划分名称（默认 test）")
        p.add_argument("--limit", type=int, default=None, help="每个子模块最多评测前 N 题（调试用）")

    def _add_harness_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--harness",
            default="none",
            help="上下文管理 Harness：none（默认，直接调模型 API）/ codex / claude_code / memory_demo / mock 或自定义注册名",
        )
        p.add_argument("--memory-path", default="", help="持久化记忆文件路径（供自定义 Harness 读写记忆使用）")
        p.add_argument("--harness-bin", default="", help="显式指定 codex 或 claude CLI 可执行文件路径")
        p.add_argument("--harness-args", default="", help="透传给 codex exec 或 claude -p 的额外命令行参数")
        p.add_argument("--model", default=None, help="基座模型名称（none 默认 Qwen3.5-27B-Social；codex/claude_code 不传则用各自默认模型）")
        p.add_argument("--api-base", default=None, help="自定义 API 地址（不传时 none 默认 http://127.0.0.1:8000/v1，codex/claude_code 走官方默认）")
        p.add_argument("--api-key", default="EMPTY", help="API 密钥")
        p.add_argument(
            "--eval-mode",
            choices=[e.value for e in EvalMode],
            default=EvalMode.BASE.value,
            help="评测赛道：base（裸模型）/ free（自由 Harness）/ agentsociety（接入仿真）",
        )
        p.add_argument("--run-id", default=None, help="本次评测保存目录名（默认自动附带 harness+model+时间戳）")
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--max-tokens", type=int, default=4096)
        p.add_argument("--timeout", type=float, default=180.0)
        p.add_argument("--concurrency", type=int, default=32, help="静态单轮任务并发数")
        p.add_argument("--sandbox-concurrency", type=int, default=4, help="多轮沙盒任务最大并发容器数")
        p.add_argument(
            "--resume",
            action="store_true",
            help="开启断点续测/增量补测（需配合已有 --run-id；默认关闭，保证每次完整重跑）",
        )
        p.add_argument(
            "--sample-ids",
            default="",
            help="指定重测/只测的 sample_id（逗号分隔）；配合已有 --run-id 时仅重跑指定题目并追加更新，保留其余题目结果",
        )

    # sync
    p_sync = sub.add_parser("sync", help="同步动态数据集（抓取新预测题与最新已结算结果）")
    _add_common_args(p_sync)
    p_sync.add_argument("--sync-source", default=None, help="可选：外部平台同步快照文件路径")

    # export
    p_exp = sub.add_parser("export", help="导出不含真值的公开题目 JSONL（供外部 Harness 离线作答）")
    _add_common_args(p_exp)
    p_exp.add_argument("--export-dir", default=str(_BENCH_ROOT / "public_tasks"), help="导出目录")
    p_exp.add_argument("--eval-mode", default=EvalMode.FREE.value)

    # predict
    p_pred = sub.add_parser("predict", help="调用指定 Harness 执行预测并保存 predictions.jsonl")
    _add_common_args(p_pred)
    _add_harness_args(p_pred)

    # score
    p_score = sub.add_parser("score", help="对已生成的 predictions.jsonl 统一判分")
    _add_common_args(p_score)
    p_score.add_argument("--run-id", required=True, help="已生成预测结果的运行目录名")
    p_score.add_argument("--eval-mode", default=EvalMode.BASE.value)
    p_score.add_argument("--reparse", action="store_true", help="重新解析模型原始输出")

    # run
    p_run = sub.add_parser("run", help="一键执行指定 Harness 的预测与判分汇总")
    _add_common_args(p_run)
    _add_harness_args(p_run)
    p_run.add_argument("--reparse", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "list":
        cmd_list(args)
        return
    if args.command == "sync":
        cmd_sync(args)
        return
    if args.command == "export":
        cmd_export(args)
        return

    targets = _resolve_target_modules(args.modules)
    if not args.run_id and hasattr(args, "harness"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        harness_preview = _build_harness(args)
        safe_model = harness_preview.model_name.replace("/", "_")
        args.run_id = f"{safe_model}__{args.harness}__{args.eval_mode}__{ts}"

    if args.command == "predict":
        asyncio.run(_async_predict(args, targets))
    elif args.command == "score":
        _run_score(args, targets)
    elif args.command == "run":
        predicted_targets = asyncio.run(_async_predict(args, targets))
        _run_score(args, predicted_targets)


if __name__ == "__main__":
    main()
