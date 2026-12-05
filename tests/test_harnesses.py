"""Regression tests for harnesses, the context pipeline, and targeted prediction."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.base import BaseHarness, BaseTaskEnv
from core.registry import get_harness, list_harnesses
from core.runner import BenchmarkRunner
from core.types import HarnessOutput, ModelRequest, SolverStepOutput
from run_bench import _async_predict, _build_harness, _resolve_target_modules, build_parser, main
from tasks.past_knowledge import SocialKnowledgeBenchmark


def make_request() -> ModelRequest:
    return ModelRequest(
        sample_id="sample-1", ability="past", module="social_knowledge",
        subset="sociology", eval_mode="base",
        messages=[{"role": "system", "content": "Follow the task."},
                  {"role": "user", "content": "Choose an answer."}],
        tools=[{"type": "function", "function": {"name": "inspect"}}],
        max_turns=3, freeze_time="2026-12-01T00:00:00Z",
    )


class PipelineHooks:
    async def pre_process(self, request):
        self.prepared = replace(request, messages=[{"role": "user", "content": "prepared prompt"}])
        return self.prepared

    async def post_process(self, request, output):
        self.post_request = request
        return replace(output, content="processed: " + output.content)


def tool_schema(name):
    return {"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": {}},
    }}


def tool_call(name, arguments="{}", call_id="call-1"):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


class ScriptedSolver:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.requests = []

    async def generate_step(self, request):
        self.requests.append(asdict(request))
        return next(self.outputs)


class AuxiliaryHarness(BaseHarness):
    name = "auxiliary_test"

    def __init__(self):
        super().__init__()
        self.registrations = []
        self.calls = []

    def get_harness_tools(self, request):
        self.registrations.append(request)
        return [tool_schema("search_memory")]

    async def execute_harness_tool(self, tool_name, arguments, request):
        self.calls.append((tool_name, arguments, request))
        return "memory observation"


class RecordingEnv(BaseTaskEnv):
    def __init__(self, tool_name="inspect"):
        self.tool_name = tool_name
        self.calls = []

    def get_tools(self):
        return [tool_schema(self.tool_name)]

    async def step(self, tool_name, arguments):
        self.calls.append((tool_name, arguments))
        return "bench observation"


class ToolRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_static_free_task_executes_harness_tool_and_finishes(self):
        harness = AuxiliaryHarness()
        request = replace(make_request(), eval_mode="free", tools=None, max_turns=1)
        original = asdict(request)
        harness._llm_client = ScriptedSolver(
            SolverStepOutput(tool_calls=[tool_call("search_memory", '{"query": "context"}')],
                             prompt_tokens=10, completion_tokens=3, latency_ms=2),
            SolverStepOutput(content="Final answer", prompt_tokens=20, completion_tokens=4,
                             latency_ms=5),
        )

        output = await harness.run_task(request)

        self.assertEqual(output.content, "Final answer")
        self.assertEqual(output.turns_used, 2)
        self.assertEqual(harness.calls, [("search_memory", {"query": "context"}, request)])
        self.assertEqual(harness.registrations, [request])
        self.assertEqual(output.harness_meta,
                         {"harness_type": "auxiliary_test", "harness_tools": ["search_memory"]})
        first, second = harness.llm.requests
        self.assertEqual(first["tools"], [tool_schema("search_memory")])
        self.assertEqual(first["max_turns"], 6)
        self.assertEqual(second["messages"][-1]["content"], "memory observation")
        self.assertEqual(second["messages"][-1]["tool_call_id"], "call-1")
        self.assertEqual((output.prompt_tokens, output.completion_tokens, output.latency_ms),
                         (30, 7, 7))
        self.assertEqual(asdict(request), original)

    async def test_base_mode_skips_harness_tools_and_routes_only_bench_tools(self):
        harness, env = AuxiliaryHarness(), RecordingEnv()
        harness._llm_client = ScriptedSolver(
            SolverStepOutput(tool_calls=[tool_call("search_memory", call_id="disabled"),
                                         tool_call("inspect", '{"path": "data"}', "bench")]),
            SolverStepOutput(content="Final answer"),
        )

        output = await harness.run_task(make_request(), env=env)

        self.assertEqual(harness.registrations, [])
        self.assertEqual(harness.calls, [])
        self.assertEqual(env.calls, [("inspect", {"path": "data"})])
        self.assertEqual(harness.llm.requests[0]["tools"], env.get_tools())
        self.assertEqual(harness.llm.requests[0]["max_turns"], 3)
        observations = harness.llm.requests[1]["messages"][-2:]
        self.assertEqual(observations[0]["content"],
                         "[UnknownToolError] 未知或当前赛道禁用的工具: search_memory")
        self.assertEqual(observations[0]["tool_call_id"], "disabled")
        self.assertEqual(observations[1]["content"], "bench observation")
        self.assertEqual(output.content, "Final answer")
        self.assertNotIn("harness_tools", output.harness_meta)

    async def test_free_mode_routes_both_tool_tiers_and_rejects_unknown_names(self):
        harness, env = AuxiliaryHarness(), RecordingEnv()
        request = replace(make_request(), eval_mode="free", tools=[tool_schema("stale")],
                          max_turns=8)
        harness._llm_client = ScriptedSolver(
            SolverStepOutput(tool_calls=[tool_call("inspect", '{"path": "data"}', "bench"),
                                         tool_call("search_memory", {"query": "context"}, "aux"),
                                         tool_call("stale", call_id="unknown")]),
            SolverStepOutput(content="Final answer"),
        )

        output = await harness.run_task(request, env=env)

        self.assertEqual(env.calls, [("inspect", {"path": "data"})])
        self.assertEqual(harness.calls, [("search_memory", {"query": "context"}, request)])
        self.assertEqual(harness.llm.requests[0]["tools"],
                         [tool_schema("inspect"), tool_schema("search_memory")])
        self.assertEqual(harness.llm.requests[0]["max_turns"], 8)
        observations = harness.llm.requests[1]["messages"][-3:]
        self.assertEqual([m["tool_call_id"] for m in observations], ["bench", "aux", "unknown"])
        self.assertEqual([m["content"] for m in observations],
                         ["bench observation", "memory observation",
                          "[UnknownToolError] 未知或当前赛道禁用的工具: stale"])
        self.assertEqual(output.content, "Final answer")

    async def test_duplicate_names_fail_before_model_or_tools_execute(self):
        for env in (RecordingEnv("search_memory"), None):
            with self.subTest(env=env):
                harness = AuxiliaryHarness()
                harness._llm_client = ScriptedSolver(SolverStepOutput(content="unused"))
                request = replace(make_request(), eval_mode="free",
                                  tools=[tool_schema("search_memory")])
                with self.assertRaises(ValueError) as caught:
                    await harness.run_task(request, env=env)
                self.assertEqual(str(caught.exception),
                                 "Bench 工具与 Harness 工具重名冲突: ['search_memory']")
                self.assertEqual(harness.llm.requests, [])
                self.assertEqual(harness.calls, [])
                if env is not None:
                    self.assertEqual(env.calls, [])

    async def test_malformed_or_non_object_arguments_are_wrapped_for_both_tiers(self):
        for raw in ('{broken', '[1, 2]', 'null', '42', '"text"', [1, 2]):
            with self.subTest(arguments=raw):
                harness, env = AuxiliaryHarness(), RecordingEnv()
                request = replace(make_request(), eval_mode="free")
                harness._llm_client = ScriptedSolver(
                    SolverStepOutput(tool_calls=[tool_call("inspect", raw, "bench"),
                                                 tool_call("search_memory", raw, "aux")]),
                    SolverStepOutput(content="Final answer"),
                )
                output = await harness.run_task(request, env=env)
                self.assertEqual(env.calls, [("inspect", {"_raw": str(raw)})])
                self.assertEqual(harness.calls,
                                 [("search_memory", {"_raw": str(raw)}, request)])
                self.assertEqual(output.content, "Final answer")

    async def test_request_tools_without_environment_produce_unknown_observation(self):
        harness = BaseHarness()
        harness._llm_client = ScriptedSolver(
            SolverStepOutput(tool_calls=[tool_call("inspect")]),
            SolverStepOutput(content="Final answer"),
        )
        output = await harness.run_task(make_request())
        self.assertEqual(output.content, "Final answer")
        self.assertEqual(harness.llm.requests[0]["tools"], make_request().tools)
        self.assertEqual(harness.llm.requests[1]["messages"][-1]["content"],
                         "[UnknownToolError] 未知或当前赛道禁用的工具: inspect")
        self.assertEqual(output.harness_meta, {"harness_type": "BaseHarness"})

    async def test_no_harness_keeps_bench_tools_available_in_base_mode(self):
        harness, env = get_harness("none"), RecordingEnv()
        harness._llm_client = ScriptedSolver(
            SolverStepOutput(tool_calls=[tool_call("inspect")]),
            SolverStepOutput(content="Final answer"),
        )
        output = await harness.run_task(make_request(), env=env)
        self.assertEqual(env.calls, [("inspect", {})])
        self.assertEqual(output.content, "Final answer")
        self.assertEqual(output.harness_meta, {"harness_type": "none"})


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    def memory_harness(self, **kwargs):
        self.assertIn("memory_demo", list_harnesses())
        return get_harness("memory_demo", **kwargs)

    def test_registry_and_cli_configuration(self):
        self.assertEqual(set(list_harnesses()), {"none", "memory_demo", "codex", "claude_code", "mock"})
        parser = build_parser()
        for command in ("predict", "run"):
            args = parser.parse_args([command])
            self.assertEqual(args.harness, "none")
            self.assertEqual(args.memory_path, "")
            self.assertEqual(args.sample_ids, "")
            args = parser.parse_args([command, "--harness", "memory_demo", "--memory-path", "memory.json"])
            self.assertEqual(_build_harness(args).memory_path, Path("memory.json"))

    async def test_pre_process_copies_request_and_injects_recent_file_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.json"
            notes = [f"note-{i}" for i in range(10)]
            path.write_text(json.dumps(notes), encoding="utf-8")
            harness = self.memory_harness(memory_path=str(path))
            request = make_request()
            original = asdict(request)
            prepared = await harness.pre_process(request)
            self.assertIsNot(prepared, request)
            self.assertEqual(asdict(request), original)
            self.assertEqual(asdict(replace(prepared, messages=request.messages)), original)
            context = json.dumps(prepared.messages)
            self.assertIn("note-9", context)
            self.assertNotIn("note-0", context)
            prepared.messages[-1]["content"] = "changed"
            self.assertEqual(asdict(request), original)

    async def test_memory_fallback_is_isolated_and_empty_request_is_copied(self):
        harness = self.memory_harness()
        request = make_request()
        prepared = await harness.pre_process(request)
        self.assertIsNot(prepared, request)
        self.assertIsNot(prepared.messages, request.messages)
        self.assertEqual(prepared.messages, request.messages)
        output = HarnessOutput(content="Consider social context.")
        self.assertIs(await harness.post_process(prepared, output), output)
        context = json.dumps((await harness.pre_process(request)).messages)
        self.assertIn(output.content, context)
        self.assertIn(request.subset, context)
        other = await self.memory_harness().pre_process(request)
        self.assertEqual(other.messages, request.messages)

    async def test_persistent_updates_survive_restarts_and_concurrent_posts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "memory.json"
            harness = self.memory_harness(memory_path=str(path))
            request = make_request()
            await harness.post_process(request, HarnessOutput(content="初始经验"))
            restarted = self.memory_harness(memory_path=str(path))
            await asyncio.gather(*(
                restarted.post_process(request, HarnessOutput(content=f"takeaway {i}"))
                for i in range(6)
            ))
            entries = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(len(entries), 7)
            self.assertEqual(restarted._memories, entries)
            self.assertIn("初始经验", json.dumps(entries, ensure_ascii=False))
            for i in range(6):
                self.assertIn(f"takeaway {i}", json.dumps(entries))

    async def test_takeaways_are_short_and_ignore_empty_output(self):
        harness = self.memory_harness()
        request = make_request()
        await harness.post_process(request, HarnessOutput(content=" \n "))
        self.assertEqual(harness._memories, [])
        await harness.post_process(request, HarnessOutput(content="use  context\n" * 100))
        self.assertEqual(len(harness._memories), 1)
        self.assertLess(len(harness._memories[0]), 300)
        self.assertIn(request.subset, harness._memories[0])
        self.assertNotIn("\n", harness._memories[0])

    async def test_runner_exposes_previous_sample_memory_in_order(self):
        harness = self.memory_harness()
        self.assertTrue(harness.sequential)
        seen = []

        async def answer(request, env=None, step_timeout=120.0):
            seen.append(request)
            await asyncio.sleep(0)
            return HarnessOutput(content=f"takeaway-{request.sample_id}")

        harness.call_model = answer
        with tempfile.TemporaryDirectory() as tmp:
            rows = [
                {"sample_id": f"sample-{i}", "prompt": "Choose A or B.", "ground_truth": "LABEL_ONLY"}
                for i in range(3)
            ]
            (Path(tmp) / "test.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            benchmark = SocialKnowledgeBenchmark(data_dir=tmp)
            samples = benchmark.load_samples()
            runner = BenchmarkRunner(output_root=tmp, static_concurrency=32)
            predictions = await runner.predict_module(benchmark, harness, run_id="memory-order")
            self.assertTrue(all(json.loads(line)["error"] is None
                                for line in predictions.read_text().splitlines()))
        self.assertEqual([r.sample_id for r in seen], [s.sample_id for s in samples])
        self.assertIn(f"takeaway-{samples[0].sample_id}", json.dumps(seen[1].messages))
        self.assertNotIn("LABEL_ONLY", json.dumps(harness._memories))

    async def test_mock_adapter_runs_pre_and_post_hooks(self):
        class HookedMock(PipelineHooks, list_harnesses()["mock"]):
            pass

        harness = HookedMock()
        output = await harness.run_task(replace(make_request(), tools=None))
        self.assertEqual(output.content, "processed: B")
        self.assertIs(harness.post_request, harness.prepared)
        self.assertEqual(output.messages[0]["content"], "prepared prompt")

    async def test_cli_adapters_run_pre_and_post_hooks_and_preserve_defaults(self):
        responses = {
            "codex": {"type": "item.completed", "item": {"type": "agent_message", "text": "B"}},
            "claude_code": {"type": "result", "result": "B", "num_turns": 1},
        }
        for name, response in responses.items():
            with self.subTest(harness=name):
                class HookedCLI(PipelineHooks, list_harnesses()[name]):
                    pass

                harness = HookedCLI(harness_bin="/unused/cli", memory_path="memory.json", custom_option=True)
                self.assertEqual(harness.model_name, "codex-default" if name == "codex" else "claude-default")
                self.assertEqual(harness.api_base, "")
                self.assertEqual(harness.memory_path, Path("memory.json"))
                self.assertTrue(harness.config["custom_option"])
                process = SimpleNamespace(returncode=0, communicate=AsyncMock(
                    return_value=(json.dumps(response).encode(), b"")))
                with patch("asyncio.create_subprocess_exec", new=AsyncMock(return_value=process)):
                    output = await harness.run_task(replace(make_request(), tools=None))
                self.assertEqual(output.content, "processed: B")
                self.assertIs(harness.post_request, harness.prepared)
                self.assertIn(b"prepared prompt", process.communicate.call_args.kwargs["input"])


class TargetedPredictionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data_root = self.root / "data"
        self.output_root = self.root / "outputs"
        data_dir = self.data_root / "social_knowledge"
        data_dir.mkdir(parents=True)
        rows = [
            {"sample_id": f"sample-{i}", "prompt": "Choose A or B.", "ground_truth": "B"}
            for i in range(3)
        ]
        (data_dir / "test.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        (data_dir / "validation.jsonl").write_text(json.dumps({
            "sample_id": "validation-0", "prompt": "Choose A or B.", "ground_truth": "B",
        }), encoding="utf-8")
        self.benchmark = SocialKnowledgeBenchmark(data_dir=data_dir)
        self.harness = BaseHarness()
        self.harness.call_model = AsyncMock(return_value=HarnessOutput(content="A"))
        self.runner = BenchmarkRunner(output_root=self.output_root)

    def cli_args(self, command="predict", *extra):
        return [
            command, "--modules", "all", "--harness", "mock", "--run-id", "targeted",
            "--data-root", str(self.data_root), "--output-dir", str(self.output_root), *extra,
        ]

    def called_ids(self):
        return [call.args[0].sample_id for call in self.harness.call_model.call_args_list]

    def test_targeted_prediction_appends_and_score_uses_latest_record(self):
        for resume, sample_ids in ((False, ["sample-1"]), (True, {" sample-1 ", ""})):
            with self.subTest(resume=resume):
                self.harness.call_model.return_value = HarnessOutput(content="A")
                pred_file = asyncio.run(self.runner.predict_module(
                    self.benchmark, self.harness, "rerun"))
                original_lines = pred_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(original_lines), 3)
                self.assertEqual(self.runner.score_module(
                    self.benchmark, "rerun").overall_metrics, {"acc": 0.0})

                self.harness.call_model.reset_mock()
                self.harness.call_model.return_value = HarnessOutput(content="B")
                asyncio.run(self.runner.predict_module(
                    self.benchmark, self.harness, "rerun", resume=resume, sample_ids=sample_ids))

                self.assertEqual(self.called_ids(), ["sample-1"])
                lines = pred_file.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 4)
                self.assertEqual(lines[:3], original_lines)
                self.assertEqual(json.loads(lines[-1])["sample_id"], "sample-1")
                self.assertEqual(json.loads(lines[-1])["parsed_prediction"], "B")
                report = self.runner.score_module(self.benchmark, "rerun")
                self.assertEqual(report.counts["scored"], 3)
                self.assertEqual(report.counts["missing_pred"], 0)
                self.assertEqual(report.overall_metrics, {"acc": 0.3333})

    def test_empty_ids_preserve_resume_and_full_rerun_behavior(self):
        for sample_ids in (None, [], set(), ["", " "]):
            with self.subTest(sample_ids=sample_ids):
                self.harness.call_model.return_value = HarnessOutput(content="A")
                pred_file = asyncio.run(self.runner.predict_module(
                    self.benchmark, self.harness, "full"))
                original = pred_file.read_bytes()
                self.harness.call_model.reset_mock()
                asyncio.run(self.runner.predict_module(
                    self.benchmark, self.harness, "full", resume=True, sample_ids=sample_ids))
                self.harness.call_model.assert_not_called()
                self.assertEqual(pred_file.read_bytes(), original)

                self.harness.call_model.return_value = HarnessOutput(content="B")
                asyncio.run(self.runner.predict_module(
                    self.benchmark, self.harness, "full", resume=False, sample_ids=sample_ids))
                self.assertCountEqual(self.called_ids(), [f"sample-{i}" for i in range(3)])
                records = [json.loads(line) for line in pred_file.read_text().splitlines()]
                self.assertEqual(len(records), 3)
                self.assertTrue(all(record["parsed_prediction"] == "B" for record in records))

    def test_async_predict_rejects_unknown_ids_before_any_model_call(self):
        args = build_parser().parse_args(self.cli_args())
        args.sample_ids = " sample-0 , missing-z, missing-a , missing-z "
        targets = _resolve_target_modules(args.modules)
        with patch("run_bench._build_harness", return_value=self.harness):
            with self.assertRaises(KeyError) as caught:
                asyncio.run(_async_predict(args, targets))
        self.assertEqual(caught.exception.args[0],
                         f"在目标模块 {targets} 中未找到指定的 sample_id: ['missing-a', 'missing-z']")
        self.harness.call_model.assert_not_called()
        self.assertFalse(self.output_root.exists())

    def test_async_predict_selects_multiple_modules_and_preserves_unrelated_files(self):
        args = build_parser().parse_args(self.cli_args())
        args.sample_ids = " sample-1, poly_fed_dec2026, sample-1, , "
        unrelated = self.output_root / args.run_id / "psych201" / "predictions.jsonl"
        unrelated.parent.mkdir(parents=True)
        unrelated.write_text('{"sample_id": "existing"}\n', encoding="utf-8")
        original = unrelated.read_bytes()
        with patch("run_bench._build_harness", return_value=self.harness):
            matched = asyncio.run(_async_predict(args, _resolve_target_modules(args.modules)))
        self.assertCountEqual(matched, ["social_knowledge", "forecast"])
        self.assertCountEqual(self.called_ids(), ["sample-1", "poly_fed_dec2026"])
        self.assertEqual(unrelated.read_bytes(), original)
        run_dir = self.output_root / args.run_id
        self.assertEqual({path.name for path in run_dir.iterdir()},
                         {"social_knowledge", "forecast", "psych201"})
        for name in matched:
            records = (run_dir / name / "predictions.jsonl").read_text().splitlines()
            self.assertEqual(len(records), 1)
            self.assertIsNone(json.loads(records[0])["error"])

    def test_async_predict_validation_respects_split_and_limit(self):
        for extra, sample_id in ((["--limit", "1"], "sample-1"),
                                 (["--split", "validation"], "sample-0")):
            with self.subTest(extra=extra):
                args = build_parser().parse_args(self.cli_args("predict", *extra))
                args.sample_ids = sample_id
                with patch("run_bench._build_harness", return_value=self.harness):
                    with self.assertRaises(KeyError):
                        asyncio.run(_async_predict(args, _resolve_target_modules(args.modules)))
                self.harness.call_model.assert_not_called()
                self.assertFalse(self.output_root.exists())

        args = build_parser().parse_args(self.cli_args(
            "predict", "--split", "validation", "--limit", "1"))
        args.sample_ids = " validation-0 "
        with patch("run_bench._build_harness", return_value=self.harness):
            matched = asyncio.run(_async_predict(args, _resolve_target_modules(args.modules)))
        self.assertEqual(matched, ["social_knowledge"])
        self.assertEqual(self.called_ids(), ["validation-0"])

    def test_run_all_rejects_unknown_id_without_predicting_or_scoring(self):
        argv = ["run_bench.py", *self.cli_args(
            "run", "--sample-ids", "poly_fed_dec2026,unknown-id")]
        with patch.object(sys, "argv", argv), \
                patch("run_bench._build_harness", return_value=self.harness):
            with self.assertRaises(KeyError):
                main()
        self.harness.call_model.assert_not_called()
        self.assertFalse(self.output_root.exists())

    def test_run_all_scores_only_matched_modules_and_keeps_existing_reports(self):
        argv = ["run_bench.py", *self.cli_args("run", "--sample-ids", "poly_fed_dec2026")]
        with patch.object(sys, "argv", argv), \
                patch("run_bench._build_harness", return_value=self.harness):
            main()
        self.assertEqual(self.called_ids(), ["poly_fed_dec2026"])
        run_dir = self.output_root / "targeted"
        self.assertEqual({path.name for path in run_dir.iterdir() if path.is_dir()}, {"forecast"})
        forecast_dir = run_dir / "forecast"
        forecast_files = {name: (forecast_dir / name).read_bytes()
                          for name in ("predictions.jsonl", "report.json")}
        report = json.loads(forecast_files["report.json"])
        self.assertEqual(report["counts"]["scored"], 1)
        self.assertIn("forecast", (run_dir / "summary.md").read_text())

        self.harness.call_model.reset_mock()
        self.harness.call_model.return_value = HarnessOutput(content="B")
        argv[-1] = "sample-1"
        with patch.object(sys, "argv", argv), \
                patch("run_bench._build_harness", return_value=self.harness):
            main()
        self.assertEqual(self.called_ids(), ["sample-1"])
        for name, original in forecast_files.items():
            self.assertEqual((forecast_dir / name).read_bytes(), original)
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual({report["module"] for report in summary}, {"forecast", "social_knowledge"})
        social_report = json.loads((run_dir / "social_knowledge" / "report.json").read_text())
        self.assertEqual(social_report["overall_metrics"], {"acc": 1.0})
        summary_md = (run_dir / "summary.md").read_text()
        self.assertIn("forecast", summary_md)
        self.assertIn("social_knowledge", summary_md)


if __name__ == "__main__":
    unittest.main()
