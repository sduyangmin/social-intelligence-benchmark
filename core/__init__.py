"""社会智能 Benchmark 核心抽象与调度组件导出。"""

from .base import BaseBenchmark, BaseHarness, BaseTaskEnv
from .registry import (
    get_benchmark,
    get_harness,
    list_benchmarks,
    list_harnesses,
    register_benchmark,
    register_harness,
)
from .runner import BenchmarkRunner, build_summary_markdown
from .solver import BaseSolver, MockSolver, OpenAICompatibleSolver, split_think_content
from .types import (
    Ability,
    BenchSample,
    EvalMode,
    HarnessOutput,
    ModelRequest,
    ModuleEvalReport,
    PredictionRecord,
    ResolutionStatus,
    SolverStepOutput,
)

__all__ = [
    "Ability",
    "BaseBenchmark",
    "BaseHarness",
    "BaseSolver",
    "BaseTaskEnv",
    "BenchSample",
    "BenchmarkRunner",
    "EvalMode",
    "HarnessOutput",
    "MockSolver",
    "ModelRequest",
    "ModuleEvalReport",
    "OpenAICompatibleSolver",
    "PredictionRecord",
    "ResolutionStatus",
    "SolverStepOutput",
    "build_summary_markdown",
    "get_benchmark",
    "get_harness",
    "list_benchmarks",
    "list_harnesses",
    "register_benchmark",
    "register_harness",
    "split_think_content",
]
