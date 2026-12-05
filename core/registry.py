"""Benchmark 题目子模块与参评 Harness 的双向注册表。"""

from __future__ import annotations

from typing import Any, Type

from .base import BaseBenchmark, BaseHarness

_BENCHMARK_REGISTRY: dict[str, Type[BaseBenchmark]] = {}
_HARNESS_REGISTRY: dict[str, Type[BaseHarness]] = {}


def register_benchmark(name: str):
    """类装饰器：注册评测题目子模块（tasks/）。"""

    def decorator(cls: Type[BaseBenchmark]) -> Type[BaseBenchmark]:
        if not issubclass(cls, BaseBenchmark):
            raise TypeError(f"{cls.__name__} 必须继承 BaseBenchmark")
        cls.name = name
        if not getattr(cls, "ability", None):
            raise ValueError(f"Benchmark 子模块 {cls.__name__} 必须声明类属性 ability ('past'|'present'|'future')")
        if name in _BENCHMARK_REGISTRY and _BENCHMARK_REGISTRY[name] is not cls:
            raise KeyError(f"重复注册的 Benchmark 模块名: {name}")
        _BENCHMARK_REGISTRY[name] = cls
        return cls

    return decorator


def get_benchmark(name: str, **kwargs: Any) -> BaseBenchmark:
    if name not in _BENCHMARK_REGISTRY:
        available = ", ".join(sorted(_BENCHMARK_REGISTRY.keys()))
        raise KeyError(f"未找到题目子模块 {name!r}，当前已注册: [{available}]")
    return _BENCHMARK_REGISTRY[name](**kwargs)


def list_benchmarks() -> dict[str, Type[BaseBenchmark]]:
    return dict(sorted(_BENCHMARK_REGISTRY.items()))


def register_harness(name: str):
    """类装饰器：注册参评 Agent Harness 框架（harnesses/）。"""

    def decorator(cls: Type[BaseHarness]) -> Type[BaseHarness]:
        if not issubclass(cls, BaseHarness):
            raise TypeError(f"{cls.__name__} 必须继承 BaseHarness")
        cls.name = name
        if name in _HARNESS_REGISTRY and _HARNESS_REGISTRY[name] is not cls:
            raise KeyError(f"重复注册的 Harness 名称: {name}")
        _HARNESS_REGISTRY[name] = cls
        return cls

    return decorator


def get_harness(name: str, **kwargs: Any) -> BaseHarness:
    if name not in _HARNESS_REGISTRY:
        available = ", ".join(sorted(_HARNESS_REGISTRY.keys()))
        raise KeyError(f"未找到 Harness {name!r}，当前已注册: [{available}]")
    return _HARNESS_REGISTRY[name](**kwargs)


def list_harnesses() -> dict[str, Type[BaseHarness]]:
    return dict(sorted(_HARNESS_REGISTRY.items()))
