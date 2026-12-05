"""自动导入并注册所有社会智能 Benchmark 子模块。

新增子模块只需在 tasks/ 下创建文件并加上 @register_benchmark("模块名")，再在此处导入即可。
"""

from . import (
    future_forecast,
    past_agentsociety2,
    past_knowledge,
    past_repro_bench,
    past_ssdatabench,
    present_psych201,
    present_survey,
)

__all__ = [
    "future_forecast",
    "past_agentsociety2",
    "past_knowledge",
    "past_repro_bench",
    "past_ssdatabench",
    "present_psych201",
    "present_survey",
]
