"""自动注册内置与自定义的参评 Harness 框架。

新增 Harness 只需在 harnesses/ 下新建文件继承 BaseHarness 并加 @register_harness("名称")，在此导入即可。
"""

from . import claude_code, codex_cli, custom_template, mock_harness, none_harness

__all__ = [
    "claude_code",
    "codex_cli",
    "custom_template",
    "mock_harness",
    "none_harness",
]
