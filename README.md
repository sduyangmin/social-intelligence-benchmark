# 社会智能 Benchmark 统一评测框架与子模块接入规范

本框架通过统一的 `BaseBenchmark` 抽象基类与 `run_bench.py` 入口管理评测流程。`core/`、`harnesses/` 与 `run_bench.py` 已完成模型调用、`<think>` 剥离、轻重双通道并发控制、断点续测与榜单汇总；**各模块负责人只需维护 `tasks/` 下自己负责的单个 `.py` 文件，并将测试集放入 `data/<模块名>/`（优先读取 `.parquet`，兼容 `.jsonl`）即可**。

---

## 一、目录结构与模块分工表

```text
./
├── .github/workflows/ci.yml     # PR 自动检查流水线（自动跑单测 + mock 全量验证）
├── run_bench.py                 # 统一评测 CLI 入口（支持 list / sync / export / predict / score / run）
├── core/
│   ├── types.py                 # 核心数据结构：BenchSample, HarnessOutput, PredictionRecord, ResolutionStatus
│   ├── base.py                  # 三大抽象基类：BaseBenchmark(题库), BaseTaskEnv(沙盒), BaseHarness(上下文框架)
│   ├── metrics.py               # 公共解析与评分库（选项提取、Brier、RPS、ECE、JSD/TVD）
│   ├── solver.py                # OpenAICompatibleSolver（自动剥离 <think> + 429/5xx 退避重试）
│   ├── runner.py                # 双通道并发调度引擎 + 按结算状态分流计分
│   └── registry.py              # @register_benchmark 与 @register_harness 双注册器
├── harnesses/                   # 参评上下文 / CLI 框架适配
│   ├── none_harness.py          # none        : 默认裸模型直调，无额外上下文管理
│   ├── codex_cli.py             # codex       : OpenAI Codex CLI (`codex exec`) 适配器
│   ├── claude_code.py           # claude_code : Claude Code CLI (`claude -p`) 适配器
│   ├── custom_template.py       # memory_demo : 自定义上下文与持久化记忆模板
│   └── mock_harness.py          # mock        : 本地零依赖自测器
└── tasks/                       # 【各模块负责人各自实现的文件】
    ├── past_knowledge.py        # [过去 2.1] social_knowledge  | 王硕
    ├── past_ssdatabench.py      # [过去 2.2] ssdatabench       | 杨敏
    ├── past_repro_bench.py      # [过去 2.3] repro_bench       | 常佳毅
    ├── past_agentsociety2.py    # [过去 2.3] agentsociety2     | 李松蔚
    ├── present_psych201.py      # [现在 3.1] psych201          | 依蔓
    ├── present_survey.py        # [现在 3.2] attitude_survey   | 藤耀
    └── future_forecast.py       # [未来 4.1] forecast          | 王硕
```

| 负责人 | 模块名 (`--modules`) | 负责代码文件 | 测试集路径（优先读 `.parquet`，兼容 `.jsonl`） | 已定义类与待实现方法 |
| :--- | :--- | :--- | :--- | :--- |
| **王硕** | `social_knowledge` | `tasks/past_knowledge.py` | `data/social_knowledge/test.parquet` (或 `.jsonl`) | `SocialKnowledgeBenchmark`：`load_samples` / `parse_prediction` / `score_sample` |
| **杨敏** | `ssdatabench` | `tasks/past_ssdatabench.py` | `data/ssdatabench/test.parquet` (或 `.jsonl`) | `SSDataBenchBenchmark`：上述 3 个 + `compute_group_metrics`（群体分布与变量关联） |
| **常佳毅** | `repro_bench` | `tasks/past_repro_bench.py` | `data/repro_bench/test.parquet` (或 `.jsonl`) | `ReproBenchBenchmark` + `ReproSandboxEnv`（接入 Docker 容器 `step`/`close`） |
| **李松蔚** | `agentsociety2` | `tasks/past_agentsociety2.py` | `data/agentsociety2/test.parquet` (或 `.jsonl`) | `AgentSociety2Benchmark` + `AgentSocietySkillEnv`（接入仿真运行与结果读取） |
| **依蔓** | `psych201` | `tasks/present_psych201.py` | `data/psych201/test.parquet` (或 `.jsonl`) | `Psych201Benchmark`：`load_samples` / `parse_prediction` / `score_sample` |
| **藤耀** | `attitude_survey` | `tasks/present_survey.py` | `data/attitude_survey/test.parquet` (或 `.jsonl`) | `AttitudeSurveyBenchmark`：上述 3 个 + `compute_group_metrics`（群体加权分布） |
| **王硕** | `forecast` | `tasks/future_forecast.py` | `data/forecast/test_questions.jsonl` | `FutureForecastBenchmark`：已内置评分与 `sync`，接入平台抓取或增量文件即可 |

> 注：请保留各文件已写好的 `@register_benchmark(...)`、`class ...` 声明及方法签名（包括 `async def`），直接在方法体内部补全数据读取、解析与评分逻辑即可。

---

## 二、核心数据结构与子模块实现指南

### 1. 核心对象字段速查

* **`BenchSample`（题目对象，属性用点号 `.` 读取；`metadata` 为扩展字典用 `[]`）**
  * `sample.sample_id`：题目唯一 ID。
  * `sample.subset`：子类名称（框架会自动按此字段聚合输出 `subset_metrics` 子类分榜）。
  * `sample.messages`：传给模型的初始消息列表（如 `[{"role": "user", "content": "..."}]`）。
  * `sample.ground_truth`：标准答案（`forecast` 未决题填 `None`）。
  * `sample.metadata`：自由扩展字典，存放 `options`、`group_tag`、`sample_weight`、`event_id` 等。
* **`PredictionRecord`（预测结果对象，属性用点号 `.` 读取）**
  * `prediction.parsed_prediction`：`parse_prediction()` 解析后的结构化预测值。
  * `prediction.raw_content`：模型最终输出正文（框架调用层已自动剥离 `<think>...</think>`，无需手写正则清理）。
  * `prediction.choice_probs`：可选的选项概率字典（没有时为 `None`）。
  * `prediction.env_artifacts`：多轮沙盒结束时由 `collect_artifacts()` 返回的产物字典。

### 2. 基础三步实现示例（静态单轮模块通用）

```python
from core.metrics import parse_choice_answer  # JSON 输出题可用 parse_json_object

def load_samples(self, split: str = "test", limit: int | None = None) -> list[BenchSample]:
    # 放好 data/<module>/test.parquet（或 test.jsonl）后自动加载真实数据，否则回退内置 _DEMO
    rows = self.read_records(split=split, fallback=_DEMO)
    if limit is not None:
        rows = rows[:limit]
    return [
        BenchSample(
            sample_id=str(r["sample_id"]),
            ability=self.ability,
            module=self.name,
            subset=str(r.get("subset", "default")),
            messages=r.get("messages") or [{"role": "user", "content": r["prompt"]}],
            ground_truth=str(r["ground_truth"]).strip().upper(),
            metadata={"options": r.get("options", ["A", "B", "C", "D"])},
        )
        for r in rows
    ]

def parse_prediction(self, sample: BenchSample, response_text: str, choice_probs=None):
    # response_text 已自动去除 <think>；兼容 A/B/C/D、<<H>>、{"answer": "B"} 等格式
    return parse_choice_answer(response_text, sample.metadata.get("options"), choice_probs)

def score_sample(self, sample: BenchSample, prediction: PredictionRecord) -> dict[str, float]:
    # 返回字典 value 必须为数值；框架会自动汇总全局均值和按 subset 分组的均值
    acc = 1.0 if prediction.parsed_prediction == sample.ground_truth else 0.0
    return {"acc": acc}
```

### 3. 进阶模块扩展说明（按需查阅）

#### (1) 群体分布 / 统计指标：`compute_group_metrics`（`ssdatabench` / `attitude_survey`）
需跨多道题汇总计算群体偏差时，重写 `compute_group_metrics(self, resolved_pairs, all_samples, all_predictions)`。`resolved_pairs` 的每一项为 `(sample, pred, item_scores)` 三元组，可直接调用 `core.metrics` 里的 `js_divergence` 与 `l1_distribution_error`：

```python
from collections import Counter, defaultdict
from core.metrics import js_divergence, l1_distribution_error

counts = defaultdict(lambda: (Counter(), Counter(), set()))
for sample, pred, _ in resolved_pairs:
    g = (sample.subset, sample.metadata.get("group_tag", "overall"))
    p_cnt, t_cnt, opts = counts[g]
    opts.update(sample.metadata.get("options") or [])
    w = float(sample.metadata.get("sample_weight", 1.0))
    t_cnt[str(sample.ground_truth)] += w
    if pred.parsed_prediction:
        p_cnt[str(pred.parsed_prediction)] += w
# 随后对每组调用 js_divergence(dict(p_cnt), dict(t_cnt), keys) 返回字典写入 extra_metrics
```

#### (2) 多轮沙盒环境：`BaseTaskEnv`（`repro_bench` / `agentsociety2`）
保持环境类方法签名（尤其是 `async def step`）不变，Runner 会自动将其调度到受限并发池并在 `finally` 中回收清理：
* 若底层工具函数是**普通同步 Python 函数**，直接在 `async def step` 中用 `asyncio.to_thread` 包装即可避免阻塞并发：
  ```python
  async def step(self, tool_name: str, arguments: dict[str, Any]) -> str:
      import asyncio
      return await asyncio.to_thread(your_sync_runner, arguments)
  ```
* 若需启动 Docker / Shell 子进程，使用 `asyncio.create_subprocess_exec` 并确保在 `close()` 中清理临时容器与 `self._tmp_dir`；`get_workspace_dir()` 返回题目隔离目录供 Codex / Claude Code 等 CLI Harness 直接工作。

#### (3) 未来事件动态结算：`forecast`（`tasks/future_forecast.py`）
全套 7 个模块对外均统一为 `BenchSample` 契约；`forecast` 题库文件 `data/forecast/test_questions.jsonl` 额外携带用于动态结算与市场基线比对的字段：

```json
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
  "evidence_source": "Federal Reserve Press Release",
  "frozen_evidence": "冻结时点前公开宏观摘要...",
  "freeze_time": "2026-12-01T00:00:00Z",
  "scheduled_resolve_time": "2026-12-18T19:00:00Z",
  "market_baseline": 0.62,
  "status": "pending",
  "ground_truth": null
}
```
* `domain` 固定六选一：`politics_governance` / `international_relations` / `economics_finance` / `business_tech` / `society_public` / `culture_sports`（映射为 `sample.subset`）。
* `question_type` 固定三选一：`binary`（真值 `0/1`）、`multiple_choice`（带 `options`，真值为胜出选项）、`numeric`（带 `options` 有序区间走 RPS，或带 `value_range: [min, max]` 走连续归一化平方误差）。
* `status` 固定五选一：`pending` / `resolved` / `cancelled` / `rule_changed` / `disputed`（仅 `resolved` 计入误差指标，其余状态单独统计；同事件跨平台题目共用同一 `event_id`）。
* 更新题库可通过 `sync --sync-source <增量.jsonl>` 合并，或在 `_fetch_live_updates_from_platforms()` 中直接对接平台爬虫。

---

## 三、提交前本地自检与提 PR 流程

修改完负责模块并放好测试集后，在仓库根目录执行本地零依赖自检：

```bash
python3 run_bench.py run --harness mock --modules <你的模块名>
```

终端输出 `✅ 汇总榜单已生成` 后，打开生成的 `outputs/<run_id>/<你的模块名>/report.json` 确认：
1. `counts.total` 等于你的真实测试题数（若只有 1~4 题，说明数据文件未放到默认路径而触发了内置 `_DEMO`）；
2. `counts.missing_pred == 0` 且 `counts.error_pred == 0`（如有报错可在同目录 `predictions.jsonl` 的 `error` 字段定位）；
3. `overall_metrics` 与 `subset_metrics` 已正确产出预期指标。

首次接入时采用 **Fork + Pull Request** 流程（无需申请仓库写权限；`main` 分支受保护，PR 会自动触发 GitHub Actions CI 检查并经代码审查后合并）：

1. 打开主仓库 https://github.com/sduyangmin/social-intelligence-benchmark ，点击右上角 **Fork** 将仓库复制到你自己的 GitHub 账号下。
2. 克隆**你自己账号下 Fork 出来的仓库**，切出分支开发并在本地自检通过后推送：

```bash
git clone https://github.com/<你的GitHub用户名>/social-intelligence-benchmark.git
cd social-intelligence-benchmark
git checkout -b feat/<你的模块名>                          # 1. 切出开发分支（如 feat/psych201）
# ... 修改 tasks/<你的文件>.py 并跑通上方 mock 本地自检后：
git add tasks/<你的文件>.py                                # 若测试集较小且允许公开，也可 git add data/<你的模块名>/（单文件勿超 100MB）
git commit -m "feat(<你的模块名>): complete benchmark module"
git push -u origin feat/<你的模块名>                      # 2. 推送到你自己的 Fork 仓库
```

3. 打开你 Fork 仓库的 GitHub 页面，点击提示条中的 **Compare & pull request**（或 **Contribute → Open pull request**），向 `sduyangmin/social-intelligence-benchmark` 的 `main` 分支发起合并请求即可。

---

## 四、常用命令行入口示例

```bash
# 1. 查看当前已注册的全部 7 个题目子模块和 5 种 Harness 框架
python3 run_bench.py list

# 2. 代码链路干跑自检（--harness mock：内置假模型，无需 GPU、不调外部 API、不花 Token）
# (a) 组员提交前检查各自模块（如 psych201 / repro_bench / attitude_survey）：
python3 run_bench.py run --harness mock --modules psych201
# (b) 合入全部代码后，联合检查所有 7 个模块是否无冲突跑通：
python3 run_bench.py run --harness mock --modules all

# 3. 正式评测裸模型（Base Model 赛道：--harness none 直接调模型 API）
python3 run_bench.py run \
  --harness none \
  --model Qwen3.5-27B-Social \
  --api-base http://127.0.0.1:8000/v1 \
  --eval-mode base \
  --concurrency 64 \
  --sandbox-concurrency 4

# 4. 评测 Codex / Claude Code 等外部 Harness 框架（7 个题目模块无需改动，只换 --harness）：
python3 run_bench.py run --harness codex --eval-mode free --modules repro_bench,forecast
python3 run_bench.py run --harness codex --eval-mode free --model Qwen3.5-27B-Social --api-base http://127.0.0.1:8000/v1
python3 run_bench.py run --harness claude_code --eval-mode free --model sonnet --modules repro_bench,forecast
python3 run_bench.py run --harness claude_code --eval-mode free --model Qwen3.5-27B-Social --api-base http://127.0.0.1:8000
# 导出剥离真值的纯考卷供外部团队离线作答
python3 run_bench.py export --modules all --export-dir /tmp/public_tasks

# 5. 未来预测（forecast）动态评测工作流：
# (a) 事件发生前：对在途未决题与历史题跑预测并锁死答卷
python3 run_bench.py predict --modules forecast --model Qwen3.5-27B-Social --run-id qwen35_27b_dec05
# (b) 平台结算后：增量合并新题与最新结算结果
python3 run_bench.py sync --modules forecast --sync-source latest_platform_settlements.jsonl
# (c) 零 GPU 重算开奖分（防事后重跑泄题）
python3 run_bench.py score --modules forecast --run-id qwen35_27b_dec05
# (d) 对 sync 新增题目（或中断续跑）仅补测未测题
python3 run_bench.py predict --modules forecast --model Qwen3.5-27B-Social --run-id qwen35_27b_dec05 --resume
# (e) 对已有评测目录中的指定题目强制重测并刷新分数（保留其余题目结果）
python3 run_bench.py run --modules forecast --model Qwen3.5-27B-Social --run-id qwen35_27b_dec05 --sample-ids poly_fed_dec2026
```

---

## 五、可选扩展：自定义上下文 Harness

如需实验自定义的 Prompt 前后处理、持久化记忆或外挂辅助工具，可参考 [`harnesses/custom_template.py`](harnesses/custom_template.py) 继承 `BaseHarness`，按需重写 `pre_process`、`post_process`（可配合 `sequential = True` 与 `--memory-path`）及 `get_harness_tools` / `execute_harness_tool`（`--eval-mode base` 下自动禁用辅助工具），注册后通过 `--harness <名称>` 即可评测。
