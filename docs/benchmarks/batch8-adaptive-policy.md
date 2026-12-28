# Batch 8：自适应检索策略（Retrieval-Prior Tail Guard、选择性抽取）与记忆路由

2026-12-29 · `gpt-6-luna` · Branch `feat/batch8-adaptive-memory`

## 1. 改动概览

1. **策略模型与确定性路由**（`src/ajisai/models/state.py`、`src/ajisai/agent/policy.py`）：
   - `MemoryPolicy`：区分 `single_paper_first_turn`（关闭规划/检索/生成记忆注入，仅持久化结果）、`workspace_followup`（记忆参与规划/检索，生成严格基于 `SourceAnchor`）和 `multi_paper_research`（全开），挂载于 `ResearchState.memory_policy`。
   - `RetrievalPolicy`：保留查询扩展与 LLM 重排（消融证实跳过任一步均损失 15–25pp），默认 `pool_k = max(10, top_k * 2)`、开启 `retrieval_prior_guard=True`，单篇 QA 默认关闭 `extract_evidence=False`（多篇综合默认开启，支持 `--extract-evidence/--no-extraction` 显式覆盖）。
2. **Retrieval-Prior Tail Guard**（`src/ajisai/agent/evidence.py`）：
   - 在首轮 listwise LLM 重排后调用 `apply_retrieval_prior_guard(ranked, orig_pool, top_k=top_k)`：保留 LLM 排名前 `top_k - 1` 槽位不变，仅当上游 Multi-RRF `#1` 共识片段被重排完全丢出 top-K 时将其守卫进第 `top_k` 槽位（零额外 LLM 调用）。
   - 提供 `EvidencePipelineConfig.from_policy(policy, **overrides)`，保持 `ablation_eval.py` 与旧调用方完全向后兼容。
3. **Orchestrator 与评测接入**（`src/ajisai/agent/orchestrator.py`、`eval/runners.py`、`eval/benchmarks/qasper_eval.py`、`eval/benchmarks/peerqa_eval.py`、`eval/run.py`）：
   - 单篇首轮运行改走 `local_index.search_anchors_multi_rrf`（`backend="local_fallback"`），并在 `use_for_generation=False` 时清空 `prepared_context` 与 `memory_hits`，避免无关历史记忆污染生成。
   - 评测入口默认走 `route_retrieval_policy`（同时记录 `pool_k`、`retrieval_prior_guard`、`adaptive_policy` 元数据）。

## 2. 负结果对照：`pool_k=16` 为何不采用

在 QASPER-50 上直接将候选池从 `pool_k=10` 扩到 `pool_k=16`（`eval/results/batch8/qasper50_b8.csv`）：

| 阶段 / 方案 | R@1 | R@3 | R@5 | Hit@1 | MRR@5 | 正文 F1 |
|---|---:|---:|---:|---:|---:|---:|
| `pool_k=10` 首轮（无重规划） | 40.83% | 66.23% | 75.06% | — | 0.721 | — |
| `pool_k=16` 首轮（无重规划） | **45.81%** | **70.99%** | **82.20%** | — | **0.752** | — |
| Batch 7 最终（`pool_k=10` + 门控） | 42.83% | **73.23%** | **83.06%** | 64.0% | **0.762** | **27.06%** |
| 实验版最终（`pool_k=16` + 门控） | **45.81%** | 69.99% | 81.20% | **66.0%** | 0.742 | 26.96% |

结论：`pool_k=16` 虽在首轮显著提升召回（`R@5 +7.14pp`）并将重规划触发从 10 题降到 7 题，但更长的 listwise 重排列表引发稀释与排序抖动（`#36` 挤入 3 段 `Introduction` 丢掉 `Discussion`、`#37` 丢掉 `Related Work`、`#03` 误替换 `Dogmatism data`），最终 `R@3` / `R@5` / `MRR@5` 均低于 Batch 7。因此保留紧凑的 `pool_k=10`，改用 **Retrieval-Prior Tail Guard** 零成本融合上游强排序信号。

## 3. QASPER-50 配对验收（`pool_k=10` + Tail Guard）

`eval/results/batch8/qasper50_b8_guard.csv`（仅 5 题 `round1_top` 发生变化，其余 45 题完全不变）：

| 方案 | R@1 | R@3 | R@5 | Hit@1 | MRR@5 | 正文 F1 |
|---|---:|---:|---:|---:|---:|---:|
| Batch 7（解耦 diff-only 门控） | 42.83% | 73.23% | 83.06% | 64.0% | 0.762 | 27.06% |
| **Batch 8（+ Tail Guard）** | **42.83%** | **73.23%** | **84.77%** | **64.0%** | **0.766** | **27.09%** |
| 变化 | ±0.00pp | ±0.00pp | **+1.71pp** | ±0.0pp | **+0.004** | **+0.03pp** |

5 题触发守卫的明细：

| # | R@5 变化 | MRR@5 变化 | 正文 F1 变化 | 替换轨迹（第 5 槽位） |
|---:|---:|---:|---:|---|
| 19 | 0.86 → 0.71 | 1.000 → 1.000 | 0.73 → 0.70 | `Experiments ::: 20 newsgroups` → `Results` |
| 22 | 0.00 → 0.00 | 0.000 → 0.000 | 0.00 → 0.00 | `Abstract` → `Related Work` |
| 28 | 0.00 → **1.00** | 0.000 → **0.200** | 0.06 → 0.04 | `Zero-resourced Translation` → `Using large monolingual data in NMT.` |
| 41 | 1.00 → 1.00 | 1.000 → 1.000 | 0.05 → 0.05 | `Introduction` → `Related Work` |
| 47 | 1.00 → 1.00 | 1.000 → 1.000 | 0.14 → **0.20** | `Abstract` → `Dataset ::: Dataset Variants` |

`R@5 = 84.77%` 已达到 `pool_k=10` 理论上限（`85.81%`）的 **98.8%**，且未增加任何 LLM 调用。

## 4. 独立数据集实测验收：PeerQA（NAACL 2025, n=12）

`eval/results/batch8/peerqa_12.json`：

| 指标 | Batch 7 | **Batch 8** | 变化 |
|---|---:|---:|---:|
| Recall@1 | 97.50% | **97.50%** | ±0.00pp |
| Recall@3 | 97.50% | **97.50%** | ±0.00pp |
| Recall@5 | 97.50% | **97.50%** | ±0.00pp |
| Hit@1 | 100.00% | **100.00%** | ±0.00pp |
| MRR@5 | 1.0000 | **1.0000** | ±0.0000 |
| 正文 F1（可回答） | 18.61% | **18.70%** | **+0.09pp** |
| 拒答准确率 | 91.67% | **100.00%** | **+8.33pp** |
| 拒答 F1 | 88.89% | **100.00%** | **+11.11pp** |
| 拒答精确率 / 召回率 | 80.0% / 100.0% | **100.0% / 100.0%** | **+20.0pp / ±0.0pp** |
| 章节归因 | 100.00% | **100.00%** | ±0.00pp |
| 锚点可定位率 | 100.00% | **100.00%** | ±0.00pp |
| 平均耗时 (`avg_duration_ms`) | 33,480 ms | **19,068 ms** | **-43.0%** |

## 5. 复现命令

```sh
WORKERS=5 uv run python -m eval.benchmarks.adaptive_policy_eval
uv run python -m eval.run peerqa --limit 12 --arms ajisai_agent --output eval/results/batch8/peerqa_12.json
uv run --extra dev ruff check src tests eval
uv run --extra dev pytest -q
```

## 真实运行链路接入后的评测口径

上表记录接入前的历史实验。运行时复用 Planner 查询和首次召回，执行重排、尾位保护、剩余预算内的充分性检查与重规划审计。Compare 继续按篇补检，并过滤审计拒绝的段落。研究状态中的 `ranked_source_ids` 表示补检前的共享排名，`evidence_fallback` 标识非严格模式下排名失败后使用原始召回的情况。额外的证据重规划单独计入 `metrics.evidence_replan_count`。

桌面默认勾选全部输出，按单独选择 Compare 或实际论文数判断多篇场景。上一条已完成任务可以作为规划背景，首轮单篇评估和生成仅在本地召回。记忆写入和项目 scope 初始化仍然保留。API 省略提取开关时使用策略默认值，显式开关优先。

新版审计要求提交实际新增锚点 ID，并保留模型的否决。使用已有 bidir50 首轮缓存，按顺序运行以下两条命令。结果分别写入 batch7 和 batch8 的 structured 子目录，避免混用旧审计。尾位改变时会重新执行充分性判断及后续决策。历史结果不能直接视为新链路分数。

```sh
python -m eval.benchmarks.replan_acceptance_eval
python -m eval.benchmarks.adaptive_policy_eval
```

QASPER 和 PeerQA 可分别组合 `--tail-guard` 或 `--no-tail-guard` 与 `--extract-evidence` 或 `--no-extraction`。对比单个开关时应固定另一个开关和样本，分开保存报告。以上真实评测会调用模型。
