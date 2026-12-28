# Batch 7：ResearchState 与解耦式 Replan Acceptance 门控

2026-12-29 · `gpt-6-luna` · Branch `feat/batch7-replan-state`

## 1. 改动概览

1. **显式研究状态与证据生命周期**（`src/ajisai/models/state.py`、`src/ajisai/agent/state.py`）：
   - `EvidenceRecord`（`candidate` / `accepted` / `rejected`）、`ResearchAspect`（`pending` / `partial` / `supported` / `conflicting`）、`RoundMetrics`、`ResearchState`。
   - 接入 `ResearchAgentOrchestrator`，记录每轮已执行查询、访问文献、候选重复率与覆盖增益，并在重规划轮零新增论文且零新增证据时通过 `no_marginal_gain` 提前停止。
2. **解耦 diff-only Replan Acceptance 门控**（`src/ajisai/agent/evidence.py`、`src/ajisai/prompts/agent.py`）：
   - **无新证据短路**：当第二轮 `pool2` 未检索到任何 `round1_top` 之外的片段时，直接保留首轮证据，跳过二次重排与审计。
   - **解耦两步门控**：先在 `merged_pool` 上执行无锚定偏置的 `_rerank_candidates`，再仅对 `set(proposed) != set(round1)` 的情况调用轻量 `audit_replan_acceptance`（只对比 `Dropped` 与 `Added` 片段，不透传可能错误的 `missing_info` 章节猜测，并显式允许否定/替代前提的直接证据）。
   - **一致性修正**：`_normalize_audit_decision` 在 `new_support` 非空且 `lost_support` 为 `none` 时消除模型自相矛盾的 `accept=false`（以及 `new_support='none'` 时的 `accept=true`）。

## 2. 门控方案消融（QASPER-50 配对重规划对照）

复用 `eval/results/bidir50/` 缓存的首轮与合并候选池，仅改变重规划验收门控机制：

| 方案 | 决策分布 (`n=10`) | R@1 | R@3 | R@5 | Hit@1 | MRR@5 | 正文 F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| 关闭重规划 (`first`) | — | 40.83% | 66.23% | 75.06% | 62.0% | 0.721 | 26.17% |
| 原重规划 (`base`) | — | 42.83% | 71.23% | 81.06% | 64.0% | 0.756 | 26.91% |
| 联合排审（先审后排） | `accept=2 / reject=8` | 40.83% | 69.23% | 78.06% | 62.0% | 0.731 | 27.13% |
| 联合排审（先排后审） | `accept=4 / reject=6` | 42.83% | 69.23% | 78.66% | 64.0% | 0.742 | 26.78% |
| 解耦 diff-only（含错误缺口提示） | `accept=6 / reject=4` | 42.83% | 71.23% | 81.06% | 64.0% | 0.752 | 27.03% |
| **解耦 diff-only（最终版）** | **`accept=6 / reject=4`** | **42.83%** | **73.23%** | **83.06%** | **64.0%** | **0.762** | **27.06%** |

相对原重规划（`base`），最终版：**`R@3 +2.00pp`、`R@5 +2.00pp`、`MRR@5 +0.006`、`正文 F1 +0.15pp`**，同时守住 `R@1 42.83%` 与 `Hit@1 64.0%`。

### 逐题重规划决策（10 题）

| # | 决策 | 审计耗时 | R@5 (`base→b7`) | 正文 F1 (`base→b7`) | 说明 |
|---:|---|---:|---:|---:|---|
| 04 | `accept` | 2.09s | 1.00 → 1.00 | 0.41 → 0.41 | 识别出雇用本科生标注（否定外包平台前提） |
| 08 | `accept` | 3.91s | 0.80 → 0.80 | 0.33 → 0.33 | 新增各向异性自相似度实验细节 |
| 14 | `reject` | 3.74s | 0.80 → 0.80 | 0.06 → **0.11** | 无新增直接答案事实 |
| 32 | `accept` | 3.27s | 1.00 → 1.00 | 0.11 → 0.11 | 去除错误章节提示后识别出 `evaluation measure` |
| 34 | `reject` | **0.00s** | 0.57 → 0.57 | 0.14 → **0.18** | 集合完全一致，零调用短路 |
| 35 | `accept` | 1.95s | 1.00 → 1.00 | 0.10 → 0.10 | 新增 Amazon 二分类标签定义 |
| 36 | `reject` | 2.66s | 0.00 → **1.00** | 0.10 → 0.08 | **成功拦截误替换，救回首轮全部证据** |
| 40 | `accept` | 4.34s | 1.00 → 1.00 | 0.10 → 0.10 | 新增零样本中文迁移结果 |
| 46 | `accept` | 2.63s | 1.00 → 1.00 | 0.48 → 0.48 | 新增 SVM/RF/PDTB 基线列表 |
| 49 | `reject` | 1.43s | 1.00 → 1.00 | 0.21 → 0.21 | 无新增直接答案事实 |

## 3. 独立数据集验收：PeerQA（NAACL 2025, n=12）

| 指标 | 基线 (`commit_49d98b1`) | **Batch 7** | 变化 |
|---|---:|---:|---:|
| Recall@1 | 85.0% | **97.5%** | **+12.5pp** |
| Recall@3 | 97.5% | **97.5%** | ±0.0pp |
| Recall@5 | 97.5% | **97.5%** | ±0.0pp |
| Hit@1 | — | **100.0%** | — |
| MRR@5 | 0.938 | **1.000** | **+0.062** |
| 正文 F1（可回答） | 18.2% | **18.61%** | **+0.41pp** |
| 拒答准确率 | 91.7% | **91.67%** | ±0.0pp |
| 拒答 F1 | 88.9% | **88.89%** | ±0.0pp |
| 章节归因 | — | **100.0%** | — |
| 锚点可定位率 | 100.0% | **100.0%** | ±0.0pp |

## 4. 复现命令

```sh
uv run python -m eval.benchmarks.replan_acceptance_eval
uv run python -m eval.run peerqa --limit 12 --arms ajisai_agent --output eval/results/batch7/peerqa_12.json
```

> **局限性说明**：QASPER-50 配对对照复用首轮检索与合并候选池，未覆盖生成重跑方差；PeerQA-12 为小样本端到端实测（8 可回答 + 4 不可回答），后续将在 Batch 8/9 持续跟踪耗时、调用次数与更大样本回归。
