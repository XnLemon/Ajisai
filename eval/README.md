# Ajisai Evaluation Harness (`eval/`)

用于开展毕业论文第 5 章三组对照实验与指标量化评估，直接对接统一视觉技能 [`.agents/skills/ajisai-figures`](../.agents/skills/ajisai-figures/SKILL.md) 输出论文级 SVG 与 300-DPI PNG 图表。

## 1. 三组对照系统（共享同一底层 LLM / 检索 / 解析器）

| 对照组 (`--arms`) | 架构说明 |
| :--- | :--- |
| **`naive_rag`** | 单轮扁平切块 / 摘要直出（无自主规划、无重规划、无确定性锚点核验） |
| **`fixed_pipeline`** | 固定单轮流水线：单次检索 → 入库 → 召回 → 结构化生成（无评估与查询改写重规划） |
| **`ajisai_agent`** | 完整 Ajisai Core：自主规划 → RRF + LLM 相关性初筛 → PowerContext 记忆 + 章节感知本地索引 → 覆盖度评估与短关键词重规划 → 确定性页码章节引用核验 |

## 2. 三大评测基准

| 套件 | 对应场景 | 数据源 | 核心指标 |
| :--- | :--- | :--- | :--- |
| **`citeme`** | 给论文草稿补全精准引用（`augment`） | [`bethgelab/CiteME`](https://huggingface.co/datasets/bethgelab/CiteME)（本地 CSV / `HF_TOKEN` / `--sample`） | `Recall@1/@3/@5`、`MRR`、工具准确率、`Replan` 补救率 |
| **`qasper`** | CS 论文全文精读与原文证据定位 | [`allenai/qasper` v0.3 dev](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz)（自动下载缓存 / `--sample`） | 证据 `Recall@1/@3/@5`、章节归因准确率、`Answer F1`、可追溯率 |
| **`peerqa`** | 审稿提问全文精读与拒答判定（NAACL 2025） | [`UKPLab/PeerQA` v1.0](https://huggingface.co/datasets/UKPLab/PeerQA)（自动下载缓存 / 本地 `qa.jsonl`+`papers.jsonl` / `--sample`） | 可回答样本 `Recall@1/@3/@5`、`MRR@5`、`Answer F1`；不可回答样本 `Unanswerable F1` / `Answerability Accuracy` |
| **`scholarqa`** | 端到端多文献调研综合与引用归因（CS + 跨学科） | [`AkariAsai/ScholarQABench`](https://github.com/AkariAsai/ScholarQABench) `--subset cs\|multi\|both`（自动下载缓存 / `--sample`） | **CS 加权 Rubric 覆盖率**、**Multi 参考答案对齐**、`ALCE Precision / Recall`、锚点核验率（支持 `--judge-model`） |
| **`ablation`** | 五阶控制变量消融实验（同模型 / 同章节锚点 / 同生成核） | `allenai/qasper` v0.3 dev / `--sample` | `Single Query → +Multi-Query RRF → +Rerank → +Replan → +Extraction` 各阶 `Recall@1/@3/@5` 与正文 `Answer F1` |

## 3. 快速运行

```bash
# 1) CiteME（带 --sample 可离线/免 token 立刻试跑；正式评测传 --dataset DATASET.csv 或设 HF_TOKEN）
uv run python -m eval.run citeme --sample --plot-dir eval/figures
uv run python -m eval.run citeme --dataset eval/data/DATASET.csv --limit 30 --plot-dir eval/figures

# 2) QASPER（自动下载并缓存 v0.3 dev CS 论文集，或 --sample 试跑）
uv run python -m eval.run qasper --limit 20 --plot-dir eval/figures

# 2b) PeerQA (NAACL 2025)：含可回答证据定位与不可回答拒答评测
uv run python -m eval.run peerqa --sample --plot-dir eval/figures
uv run python -m eval.run peerqa --limit 20 --plot-dir eval/figures

# 3) ScholarQA-CS（专家 Rubric）/ ScholarQA-Multi（跨学科参考答案）+ ALCE 引用归因
uv run python -m eval.run scholarqa --subset cs --limit 15 --max-papers 3 --strict-providers --plot-dir eval/figures
uv run python -m eval.run scholarqa --subset multi --limit 15 --max-papers 3 --strict-providers --plot-dir eval/figures
uv run python -m eval.run scholarqa --subset both --limit 20 --judge-model gpt-4o --plot-dir eval/figures

# 4) 五阶控制变量消融实验（需开启 PowerContext Server 以验证 +Memory 阶段）
uv run python -m eval.run ablation --limit 12 --plot-dir eval/figures

# 5) 检索缓存与外部源降级保护（citeme / scholarqa 默认开启 --cache 仅缓存零警告响应；加 --no-cache 强制实网刷新）
uv run python -m eval.run scholarqa --limit 5 --no-cache --strict-providers --plot-dir eval/figures

# 6) 从已保存的 JSON 结果单独重新出图（--theme print 导出纯白底 300-DPI 论文打印 PNG）
uv run python -m eval.run plot eval/results/scholarqa_*.json --out eval/figures --theme print
```

## 4. 复核与失败处理

- 评测中，CiteME 的检索词生成、评估和排序，QASPER 的查询扩展，以及带证据的 ALCE 模型评判如抛出异常，结果会记录错误。CLI 对存在逐题错误的报告返回非零退出码，将诊断保存在输出目录的 `*.failed.json`，不会覆盖指定的正式报告或图表。外部文献源部分失效仍可降级，请保留运行日志并单独报告。
- QASPER 自 v2 计分起，在展开参考文献标题前去除行内引用标记。新版 `answer_f1` 按回答正文计算，`answer_f1_with_citations` 保留原来的带引用计分，二者使用同一次生成。查看 `details.answer_body` 和 `details.answer_with_citations` 可复核。旧报告仅有带引用的 F1，不应直接跨版本比较。
- `section_attribution` 衡量前五个检索片段的章节命中。扁平组没有章节元数据或结构化引用 ID，当前图中这两项的零值表示系统未提供这些能力。工具指标统计成功执行比例，不能据此判断模型选择是否正确。
- ScholarQA 的 ALCE 风格评估使用同一模型默认担任评判，按报告和候选片段集合判断支持度，未逐条强制绑定主张与引用。没有原文锚点时无法据此比较归因质量。

## 5. 最新四组配对评测（RFC 0001 Harness，2026-12-28 / 2026-12-29）

通过可断点续跑的 [four_way_eval.py](benchmarks/four_way_eval.py) 与支持 `--suite` 的 arm-blind 盲评脚本 [judge_four_way.py](benchmarks/judge_four_way.py) 统一计量 `naive_rag`、`fixed_pipeline`、`ajisai_agent_legacy`（Batch 8 证据链路）与 `ajisai_agent_now`（RFC 0001 原生工具调用 Harness，`find_evidence_mode="rank"`）：

- **QASPER (`qasper:v0.3-dev`, `deepseek-flash`)**：全量 `276/276` 零错误完成（1,104 条）+ 盲评零错误。
- **PeerQA (`peerqa:v1.0-UKPLab/PeerQA`, `gpt-6-luna`)**：全量 `210` 题完成 `839/840`（仅 `#018` `Now` 抄错超长 hash-like `source_id`），配对交集 **`n=209`**（148 可答 + 61 不可答）+ **1,428/1,428 盲评零错误**。

### 复现与续跑命令

```sh
# 1) 全量四组评测（按模型名独立缓存，推荐 workers=4）
uv run python -m eval.benchmarks.four_way_eval --suite qasper --limit 276 --workers 4 \
  --output eval/results/four_way/qasper_full_276_deepseek_flash.json
uv run python -m eval.benchmarks.four_way_eval --suite peerqa --limit 210 --workers 4 \
  --output eval/results/four_way/peerqa_full_210_gpt-6-luna.json

# 2) 离线导出严格配对交集 JSON
uv run python -m eval.benchmarks.four_way_eval --suite peerqa \
  --paired-from eval/results/four_way/peerqa_full_210_gpt-6-luna.json \
  --output eval/results/four_way/peerqa_paired_full_gpt-6-luna.json

# 3) arm-blind LLM-as-a-Judge 盲评（支持 --suite both|qasper|peerqa）
uv run python -m eval.benchmarks.judge_four_way \
  --suite peerqa \
  --peerqa eval/results/four_way/peerqa_paired_full_gpt-6-luna.json \
  --workers 6 \
  --cache-dir eval/results/four_way/judge_cache_peerqa_luna \
  --output eval/results/four_way/judged_peerqa_full_gpt-6-luna.json

# 4) 生成 Hydrangea Ink SVG + 300-DPI PNG（可分别指定两套盲评 JSON）
uv run python -m eval.benchmarks.render_four_way_charts \
  --judged-qasper eval/results/four_way/judged_four_way_full_deepseek_flash.json \
  --judged-peerqa eval/results/four_way/judged_peerqa_full_gpt-6-luna.json
```

### 5.0a QASPER 全量配对对照（`qasper:v0.3-dev`, n=276/276, `deepseek-flash`）

![QASPER 四组配对对照实验](../docs/assets/benchmarks/qasper-4way-ds-flash.svg)

| 系统 | R@1 | 证据召回率* | 引用召回 | 章节命中 | 正文 F1 | Token 召回 | 均词数 | **盲评 Score** | **盲评 Correct** | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 20.04% | 58.76% | — | 0.4% | 17.69% | 67.92% | 76w | 71.74% | 60.14% | 0.0% | 0.0% | 1.62s | 1,611 |
| Fixed Pipeline | 18.46% | 51.43% | — | 71.7% | 23.23% | 58.74% | 38w | 68.66% | 58.70% | 98.0% | 0.0% | 1.47s | 1,708 |
| Ajisai Legacy (B8) | 53.03% | 75.15% | — | 87.3% | **25.30%** | 70.12% | 43w | 78.80% | 69.57% | 99.3% | 0.0% | 8.97s | 8,582 |
| **Ajisai Now (Harness)** | — | **98.25%** | **83.58%** | **92.8%** | 10.95% | **84.92%** | 215w | **86.59%** | **82.25%** | **99.6%** | 13.4% | 8.11s | 38,826 |

<sub>逐题盲评胜负（`Now vs Legacy`）：**45 胜 / 10 负 / 221 平（4.5 : 1）**；**179/276（64.9%）** 题 `Ajisai Now` `F1 < 0.20` 但 Judge 判为 `correct`。</sub>

### 5.0b PeerQA 全量配对对照（`peerqa:v1.0-UKPLab/PeerQA`, n=209/210, `gpt-6-luna`）

![PeerQA 全量四组配对对照实验](../docs/assets/benchmarks/peerqa-4way-luna.svg)

| 系统 | R@1 | 证据召回率* | 引用召回 | 正文 F1 | Token 召回 | 均词数 | **盲评 Score** | **盲评 Correct** | **盲评拒答 Acc/F1 (P/R)** | **综合分** | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 38.68% | 68.45% | — | 23.83% | 27.47% | 42w | 36.82% | 25.68% | 64.6% / **47.1%** (41.8%/54.1%) | 41.87% | 0.0% | 0.0% | 3.44s | 1,449 |
| Fixed Pipeline | 32.84% | 65.84% | — | 23.83% | 24.94% | 31w | 44.26% | 31.76% | 67.9% / 44.6% (45.0%/44.3%) | 44.26% | 95.6% | 0.0% | 6.90s | 3,614 |
| Ajisai Legacy (B8) | 59.98% | 79.01% | — | **24.74%** | 25.55% | 33w | 47.64% | 32.43% | 69.9% / 41.1% (47.8%/36.1%) | 44.26% | 98.7% | 0.0% | 21.98s | 10,400 |
| **Ajisai Now (Harness)** | — | **85.65%** | 69.57% | 23.56% | **33.05%** | 68w | **48.99%** | **35.81%** | **71.8%** / 45.9% (**52.1%**/41.0%) | **46.65%** | **100.0%** | 7.2% | **12.49s** | 15,042 |

<sub>逐题盲评胜负（`n=209` 综合分）：`Now vs Legacy` **`32:28`（1.14:1）**、`Now vs Fixed` **`39:29`**、`Now vs Naive` **`43:30`**。盲评相对正则修正了 56 条假阳性与 22 条假阴性（净 `+3.95%`）；`Now` 均耗时相对 `Legacy` **提速 43%**，Token 仅 `1.45×`。</sub>

<details>
<summary>PeerQA 阶段对照（n=20, <code>deepseek-flash</code>，跨模型参考）</summary>

![PeerQA 20 题 deepseek-flash 对照](../docs/assets/benchmarks/peerqa-4way-ds-flash.svg)

| 系统 | R@1 | 证据召回率* | 引用召回 | 正文 F1 | Token 召回 | 均词数 | 盲评 Score | 盲评 Correct | 盲评拒答 Acc/F1 | 锚点可定位 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 51.19% | 90.48% | — | 17.93% | 29.74% | 78w | 78.57% | 64.29% | 90.0% / 85.7% | 0.0% | 1.31s | 1,667 |
| Fixed Pipeline | 47.62% | 81.91% | — | 20.91% | 28.22% | 47w | 82.14% | 71.43% | 85.0% / 80.0% | 92.9% | 1.40s | 1,898 |
| Ajisai Legacy (B8) | 81.91% | 91.43% | — | 20.88% | 26.91% | 49w | 89.29% | 85.71% | 90.0% / 85.7% | 100.0% | 10.72s | 10,801 |
| Ajisai Now (Harness) | — | 100.00% | 91.43% | 11.96% | 33.34% | 211w | 85.71% | 78.57% | 90.0% / 85.7% | 100.0% | 9.90s | 58,848 |

</details>

### 5.0c Legacy vs Now 对比图与 ScholarQA-CS 预检记录

![Ajisai Legacy vs Ajisai Now 实测对照](../docs/assets/benchmarks/legacy-vs-now-delta.svg)

- **ScholarQA-CS 预检（`deepseek-flash`, n=3）**：`42f2553e73` 完成并取得 `ALCE P=83.3% / R=62.5% / Rubric=32.9% / 29 核验引用 / 58.4s`（同题 `Fixed` 为 `0/0 / Rubric=2.9%`、`Naive` 为 `0/0 / Rubric=5.0%`）；其余 2 题在 `actions=["compare"]` 下触发 `stagnation_stop` 未能提交 `submit_compare`，因此暂未扩跑 ScholarQA。

---

## 6. 历史评测结果（`gpt-6-luna`, 2026-12-28）

以下结果均基于 **`gpt-6-luna` + 独立运行 `powercontext==1.6.4`（`http://127.0.0.1:8000`）** 实测产出，完整运行 JSON 保存在本地 `eval/results/`（不入库）。

### 5.1 QASPER 50 题全链路对照（`qasper:v0.3-dev`, n=50）

![QASPER 50 题证据召回曲线](../docs/assets/benchmarks/qasper-replan-50-curve.svg)

![QASPER 50 题全链路演进核心指标对照](../docs/assets/benchmarks/qasper-replan-50-summary.svg)

| 路径 | Recall@1 | Recall@3 | Recall@5 | Hit@1 | MRR@5 | 正文 F1 | 触发题数 | 模型调用/题 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 18.97% | 41.56% | 63.05% | 28% | 0.462 | 20.67% | 0 | 1.0 |
| Fixed Pipeline | 19.60% | 39.22% | 57.35% | 32% | 0.472 | 26.21% | 0 | 1.0 |
| Ajisai Version B4 | 36.97% | 57.85% | 73.07% | 58% | 0.685 | 22.30% | 40 | 3.0 |
| Ajisai Core（关闭重规划） | 40.83% | 66.23% | 75.06% | 62% | 0.721 | 26.17% | 0 | 3.0 |
| **Ajisai Core（开启重规划）** | **42.83%** | **71.23%** | **81.06%** | **64%** | **0.756** | **26.91%** | 10 | 4.2 |

相比 `Naive RAG`（`R@5 63.05% / MRR@5 0.462 / F1 20.67%`）与 `Fixed Pipeline`（`R@5 57.35% / MRR@5 0.472`），**`Ajisai Core（开启重规划）`** 将 `R@5` 提升至 **`81.06%`**、`MRR@5` 提升至 **`0.756`**、正文 F1 提升至 **`26.91%`**；相对 **`Ajisai Version B4`**（`7f195a6`），`R@5 +7.99pp`、`R@3 +13.38pp`、正文 F1 `+4.61pp`。[逐题数据与评测明细](../docs/benchmarks/qasper-replan-50.md)

### 5.2 PeerQA（NAACL 2025）审稿问答与拒答对照（n=12）

基于提交 `49d98b1` 隔离实测（8 道可回答 + 4 道不可回答）：

![PeerQA 2025 证据召回曲线](../docs/assets/benchmarks/peerqa-recall-curve.svg)

![PeerQA 2025 检索、回答与拒答对比](../docs/assets/benchmarks/peerqa-summary.svg)

| 系统 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | 正文 F1 | 拒答准确率 | 拒答 F1 | 锚点可定位率 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 52.1% | 83.3% | 95.8% | 0.781 | **22.7%** | 75.0% | 40.0% | 0.0% | 1.9s |
| Fixed Pipeline | 33.3% | 55.8% | 87.1% | 0.588 | 21.1% | 83.3% | 80.0% | 87.5% | 5.6s |
| **Ajisai Agent** | **85.0%** | **97.5%** | **97.5%** | **0.938** | 18.2% | **91.7%** | **88.9%** | **100.0%** | 23.2s |

### 5.3 CiteME 论文补引检索（`builtin-sample`, n=5）

![CiteME Recall@K](../docs/assets/benchmarks/citeme-recall-curve.svg)

| 系统 | Recall@1 | Recall@3 | Recall@5 | MRR | Replan 补救率 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|
| Naive RAG | 0.0% | 0.0% | 0.0% | 0.00 | 0.0% | 1.1s |
| Fixed Pipeline | 80.0% | 80.0% | 80.0% | 0.80 | 0.0% | 4.1s |
| **Ajisai Agent** | **80.0%** | **100.0%** | **100.0%** | **0.90** | **20.0%** | **15.5s** |

> OpenAlex `referenced_works` 引文回溯将 `ReAct`（`citeme_sample_01`）从后续论文跳回原文并排到 **#1**（`MRR=1.0`）。

### 5.4 QASPER 全文精读三组对照（`qasper:v0.3-dev`, n=6）

![QASPER Recall@K](../docs/assets/benchmarks/qasper-recall-curve.svg)

| 系统 | Recall@1 | Recall@3 | Recall@5 | 章节归因 | 正文 F1 | 可追溯率 | Replan 补救率 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG（扁平切块） | 12.5% | 25.0% | 66.7% | 0.0% | 25.4% | 0.0% | 0.0% | 2.5s |
| Fixed Pipeline | 20.8% | 54.2% | 62.5% | **100.0%** | 34.5% | **100.0%** | 0.0% | 5.7s |
| **Ajisai Agent** | **37.5%** | **91.7%** | **91.7%** | **100.0%** | **38.5%** | **100.0%** | **16.7%** | 36.4s |

### 5.5 五阶严格累加消融实验（`qasper:v0.3-dev`, n=6）

固定同一模型、同一章节锚点切分与同一结构化生成核，`+Extraction` 复用 `+Replan` 同题检索锚点，逐阶验证模块贡献：

![Ajisai 五阶消融曲线](../docs/assets/benchmarks/ablation-progression.svg)

| 消融阶段 | Recall@1 | Recall@3 | Recall@5 | 正文 F1 | 可追溯率 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|
| `Single Query` | 20.8% | 54.2% | 62.5% | 36.4% | 100.0% | 5.4s |
| `+Multi-Query RRF` | 45.8% | 62.5% | 66.7% | 35.0% | 100.0% | 6.8s |
| `+Rerank` | 54.2% | 70.8% | 75.0% | 42.2% | 100.0% | 13.4s |
| `+Replan` *(recovery 16.7%)* | 54.2% | **91.7%** | **91.7%** | 42.7% | 100.0% | 14.9s |
| **`+Extraction`** *(复用锚点)* | **54.2%** | **91.7%** | **91.7%** | **42.9%** | **100.0%** | 21.0s |

### 5.6 ScholarQA-CS 加权 Rubric + ALCE（n=3, `max_papers=3`, 0 外部检索警告）

![ScholarQA-CS 科研综合与 Rubric/ALCE 对比](../docs/assets/benchmarks/scholarqa-cs-summary.svg)

| 系统 | 完成率 | 锚点核验率 | ALCE Precision | ALCE Recall | Rubric 覆盖率 | 平均核验引用 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 100% | 0.0% | 0.0% | 0.0% | 8.7% | 0.0 | 10.1s |
| Fixed Pipeline | 100% | **100.0%** | 23.9% | 23.9% | 14.6% | 3.3 | 29.9s |
| **Ajisai Agent** | 100% | **100.0%** | **65.8%** | **58.3%** | **21.4%** | **9.3** | 96.4s |

### 5.7 ScholarQA-Multi 跨学科综合与参考对齐（n=3, `max_papers=3`, 0 外部检索警告）

![ScholarQA-Multi 跨学科科研综合与参考对齐对比](../docs/assets/benchmarks/scholarqa-multi-summary.svg)

| 系统 | 完成率 | 锚点核验率 | ALCE Precision | ALCE Recall | 参考对齐总分 | 覆盖 / 一致 / 引用支撑 | 平均核验引用 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 100% | 0.0% | 0.0% | 0.0% | 53.4% | 36.7% / **86.0%** / 37.7% | 0.0 | 10.5s |
| Fixed Pipeline | 100% | **100.0%** | 27.5% | 25.6% | 50.8% | 36.3% / 65.7% / 50.3% | 3.0 | 53.7s |
| **Ajisai Agent** | 100% | **100.0%** | **57.1%** | **51.8%** | **60.1%** | **44.0%** / 85.3% / **51.0%** | **6.7** | 104.0s |

### QASPER 排序诊断

默认主动扩展查询。加上 `--conditional-expand` 后，先判断原问题的 FTS 前五条是否充分，按需扩展，最后统一重排。两条路径判断证据的时机也不同，因此不能把差值全部归因于查询扩展。

```sh
uv run python -m eval.run qasper --arms ajisai_agent -n 6 -o eval/results/expanded.json
uv run python -m eval.run qasper --arms ajisai_agent -n 6 --conditional-expand -o eval/results/conditional.json
```

报告中的 `details.retrieval_trace` 保存查询、各阶段有序锚点 ID、章节和分数。条件路径的 `round1_top` 是未重排的 FTS 结果。主动路径的这一项已重排。`hit@1` 衡量第一条是否匹配任一标注段落，`mrr@5` 取前五条中首次匹配排名的倒数，无命中计零。两者沿用 Recall 的段落匹配规则。未标注有效段落时不计算这两项。

### 单向重排、无提取层

`--no-extraction` 直接使用原文作答。`--no-replan` 同时跳过充分性评估和第二轮检索。以下命令分别运行两种策略，独立执行会重新生成首轮查询和排名。已发布的[配对实验](../docs/benchmarks/qasper-replan-50.md)复用了同一份首轮排序。

```sh
uv run python -m eval.run qasper --arms ajisai_agent -n 50 --no-extraction --no-replan -o eval/results/off.json
uv run python -m eval.run qasper --arms ajisai_agent -n 50 --no-extraction -o eval/results/on.json
```

另见 [Batch 6 多论文证据选择对照](../docs/benchmarks/multi-paper-selection.md)，包含固定候选消融、补检和生成结果。
