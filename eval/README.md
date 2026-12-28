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
| **`scholarqa`** | 端到端多文献调研综合与引用归因 | [`AkariAsai/ScholarQABench` CS](https://github.com/AkariAsai/ScholarQABench)（自动下载缓存 / `--sample`） | 任务完成率、工具准确率、锚点核验率、**ALCE Citation Precision / Recall** |
| **`ablation`** | 五阶控制变量消融实验（同模型 / 同章节锚点 / 同生成核） | `allenai/qasper` v0.3 dev / `--sample` | `Single Query → +Multi-Query RRF → +Rerank → +Replan → +Memory` 各阶 `Recall@1/@5` 与正文 `Answer F1` |

## 3. 快速运行

```bash
# 1) CiteME（带 --sample 可离线/免 token 立刻试跑；正式评测传 --dataset DATASET.csv 或设 HF_TOKEN）
uv run python -m eval.run citeme --sample --plot-dir eval/figures
uv run python -m eval.run citeme --dataset eval/data/DATASET.csv --limit 30 --plot-dir eval/figures

# 2) QASPER（自动下载并缓存 v0.3 dev CS 论文集，或 --sample 试跑）
uv run python -m eval.run qasper --limit 20 --plot-dir eval/figures

# 3) ScholarQA-CS + ALCE 引用归因三组对照（自动下载 CS 题集，或 --sample 试跑）
uv run python -m eval.run scholarqa --limit 15 --max-papers 3 --plot-dir eval/figures

# 4) 五阶控制变量消融实验（需开启 PowerContext Server 以验证 +Memory 阶段）
uv run python -m eval.run ablation --limit 12 --plot-dir eval/figures

# 5) 从已保存的 JSON 结果单独重新出图（--theme print 导出纯白底 300-DPI 论文打印 PNG）
uv run python -m eval.run plot eval/results/scholarqa_*.json --out eval/figures --theme print
```

## 4. 复核与失败处理

- 评测中，CiteME 的检索词生成、评估和排序，QASPER 的查询扩展，以及带证据的 ALCE 模型评判如抛出异常，结果会记录错误。CLI 对存在逐题错误的报告返回非零退出码，将诊断保存在输出目录的 `*.failed.json`，不会覆盖指定的正式报告或图表。外部文献源部分失效仍可降级，请保留运行日志并单独报告。
- QASPER 自 v2 计分起，在展开参考文献标题前去除行内引用标记。新版 `answer_f1` 按回答正文计算，`answer_f1_with_citations` 保留原来的带引用计分，二者使用同一次生成。查看 `details.answer_body` 和 `details.answer_with_citations` 可复核。旧报告仅有带引用的 F1，不应直接跨版本比较。
- `section_attribution` 衡量前五个检索片段的章节命中。扁平组没有章节元数据或结构化引用 ID，当前图中这两项的零值表示系统未提供这些能力。工具指标统计成功执行比例，不能据此判断模型选择是否正确。
- ScholarQA 的 ALCE 风格评估使用同一模型默认担任评判，按报告和候选片段集合判断支持度，未逐条强制绑定主张与引用。没有原文锚点时无法据此比较归因质量。
