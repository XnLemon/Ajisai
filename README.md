# Ajisai

**Ajisai** 是一个面向科研文献调研与论文辅助写作的自主规划与工具调用智能体系统（核心包位于 [`src/ajisai`](src/ajisai)）。

![Ajisai 核心架构](docs/assets/architecture.svg)

## 核心特性

- **不自建 RAG，原生接入 PowerContext**：连接独立运行的 [`oceanbase/powercontext`](https://github.com/oceanbase/powercontext) 服务进程，将解析后的论文章节与用户论文草稿写入项目 `Scope` 作为 `Source`，同时在 Ajisai 本地维护轻量 SQLite 锚点索引（`source_id ↔ paper / section / page / bbox`），实现精确到**章节与页码**的确定性引用溯源。
- **双路径模型接入**：默认通过 **OpenAI-Compatible API** 接入 LLM 与 Embedding，同时抽象 `LLMProvider` / `EmbeddingProvider` 接口，按需支持本地模型（如 Ollama / 本地 OpenAI 端点 + `BAAI/bge-m3`）。
- **原生工具调用 Agent Harness（RFC 0001）**：基于原生 Function Calling 的受控研究循环（`src/ajisai/agent/harness/`），将原 Batch 8 证据检索链路封装为按需调用的 `find_evidence` 工具（`rank` / `verify` 模式），结合 `search_passages`、`read_passage`、arXiv / OpenAlex / Semantic Scholar 联邦检索、PDF 版面感知解析、PowerContext 记忆召回与交付校验工具（`submit_augment` / `submit_compare` / `submit_rewrite`），支持预算控制、停滞检测、作用域隔离与中途 `steer` 纠偏。
- **面向自己论文的三大核心工作流**：
  - **补充 (`augment`)**：基于参考文献定位草稿缺失的 Related Work、论据缺口与可插入引用。
  - **对比 (`compare`)**：生成“自己论文 vs 参考文献”的结构化对比矩阵（问题 / 方法 / 指标 / 创新点 / 局限性）。
  - **改写 (`rewrite`)**：产出段级改写建议与依据核验，禁止编造论文与指标。
- **多端就绪 API**：基于 FastAPI 提供 REST + SSE 流式事件协议，后续直接对接 **Tauri v2（Desktop + Android）** 客户端。

详细架构见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

```bash
# 1. 安装核心与开发依赖
uv sync --extra dev

# 2. (可选) 安装本地 Embedding 依赖 (如 BGE-M3)
uv sync --extra dev --extra local

# 3. 启动独立 PowerContext 服务进程
powercontext server run

# 4. 配置环境变量
cp .env.example .env

# 5. 启动 Ajisai API 服务
uv run ajisai serve

# 6. 运行测试
uv run pytest
```

## 评测与消融基准

仓库内置四组对照框架（`Naive RAG` / `Fixed Pipeline` / `Ajisai Legacy (B8)` / `Ajisai Now (Harness)`）及历史多基准与五阶控制变量消融实验，统一输出 Hydrangea Ink SVG / 300-DPI PNG 图表。

### 最新 `deepseek-flash` 四组配对对照（RFC 0001 Harness）

> **QASPER (`qasper:v0.3-dev`) 全量 276 题已全部零错误完成**（1,104/1,104），并完成 **arm-blind LLM-as-a-Judge 盲评**（QASPER `276` + PeerQA `20`，共 1,240/1,240，0 错误，`deepseek-flash` 自评）。PeerQA 当前为 `n=20/210` 配对样本（已缓存，可随时 `--workers 4` 续跑补齐）。

#### 1. QASPER 全量四组配对对照（`qasper:v0.3-dev`, n=276/276）

| 系统 | R@1 | 证据召回率* | 引用召回 | 章节命中 | 正文 F1 | Token 召回 | 均词数 | **盲评 Score** | **盲评 Correct** | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 20.04% | 58.76% | — | 0.4% | 17.69% | 67.92% | 76w | 71.74% | 60.14% | 0.0% | 0.0% | 1.62s | 1,611 |
| Fixed Pipeline | 18.46% | 51.43% | — | 71.7% | 23.23% | 58.74% | 38w | 68.66% | 58.70% | 98.0% | 0.0% | 1.47s | 1,708 |
| Ajisai Legacy (B8) | 53.03% | 75.15% | — | 87.3% | **25.30%** | 70.12% | 43w | 78.80% | 69.57% | 99.3% | 0.0% | 8.97s | 8,582 |
| **Ajisai Now (Harness)** | — | **98.25%** | **83.58%** | **92.8%** | 10.95% | **84.92%** | 215w | **86.59%** | **82.25%** | **99.6%** | 13.4% | 8.11s | 38,826 |

<sub>\* 证据召回率：前三组为 top-5 `Recall@5`，`Ajisai Now` 为可见证据召回（`Visible Recall`），`引用召回`仅统计已核验引用的原文锚点。全量逐题盲评胜负（`Now vs Legacy`）：**45 胜 / 10 负 / 221 平（4.5 : 1）**；共有 **179/276（64.9%）** 题在 `Ajisai Now` 上 `F1 < 0.20` 但 Judge 判为 `correct`，确认旧词袋 `F1` 差距主要源于 `215w vs 43w` 篇幅差异。注：`Naive RAG` 有 1 题因原数据集缺少 `gold_sections` 计为命中（`0.4%`）。</sub>

![QASPER 四组配对对照实验](docs/assets/benchmarks/qasper-4way-ds-flash.svg)

#### 2. PeerQA 四组配对对照（`peerqa:v1.0`, n=20：14 可答 + 6 不可答）

| 系统 | R@1 | 证据召回率* | 引用召回 | 正文 F1 | Token 召回 | 均词数 | **盲评 Score** | **盲评 Correct** | 正则拒答 Acc/F1 | **盲评拒答 Acc/F1** | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 51.19% | 90.48% | — | 17.93% | 29.74% | 78w | 78.57% | 64.29% | 75.0% / 70.6% | **90.0% / 85.7%** | 0.0% | 0.0% | 1.31s | 1,667 |
| Fixed Pipeline | 47.62% | 81.91% | — | **20.91%** | 28.22% | 47w | 82.14% | 71.43% | 85.0% / 80.0% | 85.0% / 80.0% | 92.9% | 0.0% | 1.40s | 1,898 |
| Ajisai Legacy (B8) | 81.91% | 91.43% | — | 20.88% | 26.91% | 49w | **89.29%** | **85.71%** | 85.0% / 80.0% | **90.0% / 85.7%** | **100.0%** | 0.0% | 10.72s | 10,801 |
| **Ajisai Now (Harness)** | — | **100.00%** | **91.43%** | 11.96% | **33.34%** | 211w | 85.71% | 78.57% | **90.0% / 85.7%** | **90.0% / 85.7%** | **100.0%** | 15.0% | 9.90s | 58,848 |

<sub>\* 盲评 Judge（`deepseek-flash`，arm-blind）独立判定语义正确性与是否拒答；`PeerQA n=20` 样本量仍较小，后续可断点续跑扩至全量 210 题。</sub>

![PeerQA 四组配对对照实验](docs/assets/benchmarks/peerqa-4way-ds-flash.svg)

#### 3. Ajisai Legacy (B8) vs Ajisai Now (Harness) 实测对比与当前不足

![Ajisai Legacy vs Ajisai Now 实测对照](docs/assets/benchmarks/legacy-vs-now-delta.svg)

- **明确收益**：`Ajisai Now` 在全量 QASPER（`n=276`，零错误）上不仅保持 **99.6% 锚点可定位率**、证据召回 **`+23.1pp`**（`75.2% → 98.3%`）、引用召回 **`+8.4pp`**（`83.6%`）、平均耗时 **`-10%`**（`8.97s → 8.11s`），在 arm-blind 盲评中同样显著领先 `Legacy`：**`Correct +12.68pp`**（`82.25% vs 69.57%`）、**`Score +7.79pp`**（`86.59% vs 78.80%`）、逐题胜负 **`45 : 10`（4.5 : 1）**；在 PeerQA（`n=20`）上证据召回达 **`100.0%`**（`+8.6pp`）、盲评拒答 F1 与 `Legacy` 持平（`85.7%`）。
- **已暴露的优化空间**：
  1. **多轮 Token 开销偏高（`4.5×`）**：Harness 多轮工具上下文累积使平均消耗达 `38.8k–58.8k` Token（Legacy 为 `8.6k–10.8k`）。
  2. **回答偏长（`211–215w vs 43–49w`）**：虽然盲评确认语义正确率显著更高（179/276 题 `F1 < 0.20` 却被判 `correct`），但过长正文仍拉低词袋 `F1` 且增加输出成本。
  3. **多文献对比交付停滞（ScholarQA-CS 预检, n=3）**：完成题 `42f2553e73` 取得 `ALCE P=83.3% / R=62.5% / Rubric=32.9%`（29 核验引用，`58.4s`），但其余 2/3 在调用 `submit_compare` 前触发 `stagnation_stop`，本轮暂未扩跑 ScholarQA，留作下一步重点调优项。
  4. **同源盲评局限**：当前 Judge 与被测系统同为 `deepseek-flash`（虽已隐藏 arm 名），正式论文建议抽样异构模型做交叉 Judge 验证。

### 历史多基准与五阶消融（`gpt-6-luna`）

以下为早期基于 `gpt-6-luna` 与独立进程 `powercontext==1.6.4` 的对照结果（保留用于纵向参考，不与 `deepseek-flash` 直接混比）：

#### QASPER 50 题流水线演进对照（`qasper:v0.3-dev`, n=50）

| 路径 | R@1 | R@3 | R@5 | Hit@1 | MRR@5 | 正文 F1 | 触发题数 | 模型调用/题 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 18.97% | 41.56% | 63.05% | 28% | 0.462 | 20.67% | 0 | 1.0 |
| Fixed Pipeline | 19.60% | 39.22% | 57.35% | 32% | 0.472 | 26.21% | 0 | 1.0 |
| Ajisai Version B4 | 36.97% | 57.85% | 73.07% | 58% | 0.685 | 22.30% | 40 | 3.0 |
| Ajisai Core（关闭重规划） | 40.83% | 66.23% | 75.06% | 62% | 0.721 | 26.17% | 0 | 3.0 |
| **Ajisai Core（开启重规划）** | **42.83%** | **71.23%** | **81.06%** | **64%** | **0.756** | **26.91%** | 10 | 4.2 |

[逐题数据与评测明细](docs/benchmarks/qasper-replan-50.md)

![QASPER 50 题证据召回曲线](docs/assets/benchmarks/qasper-replan-50-curve.svg)

![QASPER 50 题全链路演进核心指标对照](docs/assets/benchmarks/qasper-replan-50-summary.svg)

#### 多基准与五阶严格累加消融

| 基准 | 基线对照 | Ajisai Agent | 关键结论 |
| :--- | :--- | :--- | :--- |
| **PeerQA 2025**（`49d98b1`, n=12） | Naive: R@5 `95.8%` / 拒答 F1 `40.0%`<br>Fixed: R@5 `87.1%` / 拒答 F1 `80.0%` | **R@1 `85.0%` / R@5 `97.5%` / 拒答 F1 `88.9%`**（`23.2s`） | 锚点可定位率 `100%` |
| **CiteME**（`builtin-sample`, n=5） | Fixed: R@5 `80.0%` / MRR `0.80` | **R@5 `100.0%` / MRR `0.90`**（`15.5s`） | OpenAlex 引文回溯将 `ReAct` 救回 #1（Replan 补救率 `20.0%`） |
| **ScholarQA-CS**（`max_papers=3`, n=3, 0 警告） | Naive: ALCE `0/0` / Rubric `8.7%`<br>Fixed: ALCE `23.9%/23.9%` / Rubric `14.6%` | **ALCE `65.8%/58.3%` / Rubric `21.4%`**（`9.3` 引用） | 锚点核验率 `100%`，ALCE P/R 较 Fixed **`+41.9/+34.4pp`** |
| **ScholarQA-Multi**（生物医学, n=3, 0 警告） | Naive: ALCE `0/0` / 参考对齐 `53.4%`<br>Fixed: ALCE `27.5%/25.6%` / 参考对齐 `50.8%` | **ALCE `57.1%/51.8%` / 参考对齐 `60.1%`**（`6.7` 引用） | 跨学科仍领先 Fixed **`+29.6/+26.2pp`**（参考对齐 **`+9.3pp`**） |
| **五阶严格累加消融**（`QASPER`, n=6） | `Single Query`: R@1 `20.8%` / R@5 `62.5%` / F1 `36.4%` | **`+RRF → +Rerank → +Replan → +Extraction`**: **R@1 `54.2%` / R@3/R@5 `91.7%` / F1 `42.9%`** | 检索与问答指标逐阶单调提升 |

![ScholarQA-CS 科研综合与 Rubric/ALCE 对比](docs/assets/benchmarks/scholarqa-cs-summary.svg)

![ScholarQA-Multi 跨学科科研综合与参考对齐对比](docs/assets/benchmarks/scholarqa-multi-summary.svg)

![Ajisai 五阶消融曲线](docs/assets/benchmarks/ablation-progression.svg)

完整逐套件数据、全部图表与复现命令见 [eval/README.md](eval/README.md)。

## 提示词与文案

模型提示词在 [prompts](src/ajisai/prompts/) 中通过 Python 常量和函数维护，进度、命令行和报告文案位于 [locales](src/ajisai/locales/)。固定文案默认为简体中文，可通过 `AJISAI_LOCALE=en-US` 切换为英文。详见[文本维护指南](docs/text-resources.md)。
