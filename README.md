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

基于两大**全量真实学术数据集**四组配对对照（**QASPER `n=276/276`**，`deepseek-flash`；**PeerQA `n=209/210`**，`gpt-6-luna`；均附 arm-blind LLM-as-a-Judge 盲评，共 **2,668 条零错误盲评判分**），直观展示 Ajisai 相对传统方式的提升：

### 相比传统方案的核心优势

- **vs `Naive RAG`（扁平切块直出）**：QASPER 全量盲评正确率 **`+22.1pp`**（`82.25% vs 60.14%`）、证据召回 **`+39.5pp`**（`98.25% vs 58.76%`）；PeerQA 全量盲评正确率 **`+10.1pp`**（`35.81% vs 25.68%`）、盲评 Score **`+12.2pp`**（`48.99% vs 36.82%`）、确定性锚点可定位率 **`99.6–100.0% vs 0.0%`**。
- **vs `Fixed Pipeline`（单轮固定检索 + 结构化生成）**：QASPER 盲评正确率 **`+23.6pp`**（`82.25% vs 58.70%`）、证据召回 **`+46.8pp`**；PeerQA 盲评正确率 **`+4.1pp`**（`35.81% vs 31.76%`）、盲评拒答 Acc **`+3.9pp`**（`71.8% vs 67.9%`）。
- **vs `Ajisai Legacy (B8)`（固定多阶段流水线）**：原生工具循环仅在 `7.2–13.4%` 难题按需触发 `find_evidence`，QASPER 盲评正确率 **`+12.7pp`**（逐题 **`45:10` / 4.5:1**）、耗时 **`-10%`**；PeerQA 拿下**盲评 Score（`48.99%`）、Correct（`35.81%`）、拒答 Acc（`71.8%`）、拒答 F1（`45.9% vs 41.1%`）、综合分（`46.65%`）全部第一**，耗时 **`-43%`**（`21.98s → 12.49s`），`gpt-6-luna` Token 仅 `1.45×`（`15.0k vs 10.4k`）。

### 1. QASPER 全量四组配对对照（`qasper:v0.3-dev`, n=276/276, `deepseek-flash`）

| 系统 | R@1 | 证据召回率* | 引用召回 | 章节命中 | 正文 F1 | Token 召回 | 均词数 | **盲评 Score** | **盲评 Correct** | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 20.04% | 58.76% | — | 0.4% | 17.69% | 67.92% | 76w | 71.74% | 60.14% | 0.0% | 0.0% | 1.62s | 1,611 |
| Fixed Pipeline | 18.46% | 51.43% | — | 71.7% | 23.23% | 58.74% | 38w | 68.66% | 58.70% | 98.0% | 0.0% | 1.47s | 1,708 |
| Ajisai Legacy (B8) | 53.03% | 75.15% | — | 87.3% | **25.30%** | 70.12% | 43w | 78.80% | 69.57% | 99.3% | 0.0% | 8.97s | 8,582 |
| **Ajisai Now (Harness)** | — | **98.25%** | **83.58%** | **92.8%** | 10.95% | **84.92%** | 215w | **86.59%** | **82.25%** | **99.6%** | 13.4% | 8.11s | 38,826 |

<sub>\* 证据召回率：前三组为 top-5 `Recall@5`，`Ajisai Now` 为可见证据召回（`Visible Recall`），`引用召回`仅统计已核验引用的原文锚点。注：`Naive RAG` 有 1 题因原数据集缺少 `gold_sections` 计为命中（`0.4%`）。</sub>

![QASPER 四组配对对照实验](docs/assets/benchmarks/qasper-4way-ds-flash.svg)

### 2. PeerQA 全量四组配对对照（`peerqa:v1.0`, n=209/210, `gpt-6-luna`）

| 系统 | R@1 | 证据召回率* | 引用召回 | 正文 F1 | Token 召回 | 均词数 | **盲评 Score** | **盲评 Correct** | **盲评拒答 Acc/F1 (P/R)** | **综合分** | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 38.68% | 68.45% | — | 23.83% | 27.47% | 42w | 36.82% | 25.68% | 64.6% / **47.1%** (41.8%/54.1%) | 41.87% | 0.0% | 0.0% | 3.44s | 1,449 |
| Fixed Pipeline | 32.84% | 65.84% | — | 23.83% | 24.94% | 31w | 44.26% | 31.76% | 67.9% / 44.6% (45.0%/44.3%) | 44.26% | 95.6% | 0.0% | 6.90s | 3,614 |
| Ajisai Legacy (B8) | 59.98% | 79.01% | — | **24.74%** | 25.55% | 33w | 47.64% | 32.43% | 69.9% / 41.1% (47.8%/36.1%) | 44.26% | 98.7% | 0.0% | 21.98s | 10,400 |
| **Ajisai Now (Harness)** | — | **85.65%** | 69.57% | 23.56% | **33.05%** | 68w | **48.99%** | **35.81%** | **71.8%** / 45.9% (**52.1%**/41.0%) | **46.65%** | **100.0%** | 7.2% | **12.49s** | 15,042 |

<sub>\* `综合分` = 可答题语义得分（148 题）+ 不可答题成功拒答得分（61 题）在 209 题上的均值；逐题胜负：`Now vs Legacy` **`32:28`（1.14:1）**、`Now vs Fixed` **`39:29`**、`Now vs Naive` **`43:30`**。全量 840 条仅 `#018`（`Now`）1 题因模型抄错超长 hash-like `source_id` 失败（短引用句柄修复已排入下一分支）。</sub>

![PeerQA 全量四组配对对照实验](docs/assets/benchmarks/peerqa-4way-luna.svg)

### 3. Legacy vs Now 综合对照与当前局限

![Ajisai Legacy vs Ajisai Now 实测对照](docs/assets/benchmarks/legacy-vs-now-delta.svg)

> **当前工程权衡（下一步优化重点）**：`deepseek-flash` 下 `Ajisai Now` 多轮上下文累积带来 **`4.5×` Token 开销**（`38.8k vs 8.6k`）与偏长回答（`215w vs 43w`），而 `gpt-6-luna` 下已收敛至 **`1.45×` Token（`15.0k vs 10.4k`）与 `68w` 均长**；超长哈希 `source_id` 偶发抄错（PeerQA `#018`）；另在 `ScholarQA-CS (n=3)` 预检中完成题 `42f2553e73` 达 `ALCE P=83.3% / R=62.5% / Rubric=32.9%`，但其余 2/3 在 `submit_compare` 前触发 `stagnation_stop`；当前各套 Judge 均与被测模型同源（已隐藏 arm 名，正式论文建议异构模型交叉抽检）。

<details>
<summary>历史评测与五阶消融记录（<code>gpt-6-luna</code>）</summary>

以下为早期基于 `gpt-6-luna` 与独立进程 `powercontext==1.6.4` 的对照数据（不与 `deepseek-flash` 直接混比）：

| 基准 | 基线对照 | Ajisai Agent | 关键结论 |
| :--- | :--- | :--- | :--- |
| **QASPER 50 题**（`v0.3-dev`） | Naive: R@5 `63.05%` / F1 `20.67%`<br>Fixed: R@5 `57.35%` / F1 `26.21%` | **R@5 `81.06%` / MRR `0.756` / F1 `26.91%`** | 相对 Version B4 `R@5 +7.99pp`（[逐题明细](docs/benchmarks/qasper-replan-50.md)） |
| **PeerQA 2025**（`49d98b1`, n=12） | Naive: R@5 `95.8%` / 拒答 F1 `40.0%`<br>Fixed: R@5 `87.1%` / 拒答 F1 `80.0%` | **R@1 `85.0%` / R@5 `97.5%` / 拒答 F1 `88.9%`**（`23.2s`） | 锚点可定位率 `100%` |
| **CiteME**（`builtin-sample`, n=5） | Fixed: R@5 `80.0%` / MRR `0.80` | **R@5 `100.0%` / MRR `0.90`**（`15.5s`） | OpenAlex 引文回溯将 `ReAct` 救回 #1（Replan 补救率 `20.0%`） |
| **ScholarQA-CS**（`max_papers=3`, n=3） | Naive: ALCE `0/0` / Rubric `8.7%`<br>Fixed: ALCE `23.9%/23.9%` / Rubric `14.6%` | **ALCE `65.8%/58.3%` / Rubric `21.4%`**（`9.3` 引用） | 锚点核验率 `100%`，ALCE P/R 较 Fixed **`+41.9/+34.4pp`** |
| **ScholarQA-Multi**（生物医学, n=3） | Naive: ALCE `0/0` / 参考对齐 `53.4%`<br>Fixed: ALCE `27.5%/25.6%` / 参考对齐 `50.8%` | **ALCE `57.1%/51.8%` / 参考对齐 `60.1%`**（`6.7` 引用） | 跨学科领先 Fixed **`+29.6/+26.2pp`**（参考对齐 **`+9.3pp`**） |
| **五阶严格累加消融**（`QASPER`, n=6） | `Single Query`: R@1 `20.8%` / R@5 `62.5%` / F1 `36.4%` | **`+RRF → +Rerank → +Replan → +Extraction`**: **R@1 `54.2%` / R@3/R@5 `91.7%` / F1 `42.9%`** | 检索与问答指标逐阶单调提升 |

历史图表与完整复现命令见 [eval/README.md](eval/README.md)。

</details>

完整逐套件数据、历史图表与复现命令见 [eval/README.md](eval/README.md)。

## 提示词与文案

模型提示词在 [prompts](src/ajisai/prompts/) 中通过 Python 常量和函数维护，进度、命令行和报告文案位于 [locales](src/ajisai/locales/)。固定文案默认为简体中文，可通过 `AJISAI_LOCALE=en-US` 切换为英文。详见[文本维护指南](docs/text-resources.md)。
