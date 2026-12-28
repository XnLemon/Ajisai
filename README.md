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

> 本轮原计划扩跑至 QASPER `n=276` 与 PeerQA `n=210` 全量；运行至 QASPER `#225` 左右时 DeepSeek 官方 API 返回 `402 Insufficient Balance`（并发 `workers=10` 下另出现若干 `429` 限流）。以下表格与图表均严格取**四组均无错误的配对交集**（已落盘缓存，充值后可通过 `four_way_eval.py --workers 4` 断点续跑补齐剩余 63 题 QASPER 与 190 题 PeerQA）。

#### 1. QASPER 四组配对对照（`qasper:v0.3-dev`, n=213）

| 系统 | R@1 | 证据召回率* | 引用召回 | 章节命中 | 正文 F1 | Token 召回 | 均词数 | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 19.74% | 60.01% | — | 0.0% | 17.75% | 70.47% | 77w | 0.0% | 0.0% | 1.57s | 1,613 |
| Fixed Pipeline | 19.84% | 54.13% | — | 74.7% | 23.83% | 61.42% | 38w | 98.8% | 0.0% | 1.39s | 1,707 |
| Ajisai Legacy (B8) | 54.17% | 76.82% | — | 91.1% | **25.95%** | 72.93% | 43w | **100.0%** | 0.0% | 8.58s | 8,500 |
| **Ajisai Now (Harness)** | — | **98.04%** | **83.94%** | **94.4%** | 11.23% | **85.68%** | 206w | **100.0%** | 13.2% | 7.74s | 38,235 |

<sub>\* 证据召回率：前三组为 top-5 `Recall@5`，`Ajisai Now` 为可见证据召回（`Visible Recall`），`引用召回`仅统计已核验引用的原文锚点。跨约 230 题真实尝试中，`Ajisai Now` 仅出现 2 例非接口错误（1 例引用 ID 尾部反斜杠笔误、1 例 `max_model_steps`）。</sub>

![QASPER 四组配对对照实验](docs/assets/benchmarks/qasper-4way-ds-flash.svg)

#### 2. PeerQA 四组配对对照（`peerqa:v1.0`, n=20：14 可答 + 6 不可答）

| 系统 | R@1 | 证据召回率* | 引用召回 | 章节命中 | 正文 F1 | Token 召回 | 均词数 | 可答性准确率 | 拒答 F1 | 锚点可定位 | FE 触发 | 平均耗时 | 平均 Token |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 51.19% | 90.48% | — | 42.9% | 17.93% | 29.74% | 78w | 75.00% | 70.59% | 0.0% | 0.0% | 1.31s | 1,667 |
| Fixed Pipeline | 47.62% | 81.91% | — | 85.7% | **20.91%** | 28.22% | 47w | 85.00% | 80.00% | 92.9% | 0.0% | 1.40s | 1,898 |
| Ajisai Legacy (B8) | 81.91% | 91.43% | — | **92.9%** | 20.88% | 26.91% | 49w | 85.00% | 80.00% | **100.0%** | 0.0% | 10.72s | 10,801 |
| **Ajisai Now (Harness)** | — | **100.00%** | **91.43%** | **92.9%** | 11.96% | **33.34%** | 211w | **90.00%** | **85.71%** | **100.0%** | 15.0% | 9.90s | 58,848 |

<sub>\* 统一采用去 Markdown 修饰后的规范化拒答检测（`txtAcc` / `txtF1` 口径与主列一致），避免因加粗语法（如 `does **not report**`）或复数表达（`do not report`）造成假阴性。</sub>

![PeerQA 四组配对对照实验](docs/assets/benchmarks/peerqa-4way-ds-flash.svg)

#### 3. Ajisai Legacy (B8) vs Ajisai Now (Harness) 实测对比与当前不足

![Ajisai Legacy vs Ajisai Now 实测对照](docs/assets/benchmarks/legacy-vs-now-delta.svg)

- **明确收益**：`Ajisai Now` 在保持 **100.0% 锚点可定位率** 的同时，将 QASPER 证据召回提升 **`+21.2pp`**（引用召回 **`+7.1pp`**）、Token 召回提升 **`+12.8pp`**、平均耗时降低 **`10%`**（`8.58s → 7.74s`）；在 PeerQA 上证据召回达 **`100.0%`**（`+8.6pp`）、拒答 F1 提升 **`+5.7pp`**、平均耗时降低 **`8%`**（`10.72s → 9.90s`），并能按需主动触发 `find_evidence`（QASPER `13.2%` / PeerQA `15.0%`）。
- **已暴露的优化空间**：
  1. **回答偏长拖累 F1**：Free QA 模式缺少简洁度约束，均长 `206–211` 词（Legacy 仅 `43–49` 词），导致答案更全（`Token 召回` 更高）但词袋 `F1` 明显偏低（QASPER `11.2% vs 26.0%`）。
  2. **多轮 Token 开销偏高**：Harness 多轮工具上下文累积使平均消耗达 `38.2k–58.8k` Token（Legacy 为 `8.5k–10.8k`）。
  3. **多文献对比交付停滞（ScholarQA-CS 预检, n=3）**：完成题 `42f2553e73` 取得 `ALCE P=83.3% / R=62.5% / Rubric=32.9%`（29 核验引用，`58.4s`），但其余 2/3 在调用 `submit_compare` 前触发 `stagnation_stop`，本轮暂未扩跑 ScholarQA，留作下一步重点调优项。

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
