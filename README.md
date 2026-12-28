# Ajisai

**Ajisai** 是一个面向科研文献调研与论文辅助写作的自主规划与工具调用智能体系统（核心包位于 [`src/ajisai`](src/ajisai)）。

![Ajisai 核心架构](docs/assets/architecture.svg)

## 核心特性

- **不自建 RAG，原生接入 PowerContext**：连接独立运行的 [`oceanbase/powercontext`](https://github.com/oceanbase/powercontext) 服务进程，将解析后的论文章节与用户论文草稿写入项目 `Scope` 作为 `Source`，同时在 Ajisai 本地维护轻量 SQLite 锚点索引（`source_id ↔ paper / section / page / bbox`），实现精确到**章节与页码**的确定性引用溯源。
- **双路径模型接入**：默认通过 **OpenAI-Compatible API** 接入 LLM 与 Embedding，同时抽象 `LLMProvider` / `EmbeddingProvider` 接口，按需支持本地模型（如 Ollama / 本地 OpenAI 端点 + `BAAI/bge-m3`）。
- **自主规划与受控工具闭环**：轻量异步状态机显式实现四态证据驱动循环（`sufficient` / `insufficient_evidence` / `conflicting_evidence` / `coverage_gap`），支持查询改写、**OpenAlex `referenced_works` 引文回溯**、异常降级与分阶段耗时观测，覆盖 arXiv、OpenAlex（支持 API Key 与重试）、Semantic Scholar、PDF 版面感知解析、PowerContext 记忆召回与多文献对比等 7 项受控工具。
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

仓库内置多组对照基准（**CiteME** / **QASPER** / **PeerQA (2025)** / **ScholarQA-CS & Multi**）与**五阶控制变量消融实验**，统一输出 Hydrangea Ink SVG / 300-DPI PNG 图表。

### QASPER 50 题全链路对照

| 路径 | R@1 | R@3 | R@5 | Hit@1 | MRR@5 | 正文 F1 | 触发题数 | 模型调用/题 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 18.97% | 41.56% | 63.05% | 28% | 0.462 | 20.67% | 0 | 1.0 |
| Fixed Pipeline | 19.60% | 39.22% | 57.35% | 32% | 0.472 | 26.21% | 0 | 1.0 |
| Ajisai Version B4 | 36.97% | 57.85% | 73.07% | 58% | 0.685 | 22.30% | 40 | 3.0 |
| Ajisai Core（关闭重规划） | 40.83% | 66.23% | 75.06% | 62% | 0.721 | 26.17% | 0 | 3.0 |
| **Ajisai Core（开启重规划）** | **42.83%** | **71.23%** | **81.06%** | **64%** | **0.756** | **26.91%** | 10 | 4.2 |

相比 `Naive RAG`（`R@5 63.05% / MRR@5 0.462 / F1 20.67%`）与 `Fixed Pipeline`（`R@5 57.35% / MRR@5 0.472`），**`Ajisai Core（开启重规划）`** 将 `R@5` 提升至 **`81.06%`**、`MRR@5` 提升至 **`0.756`**、正文 F1 提升至 **`26.91%`**；相对 **`Ajisai Version B4`**（`7f195a6`），`R@5 +7.99pp`、`R@3 +13.38pp`、正文 F1 `+4.61pp`。[逐题数据与评测明细](docs/benchmarks/qasper-replan-50.md)

![QASPER 50 题证据召回曲线](docs/assets/benchmarks/qasper-replan-50-curve.svg)

![QASPER 50 题全链路演进核心指标对照](docs/assets/benchmarks/qasper-replan-50-summary.svg)

### PeerQA（NAACL 2025）审稿问答与拒答对照（n=12）

基于提交 `49d98b1` 隔离实测（8 道可回答 + 4 道不可回答，`gpt-6-luna`）：

| 系统 | R@1 | R@3 | R@5 | MRR@5 | 正文 F1 | 拒答准确率 | 拒答 F1 | 锚点可定位率 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Naive RAG | 52.1% | 83.3% | 95.8% | 0.781 | **22.7%** | 75.0% | 40.0% | 0.0% | 1.9s |
| Fixed Pipeline | 33.3% | 55.8% | 87.1% | 0.588 | 21.1% | 83.3% | 80.0% | 87.5% | 5.6s |
| **Ajisai Agent** | **85.0%** | **97.5%** | **97.5%** | **0.938** | 18.2% | **91.7%** | **88.9%** | **100.0%** | 23.2s |

![PeerQA 2025 证据召回曲线](docs/assets/benchmarks/peerqa-recall-curve.svg)

![PeerQA 2025 检索、回答与拒答对比](docs/assets/benchmarks/peerqa-summary.svg)

### 多基准与五阶严格累加消融

基于 `gpt-6-luna` 与独立进程 `powercontext==1.6.4` 的最新实测结果：

| 基准 | 基线对照 | Ajisai Agent | 关键结论 |
| :--- | :--- | :--- | :--- |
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
