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

仓库内置三组对照基准（**CiteME** / **QASPER** / **ScholarQA-CS + ALCE**）与**五阶控制变量消融实验**，统一输出 Hydrangea Ink SVG / 300-DPI PNG 图表。

### QASPER 单向重排与重规划（50 题）

| gpt-6-luna · 无提取层 | R@1 | R@3 | R@5 | 正文 F1 | 平均模型调用 |
|---|---:|---:|---:|---:|---:|
| B4 原版 | 36.97% | 57.85% | 73.07% | 22.30% | 3.0 |
| Core 关闭重规划 | 40.83% | 66.23% | 75.06% | 26.17% | 3.0 |
| Core 开启重规划 | 42.83% | 71.23% | 81.06% | 26.91% | 4.2 |

固定 Core 首轮结果后，10/50 题触发重规划。R@5 提升 6.00 个百分点，正文 F1 提升 0.74 个百分点，模型调用增加 40%。两个增益的配对置信区间均包含零。B4 使用独立检索流程。[实验设计、逐题数据与成本](docs/benchmarks/qasper-replan-50.md)

### 历史小样本实验

阶段实测汇总（2026-12-28，`gpt-6-luna` + 独立进程 `powercontext==1.6.4`）：

| 基准 | 基线对照 | Ajisai Agent | 关键结论 |
| :--- | :--- | :--- | :--- |
| **CiteME**（`builtin-sample`, n=5） | Fixed: R@5 `80.0%` / MRR `0.80` | **R@5 `100.0%` / MRR `0.90`**（`15.5s`） | OpenAlex 引文回溯将此前未命中的 `ReAct` 救回 #1（Replan 补救率 `20.0%`） |
| **QASPER**（`v0.3-dev`, n=6） | Naive: R@1 `12.5%` / R@5 `66.7%` / 章节 `0%`<br>Fixed: R@1 `20.8%` / R@5 `62.5%` | **R@1 `70.8%` / R@5 `91.7%` / 章节 `100%`**<br>正文 F1 **`32.1%`**（2/6 早停） | B4 六题开发样例（Replan 补救率 `33.3%`） |
| **五阶消融**（QASPER, n=6） | `Single Query`: R@1 `20.8%` / R@5 `62.5%` / F1 `33.4%` | **`+RRF → +Rerank`**: R@1 **`45.8%`** / R@3 **`75.0%`** / R@5 **`75.0%`** / F1 **`35.5%`** | 查询融合与重排收益最稳定单调；单篇无状态 QA 不体现跨会话记忆优势 |
| **ScholarQA-CS + ALCE**（n=2, 0 外部警告） | Fixed: ALCE P/R `71.4% / 68.8%`（`5.0` 引用，`44.5s`） | **ALCE P/R `75.0% / 75.0%`**（`8.5` 引用，`98.2s`） | 锚点核验率 `100%`；拆解 arXiv 超时并接入 OpenAlex Key 后耗时降 **60%** |

![QASPER Recall@K](docs/assets/benchmarks/qasper-recall-curve.svg)

![Ajisai 五阶消融曲线](docs/assets/benchmarks/ablation-progression.svg)

- **诚实边界**：上表历史样本量较小（`n=2~6`），ScholarQA-CS 的 ALCE 为同模型评判且排除了 arXiv-only 限流的 `naive_rag`；正式论文实验需扩充样本并引入跨模型评委。
- **架构启示**：PowerContext 的作用域记忆价值应在**多文献、跨轮次/跨会话研究项目**中单独开展对照验证，而非单篇短问答。

完整逐套件数据、全部图表与复现命令见 [eval/README.md](eval/README.md)。

## 提示词与文案

模型提示词在 [prompts](src/ajisai/prompts/) 中通过 Python 常量和函数维护，进度、命令行和报告文案位于 [locales](src/ajisai/locales/)。固定文案默认为简体中文，可通过 `AJISAI_LOCALE=en-US` 切换为英文。详见[文本维护指南](docs/text-resources.md)。
