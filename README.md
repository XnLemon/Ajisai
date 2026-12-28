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

仓库内置三组对照基准（**CiteME** / **QASPER** / **ScholarQA-CS + ALCE**）与**五阶控制变量消融实验**，统一输出 Hydrangea Ink SVG / 300-DPI PNG 图表。详见 [eval/README.md](eval/README.md)（含 2026-12-28 阶段实测记录与图表）。

## 提示词与文案

模型提示词在 [prompts](src/ajisai/prompts/) 中通过 Python 常量和函数维护，进度、命令行和报告文案位于 [locales](src/ajisai/locales/)。固定文案默认为简体中文，可通过 `AJISAI_LOCALE=en-US` 切换为英文。详见[文本维护指南](docs/text-resources.md)。
