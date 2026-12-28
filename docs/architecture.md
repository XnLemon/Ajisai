# Ajisai Core 架构与接口设计

Ajisai（紫阳花）是一个面向科研文献分析与论文辅助写作的自主规划智能体系统（`src/ajisai`）。本设计优先落地 **Ajisai Core**，为后续 **Tauri v2（Desktop + Android）** 客户端以及毕业论文三组对照实验（Naive RAG / 固定流程 / 自主规划与记忆智能体）提供稳定、可观测、可评测的内核与协议。

---

## 1. 仓库目录规划

```text
Ajisai/
├── AGENTS.md                   # 仓库模块收口与测试规范 (Behavior + Regression)
├── pyproject.toml              # Python 工程配置 (uv + hatchling, src layout)
├── README.md
├── .env.example
├── docs/
│   ├── architecture.md         # 本文档
│   └── text-resources.md       # 提示词与双语界面文本维护指南
├── src/
│   └── ajisai/
│       ├── config.py           # 环境变量与配置 (Locale / LLM / Embedding / PowerContext / 存储)
│       ├── models/             # Pydantic 领域模型 (Project, Paper, Draft, Anchor, Plan, Trace, Report)
│       ├── prompts/            # 面向模型的指令与强类型 Prompt Builder (common / agent / workflows / tools / provider)
│       ├── locales/            # 面向用户的固定文案词典 (zh-CN / en-US) 与只读进度事件渲染 (progress.py)
│       ├── providers/          # 双路径模型接入 (OpenAI-Compatible 默认 + Local 可插拔实现)
│       ├── memory/             # PowerContext 独立进程桥接 + 本地轻量 SQLite 锚点索引
│       ├── ingestion/          # 版面感知论文/草稿解析 (PyMuPDF / PyMuPDF4LLM / Markdown)
│       ├── tools/              # >=5 类受控工具 (arXiv / OpenAlex / S2 / 详情 / 解析入库 / 记忆召回 / 对比)
│       ├── agent/              # 轻量 Async 状态机 (Plan -> Execute -> Evaluate -> Replan) + SSE 事件流
│       ├── workflows/          # 核心工作流: 补充 (augment) / 对比 (compare) / 改写 (rewrite)
│       ├── api/                # FastAPI REST + SSE 服务 (供未来 Tauri Desktop/Android 连接)
│       ├── service.py          # 应用编排门面 (供 FastAPI / CLI / eval 复用)
│       └── cli.py              # CLI 入口 (服务启动、项目/论文管理、运行研究任务)
├── tests/                      # 按模块与验收层分类的离线 Behavior & Regression 测试
│   ├── acceptance/             # 端到端 API / 工作流验收测试
│   ├── ingestion/              # 文档解析与锚点溯源测试
│   ├── memory/                 # PowerContext 集成、降级与排序回归测试
│   ├── tools/                  # 联邦检索去重 / RRF 回归与受控工具测试
│   └── text/                   # 双语词典契约与 CLI 渲染行为测试
├── eval/                       # 论文三组对照实验与指标评估脚本预留目录
└── app/                        # (后续阶段) Tauri v2 Desktop + Android 客户端
```

---

## 2. 核心架构与数据流

```text
           [CLI / 未来 Tauri Desktop & Android App]
                             │ HTTP REST + SSE
                             ▼
                ┌─────────────────────────┐
                │   Ajisai FastAPI Core   │
                └────────────┬────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Agent State     │ │ Controlled      │ │ Model Providers │
│ Machine         │ │ Tool Registry   │ │ - OpenAI API    │
│ Plan -> Execute │ │ 1. Search Papers│ │   (LLM + Embed) │
│ -> Eval ->      │ │ 2. Paper Detail │ │ - Local Adapter │
│ Replan + Trace  │ │ 3. Fetch&Parse  │ │   (BGE-M3/HTTP) │
└────────┬────────┘ │ 4. Memory Recall│ └─────────────────┘
         │          │ 5. Paper Compare│
         │          └────────┬────────┘
         │                   │
         ▼                   ▼
┌─────────────────────────────────────────────────────────┐
│               Memory & Provenance Layer                 │
│  ┌──────────────────────┐   ┌────────────────────────┐  │
│  │ PowerContext Server  │   │ Ajisai Local SQLite    │  │
│  │ (独立进程 HTTP SDK)   │◄─►│ - projects / drafts    │  │
│  │ - Scope = project_id │   │ - papers / runs/traces │  │
│  │ - Sources (原文片段)  │   │ - source_id -> Anchor  │  │
│  │ - Atomic/Topic Memory│   │   (paper, §sec, p.N,   │  │
│  │ - context/prepare    │   │    bbox, verbatim text)│  │
│  └──────────────────────┘   └────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

---

## 3. 关键设计决策

### 3.1 不自建 RAG：PowerContext 独立进程 + 本地轻量锚点索引
- **独立进程运行**：`powercontext server` 作为独立服务运行，Ajisai 通过 `PowerContextClient`（及受控 HTTP fallback）与之通信。
- **Scope 隔离**：每个研究项目（绑定用户的目标论文/草稿）对应一个唯一 `scope_id`（如 `ajisai:project:<project_id>`）。
- **Source 入库 + 本地轻量锚点索引**：
  - 论文 PDF/Markdown 经版面感知解析后，按章节切分为语义完整的文本块（Section Chunks）。
  - 每个块生成稳定 `source_id`（`ajisai:<kind>:<slug>:p<page>:c<idx>:<hash>`），写入 PowerContext 作为 `Source`（附带论文/章节/页码元信息）。
  - Ajisai 本地 SQLite 维护极轻量的 `anchors` 索引表，记录 `source_id ↔ (paper_id, paper_title, section_path, page_start, page_end, bbox_json, excerpt, sha256)`，同时存储项目、草稿、论文元数据与 Agent 执行轨迹（`runs` / `trace_events`）。
  - 检索与上下文装配由 PowerContext 负责（`context/prepare`、`search_memory`）；当 PowerContext 暂未启动或离线测试时，本地轻量索引提供只读 FTS5 降级路径以保证可测性与健壮性，同时在结果中显式标明 `memory_backend`。
- **确定性引用防幻觉**：生成报告、对比表与改写建议时，要求模型引用严格锚点 ID（`[cite:<source_id>]`），由后端通过本地 `anchors` 表确定性解析为 `[PaperTitle, §Section, p.N]` 并计算引用核验率（Traceability）。

### 3.2 双路径模型接入（OpenAI-Compatible 默认 + Local 可插拔）
- `LLMProvider` 与 `EmbeddingProvider` 均通过 Python `Protocol` 抽象：
  - **OpenAI-Compatible（默认主力）**：支持 OpenAI 及任何兼容网关（DeepSeek、Qwen、OpenRouter、vLLM、Ollama `/v1`），同时承接 Chat Completions（含 Tool Calling 与 Structured Outputs）和 Embeddings。
  - **Local Provider（可选扩展）**：支持本地 `sentence-transformers`（如 `BAAI/bge-m3`）与本地推理端点（如 Ollama / OpenAI-compatible 本地服务），通过可选依赖组 `[local]` 按需安装，零资源环境下默认不引入 PyTorch 重依赖。

### 3.3 MVP 核心闭环：任务 → 论文查询 → 对自己论文的补充 / 对比 / 改写
第一阶段聚焦把基础链路打通并打扎实：
1. **导入任务与自己的论文草稿**：支持 Markdown / 纯文本 / PDF，自动解析为带章节与页码锚点的 `DraftDocument` 并写入项目 Scope。
2. **自主规划（Plan）**：根据任务目标与用户草稿，拆解结构化子任务、初步检索词与期望覆盖维度。
3. **工具路由执行（Execute）**：按需调度受控工具（arXiv / OpenAlex / Semantic Scholar 检索 → 详情获取 → 下载与版面解析并入 PowerContext Source → PowerContext 记忆召回 → 多文献维度抽取与对比）。
4. **结果评估与重规划（Evaluate & Replan）**：评估已获取证据对任务与草稿章节的覆盖度；若不足或出现工具异常/限流，自动触发查询改写、切换数据源或补充下载解析，直到满足覆盖度或达到迭代上限。
5. **面向自己论文的三大交付动作（Workflows）**：
   - **`augment`（补充）**：识别草稿中缺失的 Related Work、论据缺口与可补充文献，给出插入位置与带依据引用。
   - **`compare`（对比）**：产出 `自己论文 vs 参考文献` 结构化对比矩阵（研究问题、核心方法、关键指标、创新点、局限性），每个单元格可溯源。
   - **`rewrite`（改写）**：针对指定章节或全文生成段级改写建议（原文 / 改写后 / 变更理由 / 原文依据锚点），严格禁止编造文献或指标。

---

## 4. 前后端事件契约（面向后续 Tauri Desktop & Android）

所有长耗时研究任务通过 `POST /v1/projects/{project_id}/runs` 触发（支持可选请求级 `locale` 覆盖服务端默认报告标签语言），并通过 `GET /v1/runs/{run_id}/events`（SSE）流式推送结构化事件（客户端可结合 [text-resources.md](text-resources.md) 按自身语言渲染进度文案）：
- `run_started`
- `plan_created`
- `tool_called` / `tool_succeeded` / `tool_failed`
- `paper_ingested`
- `evaluation_completed`
- `replan_triggered`
- `workflow_completed`
- `run_completed` / `run_failed`

每一条事件同步落库至 SQLite `trace_events`，既支撑前端断线重连（Android 切后台恢复），也直接作为论文实验统计**任务完成率、工具调用准确率、Recall@K、可追溯性**的原始数据源。
