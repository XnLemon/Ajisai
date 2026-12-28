# Evaluation Harness (`eval/`)

本目录用于后续开展毕业论文三组对照实验：

1. **Baseline 1 — Naive RAG**：固定单轮向量检索 + 单次生成。
2. **Baseline 2 — Fixed Pipeline**：固定检索 → 解析 → 召回 → 摘要流水线（无自主评估与重规划）。
3. **Ajisai Agent (Ours)**：自主规划状态机 + 受控工具路由 + PowerContext 分层记忆 + 本地确定性页码锚点溯源。

核心评测指标（已由 `ajisai.models.agent.RunMetrics` 与 SQLite `trace_events` 自动采集）：
- **任务完成率 (Task Completion Rate)**
- **工具调用准确率 (Tool Call Accuracy)**
- **检索召回率 (Recall@K)**
- **可追溯性 (Citation Grounding / Verified Anchor Rate)**
