# Ajisai 文本维护

按文本的读者选择修改位置。提示词和词典都随 Python 包发布。修改后重启 CLI 或服务即可加载新版本。

| 想改的内容 | 相对于 `src/ajisai/` 的位置 |
|---|---|
| 规划、评估和查询改写指令 | `prompts/agent.py`，查询改写随评估执行 |
| 文献维度抽取和工具用途描述 | `prompts/tools.py` |
| 补充、对比、改写 | `prompts/workflows.py`，共用 `build_workflow_prompt()` |
| 引用规则、召回记忆和原文格式 | `prompts/common.py` |
| JSON 输出要求与纠错重试 | `prompts/provider.py` |
| 进度、CLI 帮助、报告标签和评估降级说明 | `locales/zh-CN.json`、`locales/en-US.json` |
| 事件到进度文案的映射 | `locales/progress.py` |

## 修改模型指令

固定指令直接修改 Python 常量，例如 `PLANNER_SYSTEM_PROMPT`。动态输入由带类型标注的函数拼接，例如 `build_planner_prompt(request, draft, draft_summary)`。用户输入和论文正文只作为字符串值传入，保留原文中的花括号和引用标记。

多个工作流和论文抽取工具共用 `GROUNDING_RULES`。六个工具的用途描述集中在 `TOOL_DESCRIPTIONS`。改动 `source_id`、`citation_ids`、`[cite:<source_id>]` 等标记时，须同步核对引用解析和测试。工具参数类型、枚举和字段说明仍由 Python Schema 管理。

## 修改界面与报告

默认使用简体中文。在 `.env` 设置 `AJISAI_LOCALE=en-US` 可切换为英文。此设置控制固定文案，模型生成的正文和研究缺口仍遵循任务及草稿的语言要求。第三方报错和开发日志保留原文。

词典使用 Python 命名占位符，例如 `{count}`。两份词典的键名、占位符和格式说明应相同。新增工具时补充 `tool.<工具名>`。增加新的进度展示时，优先从已有事件读取数量、标题和研究缺口。不要为生成状态提示额外请求模型。SQLite 和 SSE 保存结构化事件，客户端可按自身语言重新渲染。

```sh
uv run ajisai run --help
AJISAI_LOCALE=en-US uv run ajisai run --help
uv run --extra dev pytest -q
```

调试时可给 `ajisai run` 添加 `--verbose` 查看原始事件，内容可能含有用户任务和草稿信息。
