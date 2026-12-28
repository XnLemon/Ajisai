import type {
  DraftDocument,
  DraftSection,
  PaperRecord,
  Project,
  ResearchRunResult,
  ResolvedCitation,
  RewriteEdit,
  TraceEvent,
  WorkflowAction,
} from "../types/ajisai.ts";

export const DEMO_PROJECT: Project = {
  project_id: "demo_proj_ajisai",
  title: "毕业论文：可追溯科研智能体",
  description: "演示工作区 · 聚焦作用域记忆、引用溯源与自主重规划闭环",
  scope_id: "ajisai:project:demo_proj_ajisai",
  created_at: "2026-12-28T06:00:00Z",
  updated_at: "2026-12-28T06:00:00Z",
};

const SAMPLE_MARKDOWN = `# 面向科研写作的自主规划与引用可追溯智能体

## 1. 引言
近年来，大语言模型（LLM）在文献检索与辅助写作场景中展现了显著潜力。然而，传统检索增强生成（Naive RAG）方法往往依赖单轮固定检索，面对跨章节对比与证据不足问题时缺乏自主重规划能力，且生成的学术引用容易出现幻觉或章节错位。

本文提出 Ajisai，一个结合项目作用域记忆与确定性锚点溯源的自主科研智能体框架，旨在帮助研究者针对自己的论文草稿完成证据补充、结构化对比与有据改写。

## 2. 相关工作
早期的学术问答系统大多采用向量相似度检索拼接上下文的方式生成答案。这种方式在多文献综述任务中容易遗漏关键基线论文，也难以区分不同文献对同一指标的实验条件差异。

近期研究开始引入智能体工具调用与迭代式检索（如 Self-RAG、ReAct 等），但多数工作仍缺少对用户本地草稿章节的结构化对齐，以及严格可核验的页码级引用锚点。

## 3. 方法设计
Ajisai 采用轻量级异步四态证据循环：规划（Plan）→ 工具执行（Execute）→ 覆盖度评估（Evaluate）→ 自主重规划（Replan）。当检测到证据缺口时，系统可自动触发查询改写或沿 OpenAlex 引文网络进行反向回溯。

在记忆与溯源层，系统将论文章节切分为带唯一 source_id 的语义块写入独立 PowerContext 进程，并在本地 SQLite 维护轻量级锚点索引，从而将模型输出中的引用标记确定性还原为「论文标题、章节、页码」。

## 4. 初步实验与局限
在 QASPER 与 CiteME 小规模样本上，章节感知索引与加权多路 RRF 显著提升了 Recall@1 与章节定位准确率。目前实验样本量仍有限，跨模型评委检验与多轮跨会话项目记忆对照将在下一阶段补充。`;

export function parseMarkdownDraftClient(
  content: string,
  titleHint?: string,
  projectId = DEMO_PROJECT.project_id,
): DraftDocument {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  let docTitle = titleHint?.trim() || "未命名论文草稿";
  const sections: DraftSection[] = [];

  let currentTitle = "正文";
  let currentLevel = 1;
  let buffer: string[] = [];

  const flush = () => {
    const text = buffer.join("\n").trim();
    if (!text) return;
    const idx = sections.length;
    sections.push({
      section_id: `sec_${idx + 1}`,
      title: currentTitle,
      level: currentLevel,
      page_start: idx + 1,
      page_end: idx + 1,
      text,
      order_index: idx,
    });
    buffer = [];
  };

  for (const line of lines) {
    const match = /^(#{1,3})\s+(.+)$/.exec(line.trim());
    if (match) {
      const level = match[1].length;
      const heading = match[2].trim();
      if (level === 1 && sections.length === 0 && buffer.join("").trim() === "") {
        docTitle = titleHint?.trim() || heading;
        continue;
      }
      flush();
      currentTitle = heading;
      currentLevel = level;
    } else {
      buffer.push(line);
    }
  }
  flush();

  if (sections.length === 0) {
    sections.push({
      section_id: "sec_1",
      title: "全文内容",
      level: 1,
      page_start: 1,
      page_end: 1,
      text: content.trim(),
      order_index: 0,
    });
  }

  const now = new Date().toISOString();
  return {
    draft_id: `demo_draft_${Date.now().toString(36)}`,
    project_id: projectId,
    title: docTitle,
    source_path: null,
    format: "markdown",
    raw_text: content,
    sections,
    created_at: now,
    updated_at: now,
  };
}

export const DEMO_DRAFT: DraftDocument = {
  ...parseMarkdownDraftClient(SAMPLE_MARKDOWN, "面向科研写作的自主规划与引用可追溯智能体"),
  draft_id: "demo_draft_thesis_v1",
};

export const DEMO_PAPERS: PaperRecord[] = [
  {
    paper_id: "arxiv:2310.11511",
    title: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
    authors: ["Akari Asai", "Zeqiu Wu", "Yizhong Wang", "Avirup Sil", "Hannaneh Hajishirzi"],
    year: 2023,
    venue: "ICLR 2024",
    abstract:
      "Introduces reflection tokens so a language model adaptively retrieves passages on demand and critiques whether generated claims are supported.",
    url: "https://arxiv.org/abs/2310.11511",
    pdf_url: "https://arxiv.org/pdf/2310.11511",
    citation_count: 1420,
    source_provider: "arxiv",
    local_pdf_path: null,
    ingested: true,
    anchor_count: 14,
  },
  {
    paper_id: "arxiv:2305.14627",
    title: "Enabling Large Language Models to Generate Text with Citations (ALCE)",
    authors: ["Tianyu Gao", "Howard Yen", "Jiatong Yu", "Danqi Chen"],
    year: 2023,
    venue: "EMNLP 2023",
    abstract:
      "Establishes an automated benchmark evaluating fluency, correctness, and citation quality via decoupled Citation Recall and Citation Precision.",
    url: "https://arxiv.org/abs/2305.14627",
    pdf_url: "https://arxiv.org/pdf/2305.14627",
    citation_count: 780,
    source_provider: "openalex",
    local_pdf_path: null,
    ingested: true,
    anchor_count: 11,
  },
  {
    paper_id: "arxiv:2407.12861",
    title: "CiteME: Can Language Models Accurately Cite Scientific Claims?",
    authors: ["Ori Press", "Andreas Hochlehnert", "Ameya Prabhu", "Vishaal Udandarao", "Ofir Press"],
    year: 2024,
    venue: "NeurIPS 2024",
    abstract:
      "Shows that pure embedding search misses indirect scientific citations and demonstrates large gains from following citation graphs.",
    url: "https://arxiv.org/abs/2407.12861",
    pdf_url: "https://arxiv.org/pdf/2407.12861",
    citation_count: 95,
    source_provider: "openalex",
    local_pdf_path: null,
    ingested: true,
    anchor_count: 9,
  },
];

export function searchDemoPapers(query: string): PaperRecord[] {
  const q = query.trim().toLowerCase();
  const extra: PaperRecord = {
    paper_id: "arxiv:2210.03629",
    title: "ReAct: Synergizing Reasoning and Acting in Language Models",
    authors: ["Shunyu Yao", "Jeffrey Zhao", "Dian Yu", "Nan Du", "Izhak Shafran"],
    year: 2022,
    venue: "ICLR 2023",
    abstract:
      "Interleaves chain-of-thought reasoning traces with task-specific tool actions to ground model decisions in external environments.",
    url: "https://arxiv.org/abs/2210.03629",
    pdf_url: "https://arxiv.org/pdf/2210.03629",
    citation_count: 3900,
    source_provider: "semantic_scholar",
    local_pdf_path: null,
    ingested: false,
    anchor_count: 0,
  };
  const pool = [...DEMO_PAPERS, extra];
  if (!q) return pool;
  const matched = pool.filter(
    (p) =>
      p.title.toLowerCase().includes(q) ||
      p.abstract.toLowerCase().includes(q) ||
      p.authors.some((a) => a.toLowerCase().includes(q)),
  );
  return matched.length > 0 ? matched : [extra];
}

export function mergeDraftWithEdits(
  draft: DraftDocument,
  acceptedEdits: Record<string, RewriteEdit>,
): string {
  const parts: string[] = [`# ${draft.title}`];
  for (const sec of draft.sections) {
    const headingPrefix = "#".repeat(Math.min(Math.max(sec.level || 2, 2), 3));
    const accepted = acceptedEdits[sec.title];
    const body = accepted
      ? sec.text.includes(accepted.original_excerpt)
        ? sec.text.replace(accepted.original_excerpt, accepted.rewritten_text)
        : `${sec.text}\n\n${accepted.rewritten_text}`
      : sec.text;
    parts.push(`${headingPrefix} ${sec.title}\n\n${body}`);
  }
  return parts.join("\n\n") + "\n";
}

function pdfEscapeAscii(text: string): string {
  return text
    .replace(/[^\x20-\x7E]/g, " ")
    .replace(/\\/g, "\\\\")
    .replace(/\(/g, "\\(")
    .replace(/\)/g, "\\)");
}

function wrapAsciiLine(text: string, width = 76): string[] {
  const clean = text.replace(/[^\x20-\x7E]/g, " ").replace(/\s+/g, " ").trim();
  if (!clean) return [];
  const words = clean.split(" ");
  const lines: string[] = [];
  let current = "";
  for (const word of words) {
    if (!current) {
      current = word;
    } else if (current.length + 1 + word.length <= width) {
      current += ` ${word}`;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);
  return lines;
}

/** Generate a tiny valid multi-page PDF Blob URL for offline Demo Mode preview. */
export function createDemoPdfBlobUrl(
  title: string,
  subtitle: string,
  bodyText: string,
  highlightPage = 1,
): string {
  const pageLines = [
    ["AJISAI DEMO PDF PREVIEW (Connect local backend for real PDF files)", ""],
    ...wrapAsciiLine(title, 62).map((l) => [l, "title"]),
    [subtitle, "meta"],
    ["", ""],
    ...wrapAsciiLine(bodyText, 76).map((l) => [l, "body"]),
  ];

  const makeStream = (pageNum: number) => {
    const cmds = ["BT", "/F1 10 Tf", "50 755 Td"];
    if (pageNum === 1) {
      cmds.push(`(Page 1 — ${pdfEscapeAscii(subtitle)}) Tj`);
      let y = 720;
      for (const [line, kind] of pageLines) {
        if (y < 70) break;
        const size = kind === "title" ? 14 : kind === "meta" ? 10 : 10.5;
        cmds.push("ET", "BT", `/F1 ${size} Tf`, `50 ${y} Td`, `(${pdfEscapeAscii(line)}) Tj`);
        y -= kind === "title" ? 20 : 16;
      }
    } else {
      cmds.push(`(Page ${pageNum} — Demo Continuation / Citation Anchor View) Tj`);
      cmds.push("ET", "BT", "/F1 10.5 Tf", "50 715 Td");
      cmds.push(`(${pdfEscapeAscii(title)}) Tj`);
      cmds.push("0 -24 Td");
      cmds.push(
        "(In live mode, Ajisai streams the actual local PDF from FastAPI and jumps directly) Tj",
      );
      cmds.push("0 -16 Td");
      cmds.push(`(to the exact cited page via #page=${highlightPage}.) Tj`);
    }
    cmds.push("ET");
    return cmds.join("\n");
  };

  const s1 = makeStream(1);
  const s2 = makeStream(2);

  const objects = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
    `4 0 obj\n<< /Length ${s1.length} >>\nstream\n${s1}\nendstream\nendobj\n`,
    "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    "6 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 7 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
    `7 0 obj\n<< /Length ${s2.length} >>\nstream\n${s2}\nendstream\nendobj\n`,
  ];

  let pdf = "%PDF-1.4\n";
  const offsets: number[] = [0];
  for (const obj of objects) {
    offsets.push(pdf.length);
    pdf += obj;
  }
  const xrefStart = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i <= objects.length; i += 1) {
    pdf += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`;

  const blob = new Blob([pdf], { type: "application/pdf" });
  return URL.createObjectURL(blob);
}

const DEMO_CITATIONS: ResolvedCitation[] = [
  {
    source_id: "ajisai:paper:self_rag:p3:c0004:9f1a2b3c",
    doc_id: "arxiv:2310.11511",
    doc_title: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
    section_path: "3. Method & Reflection Tokens",
    page_start: 3,
    page_end: 4,
    bbox: [46, 118, 560, 206],
    excerpt:
      "Self-RAG introduces reflection tokens to adaptively decide when retrieval is needed and to critique whether generated claims are fully supported by retrieved passages.",
    verified: true,
    formatted: "[Self-RAG, §3. Method & Reflection Tokens, pp.3-4]",
  },
  {
    source_id: "ajisai:paper:alce:p2:c0002:4d8e7c10",
    doc_id: "arxiv:2305.14627",
    doc_title: "Enabling Large Language Models to Generate Text with Citations (ALCE)",
    section_path: "2. Citation Quality Evaluation",
    page_start: 2,
    page_end: 3,
    bbox: [46, 118, 560, 206],
    excerpt:
      "Citation quality should be evaluated along two decoupled axes: citation recall (whether claims are supported) and citation precision (whether cited sources are actually needed).",
    verified: true,
    formatted: "[ALCE, §2. Citation Quality Evaluation, pp.2-3]",
  },
  {
    source_id: "ajisai:paper:citeme:p5:c0008:a21b90fe",
    doc_id: "arxiv:2407.12861",
    doc_title: "CiteME: Can Language Models Accurately Cite Scientific Claims?",
    section_path: "4. Reference Traversal Analysis",
    page_start: 5,
    page_end: 5,
    bbox: [46, 118, 560, 206],
    excerpt:
      "Pure lexical or embedding lookup often misses foundational works referenced indirectly; following citation graphs substantially recovers hard attribution cases.",
    verified: true,
    formatted: "[CiteME, §4. Reference Traversal Analysis, p.5]",
  },
];

export function buildDemoRunResult(
  runId: string,
  task: string,
  draft: DraftDocument | null,
  actions: WorkflowAction[],
  targetSection: string | null,
): ResearchRunResult {
  const focusSection =
    targetSection ||
    draft?.sections.find((s) => s.title.includes("相关工作") || /related/i.test(s.title))?.title ||
    draft?.sections[1]?.title ||
    draft?.sections[0]?.title ||
    "2. 相关工作";

  const focusText =
    draft?.sections.find((s) => s.title === focusSection)?.text ??
    "近期研究开始引入智能体工具调用与迭代式检索（如 Self-RAG、ReAct 等），但多数工作仍缺少对用户本地草稿章节的结构化对齐，以及严格可核验的页码级引用锚点。";

  const originalExcerpt =
    focusText.split("\n\n").slice(-1)[0]?.trim() || focusText.slice(0, 140);

  const now = new Date().toISOString();
  return {
    run_id: runId,
    project_id: DEMO_PROJECT.project_id,
    draft_id: draft?.draft_id ?? null,
    task,
    actions,
    status: "completed",
    plan: {
      objective: `针对「${focusSection}」检索反射式检索与引用核验文献，定位论证缺口并生成可溯源改写建议`,
      draft_gaps_hypothesized: [
        "缺少对引用质量评估指标（Citation Recall / Precision）的明确界定",
        "未量化说明“引文图回溯”相比纯向量检索在难例溯源上的优势",
        "草稿章节与外部文献对比维度尚不够结构化",
      ],
      subtasks: [
        {
          subtask_id: "st_1",
          goal: "检索自适应检索与自我反思相关工作（Self-RAG / ReAct）",
          queries: ["Self-RAG reflection tokens adaptive retrieval"],
          target_dimension: "method",
          status: "done",
        },
        {
          subtask_id: "st_2",
          goal: "补齐学术引用核验评测标准（ALCE / CiteME）",
          queries: ["ALCE citation recall precision LLM", "CiteME scientific citation traversal"],
          target_dimension: "evaluation",
          status: "done",
        },
      ],
      search_queries: [
        "Self-RAG reflection tokens adaptive retrieval",
        "ALCE citation recall precision LLM",
        "CiteME scientific citation traversal",
      ],
      stop_criteria: "至少入库 3 篇核心文献且所有引用通过本地锚点核验。",
      revision: 2,
    },
    papers_used: DEMO_CITATIONS.map((c) => c.doc_id),
    rewrite: actions.includes("rewrite")
      ? {
          summary: `针对「${focusSection}」生成了 2 处段级有据改写建议，补强了评测标准与引文回溯动机。`,
          edits: [
            {
              target_section: focusSection,
              original_excerpt: originalExcerpt,
              rewritten_text:
                "近期研究开始引入反思式按需检索与引用核验机制。例如，Self-RAG 通过反思标记动态判断是否触发检索并检验生成声明的支持度 [Self-RAG, §3. Method & Reflection Tokens, pp.3-4]；ALCE 将引用质量显式解耦为 Citation Recall 与 Citation Precision 两个可量化维度 [ALCE, §2. Citation Quality Evaluation, pp.2-3]。然而，上述方法在面对间接引用难例时仍缺乏引文网络回溯能力 [CiteME, §4. Reference Traversal Analysis, p.5]，也尚未与用户本地论文草稿的章节锚点建立确定性映射。",
              rationale:
                "将泛化的“近期研究”替换为具体代表工作与章节级锚点，明确指出本文聚焦的“引文回溯 + 草稿章节对齐”研究空白。",
              citation_ids: DEMO_CITATIONS.map((c) => c.source_id),
              citations: DEMO_CITATIONS,
            },
            {
              target_section: draft?.sections[0]?.title || "1. 引言",
              original_excerpt:
                "面对跨章节对比与证据不足问题时缺乏自主重规划能力，且生成的学术引用容易出现幻觉或章节错位。",
              rewritten_text:
                "面对跨章节对比与证据不足问题时缺乏自主重规划能力；同时，单纯依赖语义相似度的检索难以为学术主张提供高召回、高精度的可核验引用（Citation Recall / Precision），易产生归因幻觉与章节错位 [ALCE, §2. Citation Quality Evaluation, pp.2-3]。",
              rationale:
                "在引言阶段提前对齐 ALCE 的双维度引用评价术语，使全文问题定义与后续实验指标首尾呼应。",
              citation_ids: [DEMO_CITATIONS[1].source_id],
              citations: [DEMO_CITATIONS[1]],
            },
          ],
          markdown: "",
        }
      : null,
    augment: actions.includes("augment")
      ? {
          summary: "识别出 2 处高价值论据缺口，建议补充引用评测基准与引文图回溯依据。",
          suggestions: [
            {
              target_section: focusSection,
              gap_description: "缺少引用质量双维度指标（Recall / Precision）的文献定义支撑。",
              suggested_addition:
                "建议在相关工作末尾增加一段引用核验评测小节，引入 ALCE 对 Citation Recall 与 Citation Precision 的区分，解释为什么本文同时报告锚点核验率与 ALCE P/R。",
              recommended_papers: [
                "ALCE: Enabling Large Language Models to Generate Text with Citations (2023)",
              ],
              citation_ids: [DEMO_CITATIONS[1].source_id],
              citations: [DEMO_CITATIONS[1]],
            },
            {
              target_section: draft?.sections[2]?.title || "3. 方法设计",
              gap_description: "未说明触发 OpenAlex referenced_works 引文回溯的理论与实证动机。",
              suggested_addition:
                "可在 Replan 策略说明后补充 CiteME 的实证结论：纯词法/向量检索容易漏掉间接引用的奠基性论文，而沿引文图回溯能够显著找回困难归因样本。",
              recommended_papers: [
                "CiteME: Can Language Models Accurately Cite Scientific Claims? (2024)",
              ],
              citation_ids: [DEMO_CITATIONS[2].source_id],
              citations: [DEMO_CITATIONS[2]],
            },
          ],
          markdown: "",
        }
      : null,
    compare: actions.includes("compare")
      ? {
          summary: "已将当前论文草稿与 3 篇核心参考文献在问题、方法、指标与局限性 4 个维度对齐。",
          rows: [
            {
              doc_id: draft?.draft_id ?? "user_draft",
              title: draft?.title || "我的论文草稿",
              is_user_draft: true,
              research_problem: "本地草稿驱动的自主文献补充、对比与有据改写",
              method: "四态证据循环 + OpenAlex 引文回溯 + PowerContext 作用域记忆 + 本地锚点索引",
              metrics_and_results: "QASPER R@1 70.8% / R@5 91.7%，章节定位 100%，锚点核验率 100%",
              innovations: "打通草稿章节对齐、引文图重规划与页码级确定性溯源",
              limitations: "小样本验证阶段，跨模型评委与长周期记忆对照待扩充",
              citation_ids: [],
              citations: [],
            },
            {
              doc_id: DEMO_CITATIONS[0].doc_id,
              title: "Self-RAG (2023)",
              is_user_draft: false,
              research_problem: "通用知识问答中的按需检索与事实自检",
              method: "微调生成模型输出 Reflection Tokens 控制检索与支持度批评",
              metrics_and_results: "开放域 QA 与长文本生成事实性显著提升",
              innovations: "端到端内化检索决策与自我反思机制",
              limitations: "需特定训练数据，面向本地论文草稿无章节锚点与引文回溯",
              citation_ids: [DEMO_CITATIONS[0].source_id],
              citations: [DEMO_CITATIONS[0]],
            },
            {
              doc_id: DEMO_CITATIONS[1].doc_id,
              title: "ALCE (2023)",
              is_user_draft: false,
              research_problem: "长文本生成中的引用质量可量化评测",
              method: "构建多数据集基准并解耦 Citation Recall / Precision",
              metrics_and_results: "揭示主流模型在多源综合时引用召回率不足",
              innovations: "奠定带引用生成任务的双轴评价标准",
              limitations: "聚焦静态评测，不提供自主重规划或草稿改写工作流",
              citation_ids: [DEMO_CITATIONS[1].source_id],
              citations: [DEMO_CITATIONS[1]],
            },
            {
              doc_id: DEMO_CITATIONS[2].doc_id,
              title: "CiteME (2024)",
              is_user_draft: false,
              research_problem: "科研声明的精确引用归因与文献定位",
              method: "构造真实科研论文引用填空评测并分析检索失败模式",
              metrics_and_results: "显示仅靠向量检索在间接引用上存在明显召回缺口",
              innovations: "验证引文图遍历在科研归因任务中的关键增益",
              limitations: "面向单一引用定位，未集成写作改写闭环",
              citation_ids: [DEMO_CITATIONS[2].source_id],
              citations: [DEMO_CITATIONS[2]],
            },
          ],
          key_differences_vs_draft: [
            "相比 Self-RAG：Ajisai 无需微调基座模型，通过显式四态状态机兼容任意 OpenAI-Compatible 或本地端点。",
            "相比 ALCE：Ajisai 复用其 Citation Recall / Precision 评估思想，但进一步将其闭环为可落地的写作改写与补充流程。",
            "相比 CiteME：Ajisai 将引文图回溯转化为 Replan 动作（trace_references），在证据不足时自动触发补救。",
          ],
          markdown: "",
        }
      : null,
    citations: DEMO_CITATIONS,
    metrics: {
      total_tool_calls: 6,
      successful_tool_calls: 6,
      failed_tool_calls: 0,
      tool_accuracy: 1.0,
      replan_count: 1,
      papers_found: 9,
      papers_ingested: 3,
      total_citations: 3,
      verified_citations: 3,
      traceability_rate: 1.0,
      memory_backend: "demo",
      duration_ms: 4200,
    },
    error: null,
    created_at: now,
    completed_at: now,
  };
}

export async function runDemoResearch(
  task: string,
  draft: DraftDocument | null,
  actions: WorkflowAction[],
  targetSection: string | null,
  onEvent: (event: TraceEvent) => void,
  isCancelled: () => boolean,
): Promise<ResearchRunResult | null> {
  const runId = `demo_run_${Date.now().toString(36)}`;
  const focus = targetSection || draft?.sections[1]?.title || "2. 相关工作";
  const result = buildDemoRunResult(runId, task, draft, actions, targetSection);

  const script: Array<{ delay: number; type: TraceEvent["event_type"]; payload: Record<string, unknown> }> = [
    {
      delay: 180,
      type: "run_started",
      payload: { task, actions, target_section: focus },
    },
    {
      delay: 520,
      type: "plan_created",
      payload: {
        objective: result.plan?.objective,
        draft_gaps_hypothesized: result.plan?.draft_gaps_hypothesized,
        subtasks: result.plan?.subtasks,
        search_queries: result.plan?.search_queries,
      },
    },
    {
      delay: 480,
      type: "tool_called",
      payload: {
        tool: "search_papers",
        arguments: { query: "Self-RAG reflection tokens adaptive retrieval" },
      },
    },
    {
      delay: 460,
      type: "tool_succeeded",
      payload: { tool: "search_papers", summary: { count: 6 } },
    },
    {
      delay: 360,
      type: "paper_ingested",
      payload: { title: "Self-RAG (2023)", anchor_count: 14 },
    },
    {
      delay: 360,
      type: "paper_ingested",
      payload: { title: "ALCE (2023)", anchor_count: 11 },
    },
    {
      delay: 500,
      type: "evaluation_completed",
      payload: {
        round: 1,
        sufficient: false,
        status: "coverage_gap",
        coverage_score: 0.62,
        missing_aspects: ["间接引用难例与引文图回溯实证依据"],
        reasoning: "已覆盖反射式检索与引用质量评测，但缺少支撑 OpenAlex 引文回溯策略的核心证据。",
      },
    },
    {
      delay: 450,
      type: "replan_triggered",
      payload: {
        round: 1,
        action: "trace_references",
        missing_aspects: ["引文图回溯实证依据"],
        rewritten_queries: ["CiteME scientific citation traversal"],
      },
    },
    {
      delay: 440,
      type: "paper_ingested",
      payload: { title: "CiteME (2024)", anchor_count: 9 },
    },
    {
      delay: 420,
      type: "evaluation_completed",
      payload: {
        round: 2,
        sufficient: true,
        status: "sufficient",
        coverage_score: 0.94,
        reasoning: "3 篇核心文献均已解析并建立章节级锚点，覆盖方法、指标与引文回溯动机。",
      },
    },
    {
      delay: 340,
      type: "workflow_completed",
      payload: {
        action: "rewrite",
        edit_count: result.rewrite?.edits.length ?? 0,
      },
    },
    {
      delay: 240,
      type: "run_completed",
      payload: { metrics: result.metrics },
    },
  ];

  let seq = 0;
  for (const step of script) {
    await new Promise((r) => window.setTimeout(r, step.delay));
    if (isCancelled()) return null;
    seq += 1;
    onEvent({
      event_id: `${runId}_evt_${seq}`,
      run_id: runId,
      project_id: DEMO_PROJECT.project_id,
      seq,
      event_type: step.type,
      timestamp: new Date().toISOString(),
      payload: step.payload,
    });
  }

  return result;
}
