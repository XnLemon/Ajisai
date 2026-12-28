# Ajisai Repository Guidelines

## 1. Repository & Module Organization
- Keep `src/ajisai/` grouped by clear domain boundaries; do not scatter top-level modules or duplicate constants/prompts across layers:
  - `config.py` / `models/`: runtime settings and shared Pydantic domain/run schemas.
  - `providers/`: pluggable LLM & Embedding adapters (`openai` default + optional `local`).
  - `ingestion/`: document parsing (PDF / Markdown / text) and stable `SourceAnchor` creation.
  - `memory/`: PowerContext independent-process bridge + lightweight local SQLite anchor/trace index.
  - `tools/`: academic search clients (arXiv / OpenAlex / S2) and controlled tool registry.
  - `agent/` & `workflows/`: planning/evaluation/replan state machine and paper workflows (`augment`, `compare`, `rewrite`).
  - `prompts/` & `locales/`: model-facing instructions/builders vs. user-facing bilingual catalogs (`docs/text-resources.md`).
  - `api/`, `service.py`, `cli.py`: application facade and REST+SSE / CLI entrypoints.
- Future additions follow the same boundaries: `eval/` for thesis experiments, `app/` for Tauri Desktop & Android client. Do not over-abstract one-off scripts.
- All repo diagrams, architecture figures, and benchmark plots use the workspace skill `.agents/skills/ajisai-figures/SKILL.md` ("Hydrangea Ink" SVG + 300-DPI PNG).

## 2. Testing Policy
Write **only** high-signal tests in two categories:
1. **Behavior & E2E Acceptance tests**: verify user-visible workflows, HTTP/CLI contracts, citation grounding, and end-to-end outcomes that survive internal refactoring.
2. **Regression tests**: lock down real bugs and fragile boundaries we actually hit (e.g. cross-language recall, off-topic high-citation ranking hijack, back-matter outranking core sections, PowerContext fail-open, synchronous full-PDF flush stalling).

**Avoid low-value ("AI noise") tests:**
- Do not assert internal implementation details (private helpers, exact internal prompt wording, arbitrary buffer/batch mechanics, or rigid mock call counts).
- Do not fabricate artificial error branches for errors already handled uniformly at a boundary.
- Do not write tests for trivial one-off scripts or thin glue code just to inflate coverage.

## 3. Test Layout
Mirror active core modules plus an acceptance layer under `tests/` (only create directories for modules that actually own behavior/regression tests):
- `tests/acceptance/`: end-to-end API / workflow acceptance tests.
- `tests/ingestion/`: document parsing and anchor provenance behavior.
- `tests/memory/`: PowerContext integration, fail-open, recall, and ranking regressions.
- `tests/tools/`: federated search deduplication/RRF regressions and controlled tools.
- `tests/agent/`: 4-state evidence-driven loop, reference tracing, and strict-mode regressions.
- `tests/providers/`: OpenAI-compatible transport and provider boundary regressions.
- `tests/text/`: locale catalog contracts, prompt injection safety, and CLI presentation behavior.
- `tests/eval/`: 3-way evaluation harness and Hydrangea Ink chart rendering behavior.
- `tests/fakes.py`: shared offline test doubles.

## 4. Verification Commands
```sh
uv run --extra dev ruff check src tests eval
uv run --extra dev pytest -q
```
