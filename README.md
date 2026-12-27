# KerneLLM

A zero-compaction virtual memory and tool-linking runtime for long-horizon AI agents, backed by an append-only SQLite WAL (+ FTS5 BM25) event log and non-autoregressive Decision Model paging.

## Design

Most long-horizon agent harnesses compress history with rolling LLM summaries ("compaction") or vector-only RAG. Rolling summaries accumulate drift across steps and incur write-time LLM cost; lexical and vector search often miss implicit multi-session dependencies.

KerneLLM enforces two invariants:

1. **No LLM-generated memory summaries.** User messages, assistant turns, and tool outputs are written verbatim to an append-only SQLite WAL log (`$0.00` write-time LLM summarization cost). Every entry placed in the active context window (L1 Cache) is either exact stored text (`VERBATIM`) or a deterministic handle (`POINTER`).
2. **Read-time paging with deterministic cold-Disk fallback.** A non-autoregressive Decision Model (e.g., `google/gemini-decision-2`, `subquadratic/subq-snap-1.3`, `typesafe/jev-1.16`, or open-weight `baseten/groundhog-1`) scores a session directory (prefiltered by SQLite FTS5 + persistent session/chunk embeddings once the log scales) and selects verbatim/pointer entries for L1. The reader can always fault in missed records via `recall_events` and `search_memory_disk`.

Inside a single long run, `IntraRunContextManager` applies the same mechanism: when working context crosses a threshold, older turns flush verbatim to SQLite Disk and L1 refreshes, while a deterministic call ledger tracks completed user tool calls to avoid duplicate side effects.

```text
SQLite WAL Disk (append-only verbatim events + FTS5 BM25 + run/chunk embeddings)
  │
  ▼
Level-1 Directory  (Decision Model; Dense + FTS5 shortlist at scale)
  │
  ▼
Level-2 L1 Packer  (VERBATIM events + deterministic POINTER handles)
  │
  ▼
Level-3 Reader     (answers from L1; calls recall_events / search_memory_disk on miss)
```

## Quickstart

```bash
export OPENROUTER_API_KEY="sk-or-..."

# Install and run offline verification (no API keys required)
uv sync --extra dev
uv run pytest -q

# Interactive CLI with hybrid scaling and intra-run checkpoints
uv run kernellm chat --hybrid-embed
```

Python runtime usage:

```python
from kernellm import CognitiveMMU, KernelRuntime, KernelStore, MMUConfig, RuntimeConfig
from kernellm.decisions import OpenRouterDecisionsProvider

with KernelStore("agent_memory.sqlite") as store:
    mmu = CognitiveMMU(
        store=store,
        provider=OpenRouterDecisionsProvider(model="google/gemini-decision-2"),
        config=MMUConfig(),
    )
    with KernelRuntime(
        mmu=mmu,
        config=RuntimeConfig(reader_model="openai/gpt-5.6-luna", max_working_tokens=24_000),
    ) as rt:
        result = rt.execute_run("Summarize our active constraints from prior sessions.")
        print(result.response_text)
```

## Official Benchmarking (`v0.3.0`)

Benchmark harnesses under `benchmarks/` enforce:

- Clean git tree provenance (`git_dirty: false` required by default; `--allow-dirty` is opt-in for local development only).
- Full SHA-256 hashing of datasets, official evaluator scripts, and reader system prompts.
- Strict resume validation across all config, model, prompt, dataset, and provenance fields.
- Shared domain-agnostic reader prompts (`GENERIC_MEMORY_READER_SYSTEM` / `GENERIC_FULLCTX_SYSTEM`) and equal L1 token budgets (`MMUConfig().l1_budget_tokens`) across paired arms.
- Automatic retry on empty reader responses; persistent empty responses are recorded as errors (`empty_error: true`) and never sent to the LLM judge.

```bash
uv sync --extra benchmarks --extra dev

# Available official benchmark harnesses
uv run python -m benchmarks.beam_official --help
uv run python -m benchmarks.locomo_official --help
uv run python -m benchmarks.longmemeval_official --help
uv run python -m benchmarks.chunk_dense_rerank_lme --help
uv run python -m benchmarks.memory_agent_bench --help
uv run python -m benchmarks.memory_arena_official --help
uv run python -m benchmarks.runtime_live_bench --help

# Verify committed benchmark result artifacts (once official v0.3.0 runs are recorded)
uv run python scripts/verify_results.py
```

Official `v0.3.0` benchmark tables will be published after executing the locked-commit runs against this codebase without modifying `src/` or `benchmarks/`.

## License

Apache-2.0. See [LICENSE](LICENSE).
