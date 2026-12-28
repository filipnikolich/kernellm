# KerneLLM v0.3.0 for LongMemEval-V2 (Small tier)

## System overview
KerneLLM (`kernellm==0.3.0`, Apache-2.0) is a zero-compaction virtual memory architecture for long-horizon agents. It replaces write-time LLM summarization ($0 write-time LLM cost) with an append-only SQLite WAL, FTS5, and dense vector Disk paired with a System-1 Decision-Model MMU (`google/gemini-decision-2` via OpenRouter `/api/v1/decisions`) and an optional System-2 multimodal verifier that pages in verbatim records from Disk using one tool (`recall_events`).

## Write path (`insert`)
Each trajectory is compacted deterministically (dropping empty ARIA structural wrappers while keeping interactive controls, URLs, titles, actions, errors, and state text), split into immutable verbatim chunks, and stored in SQLite (`KernelStore`) with FTS5 indexing and `openai/text-embedding-3-small` embeddings. Existing trajectory screenshot paths are indexed alongside each chunk's `event_id` and `run_id`.

## Read path (`query`)
1. **`deep_parallel` (55.88% at 3.24s).** Runs Level-1 Page Directory scoring (`google/gemini-decision-2`, multimodal when `query_image` is present) in parallel with dense cosine retrieval, combines quoted FTS5, dense, run-scoped FTS5, and global FTS5 candidates, and runs Level-2 text Decision Model scoring (`CognitiveMMU.assemble_l1`, 56K L1 budget) in parallel with multimodal screenshot selection and premise verification (up to 7 PNGs).
2. **`deep_mm` (57.21% at 4.21s).** Uses the same System-1 multimodal MMU with an expanded candidate pool (84 L2 candidates, 12 candidate screenshots, 7 returned PNGs, 56K verbatim L1 budget).
3. **`sys2_mm` (73.39% at 20.72s).** Starts from `deep_mm`'s verbatim L1 and verified screenshots, then runs a bounded 3-step `google/gemini-3.8-flash` verifier with one Disk tool (`recall_events`) to fetch adjacent verbatim chunks and action logs, check false premises, and prepend a verified evidence brief above the full verbatim L1 records without truncation.

## Self-reported LongMemEval-V2 Small results (N=451, `Qwen/Qwen3.5-9B` + `GPT-5.2` judge)

| Operating point | Web (N=240) | Enterprise (N=211) | Combined (N=451) | Avg latency | Single-OP LAFS gain |
|---|---:|---:|---:|---:|---:|
| `deep_parallel` | 58.33% | 53.08% | 55.88% | 3.24s | +1.948 |
| `deep_mm` | 59.17% | 54.98% | 57.21% | 4.21s | +2.173 |
| `sys2_mm` | 74.17% | 72.51% | 73.39% | 20.72s | +4.992 |
| Combined 3-OP frontier | none | none | 55.88% to 73.39% | 3.24s to 20.72s | +7.100 (LAFS 62.865 vs ref 55.765) |

Codebase: `kernellm==0.3.0` (Apache-2.0, commit `3bbdfb8636`) and `memory_modules/kernellm_adapter.py`. Evaluated with unmodified `evaluation/harness.py`, `qwen/qwen3.5-9b` (`temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `max_completion_tokens = 20000`), and `openai/gpt-5.2` (`reasoning_effort = medium`).
