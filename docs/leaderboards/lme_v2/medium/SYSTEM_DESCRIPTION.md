# KerneLLM v0.3.0 for LongMemEval-V2 (Medium tier)

## System overview
KerneLLM (`kernellm==0.3.0`, Apache-2.0) is a zero-compaction virtual memory architecture for long-horizon agents. It replaces write-time LLM summarization ($0 write-time LLM cost) with an append-only SQLite WAL, FTS5, and dense vector Disk paired with a System-1 Decision-Model MMU (`google/gemini-decision-2` via OpenRouter `/api/v1/decisions`) and an optional System-2 multimodal verifier that pages in verbatim records from Disk using one tool (`recall_events`).

## Write path (`insert`) and per-question isolation
Each trajectory is compacted deterministically, split into immutable verbatim chunks, and stored in SQLite (`KernelStore`) with FTS5 and `openai/text-embedding-3-small` embeddings. In the Medium tier (387 to 500 trajectories, 60M to 115M raw tokens per query across 433 distinct haystacks), every `query()` restricts Level-1 Page Directory scoring, dense cosine search, FTS5 search, and Level-2 scoring to the question's inserted `allowed_run_ids`.

## Read path (`query`)
1. **`deep_mm` (50.11% at 7.08s).** Pure System-1 multimodal MMU with parallel Level-1 directory and dense retrieval, hybrid candidate generation, and parallel Level-2 text and screenshot Decision Model scoring (56K verbatim L1 budget).
2. **`sys2_mm` (72.06% at 23.73s).** Starts from `deep_mm`'s verbatim L1 and verified screenshots, then runs a bounded 3-step `google/gemini-3.8-flash` verifier with one Disk tool (`recall_events`) to fetch adjacent verbatim chunks and action logs, check false premises, and prepend a verified evidence brief above the full verbatim L1 records.

## Self-reported LongMemEval-V2 Medium results (N=451, `Qwen/Qwen3.5-9B` + `GPT-5.2` judge)

| Operating point | Web (N=240) | Enterprise (N=211) | Combined (N=451) | Avg latency | Single-OP LAFS gain |
|---|---:|---:|---:|---:|---:|
| `deep_mm` (System-1) | 50.42% | 49.76% | 50.11% | 7.08s | +1.027 |
| `sys2_mm` (System-2) | 74.58% | 69.19% | 72.06% | 23.73s | +5.351 |
| Combined 2-OP frontier | none | none | 50.11% to 72.06% | 7.08s to 23.73s | +6.312 (LAFS 57.386 vs ref 51.074) |

On Medium, `sys2_mm` (72.06% at 23.73s) beats both `AgentRunbook-R` (57.0% at 25.8s) and `AgentRunbook-C` (70.1% at 139.9s; +1.96 pp higher accuracy at 5.9x lower latency) with a 1.33 pp drop from Small (73.39%) across a 5x larger haystack. Codebase: `kernellm==0.3.0` (Apache-2.0, commit `3bbdfb8636`) and `memory_modules/kernellm_adapter.py`. Evaluated with unmodified `evaluation/harness.py`, `qwen/qwen3.5-9b` (`temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `max_completion_tokens = 20000`), and `openai/gpt-5.2` (`reasoning_effort = medium`).
