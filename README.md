# KerneLLM

KerneLLM is a zero-compaction virtual memory and tool-linking runtime for long-horizon AI agents. It stores history verbatim in an append-only SQLite WAL and FTS5 log and pages records into active context with a non-autoregressive Decision Model.

## Design

Most long-horizon agent frameworks compress history with rolling LLM summaries or vector-only RAG. Rolling summaries accumulate drift across turns and add write-time LLM cost. Lexical and vector search often miss multi-session dependencies.

KerneLLM enforces two invariants.

1. **No LLM-generated memory summaries.** The runtime writes user messages, assistant turns, and tool outputs verbatim to an append-only SQLite WAL log with $0.00 write-time LLM summarization cost. Every item placed in the active context window (L1 Cache) is either exact stored text (`VERBATIM`) or a deterministic handle (`POINTER`).
2. **Read-time paging with cold-Disk fallback.** At query time, a non-autoregressive Decision Model (`liquid/d1.3-ultra`, `google/gemini-decision-2`, `perplexity/pplx-decider-v1.3:free`, `typesafe/jev-1.16`, `subquadratic/subq-snap-1.3`, or open-weight `baseten/groundhog-1`) scores a session directory prefiltered by SQLite FTS5 and persistent run or chunk embeddings, then packs verbatim and pointer entries into L1. The reader can fault in omitted records through `recall_events` and `search_memory_disk`.

Within a single long run, `IntraRunContextManager` applies the same mechanism. When working context crosses a threshold, it flushes older turns verbatim to SQLite Disk and refreshes L1. A deterministic call ledger tracks completed user tool calls to avoid duplicate side effects.

```text
SQLite WAL Disk (append-only verbatim events + FTS5 BM25 + run/chunk embeddings)
  |
  v
Level-1 Directory  (Decision Model; Dense + FTS5 shortlist at scale)
  |
  v
Level-2 L1 Packer  (VERBATIM events + deterministic POINTER handles)
  |
  v
Level-3 Reader     (answers from L1; calls recall_events / search_memory_disk on miss)
```

## When to use it

- Use KerneLLM once conversation or agent history passes roughly 100K tokens. Below roughly 25K tokens (such as LoCoMo), raw full-context is simpler and cheaper than paying for Decision Model scanning.
- Use it when verbatim fidelity matters and write-time LLM summarization cost ($0.00 here) or summary drift is unacceptable, including multi-session updates and multimodal agent trajectories.
- In v0.4.0, `KernelRuntime` includes per-run `recall_events` and `search_memory_disk` deduplication, a consecutive-thrash loop guard, cache-coherent active-buffer search, and IDF-weighted snippet ranking (raising the 3-model live stress test from 18/30 fields in v0.3.0 to 29/30 fields in v0.4.0, vs 30/30 for rolling compaction).

## Benchmark summary (v0.3.0 memory suites and v0.4.0 live runtime)

All 80 core memory benchmark files were self-run against the locked `v0.3.0` commit (`3bbdfb8636`, `git_dirty: false`) with zero post-tag edits to `src/` or `benchmarks/` on `v0.3.0`. The 3 updated live `KernelRuntime` runs were self-run against `v0.4.0` (`12488a71df`, `git_dirty: false`). All 83 committed artifact files under [`results/official/`](results/README.md) (53 JSON result and metadata files across 50 arms, 15 `.hyp.jsonl` files, and 15 `.eval-results-gpt-4o` judge logs) pass `uv run python scripts/verify_results.py` (`complete=True`, `empty=0`, `failed=0`). SHA-256 manifests live in [`results/SHA256SUMS.txt`](results/SHA256SUMS.txt) and [`docs/leaderboards/lme_v2/SHA256SUMS.txt`](docs/leaderboards/lme_v2/SHA256SUMS.txt).

KerneLLM sits on the [LongMemEval-V2](https://xiaowu0162.github.io/longmemeval-v2/) accuracy-latency Pareto frontier (self-reported, +7.10 Small and +6.31 Medium LAFS gain, +3.46 marginal gain over all published Small entries) and on the cost-Pareto frontier against our controlled baselines on [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) and [BEAM-10M](https://huggingface.co/datasets/Mohammadta/BEAM-10M). Full tables, Holm-Bonferroni adjusted p-values, Wilson 95% confidence intervals, external references, and failure modes are in [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).

![LongMemEval-V2 Small and Medium Pareto Frontiers](docs/assets/fig1_lme_v2_frontier.png)

![LongMemEval-S Controlled Decision Model Arena and Published References](docs/assets/fig2_lme_s_leaderboard.png)

![BEAM-10M Controlled Ablation and Cross-Reader Context](docs/assets/fig3_beam10m_leaderboard.png)

| Benchmark suite | KerneLLM result | Controlled comparison and external context |
|---|---|---|
| [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) Decision Arena (N=500, `gpt-6-luna`, v0.3.0) | 92.80% at $1.34 (`d1.3-ultra`), 91.40% at $0.29 (`pplx-decider:free`) | Top 3 of 6 Decision Models beat `Chunk-Dense + BGE-Reranker` (88.20%, $1.66) and `FTS5` (86.60%) after Holm-Bonferroni correction (`p_adj <= 0.036`). `d1.3-ultra` matches `Full-Context` (92.80%, $7.47) at 5.6x lower cost; `pplx-decider:free` reaches 91.40% at 26x lower cost. |
| [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) stronger reader (N=500, `Claude Opus 5.6`, v0.3.0) | 98.20% (491/500, 50.4x L1 compression; no Opus Full-Context control) | Uncontrolled published references with different readers: [ContextStream](https://contextstream.io/benchmarks) reports 96.8% (and lists `agentmemory` 96.2%, `Mastra` 94.87%, `Mem0` 94.4%, `supermemory` 94.0%); [LongMemOS](https://longmemos.com/) reports 95.40%. |
| [BEAM-10M](https://huggingface.co/datasets/Mohammadta/BEAM-10M) (N=200, 115.9M raw tokens, `Gemini-3.8-Flash`, v0.3.0) | 73.18% (1,111x unique / 299x billed compression, $5.31) | Beats `fts5_verbatim` (64.22%, exact 10-conv permutation `p = 0.0078`). Leads in 8/10 conversations over `dense_verbatim` (68.92%, `p = 0.094`) and `hybrid_verbatim` (67.88%, `p = 0.076`, not significant at alpha = 0.05). Weaker KerneLLM readers score 61.2%–64.7% (see report). Uncontrolled published references: [past.dev](https://past.dev/) reports 85.03% (table also lists Graphon 73.0%, Exabase M-1 68.0%, Hindsight 64.1%) and [LongMemOS](https://longmemos.com/) reports 57.13% rubric mean (62.00% pass rate). |
| [LongMemEval-V2](https://xiaowu0162.github.io/longmemeval-v2/) Small and Medium (N=451 each, v0.3.0, self-reported on unmodified upstream harness) | Small: +7.100 LAFS (55.88% at 3.24s, 57.21% at 4.21s, 73.39% at 20.72s). Medium: +6.312 LAFS (50.11% at 7.08s, 72.06% at 23.73s). | Official submission packages have been submitted and are pending leaderboard review. On Small, `AgentRunbook-C` (74.9% at 108.3s), `AgentRunbook-C v2 Online` (75.61% at 130.5s), and `OPS-Agentic-Memory-v1` (81.37% at 153.6s) reach higher raw accuracy at 5.2x to 7.4x higher latency. On Medium, `sys2_mm` is 5.9x faster than `AgentRunbook-C` (70.1% at 139.9s; 95% CIs overlap). |
| Open-weight small-active stack (`qwen4-35b-a3b` + `groundhog-1`, OpenRouter API, v0.3.0) | LME-S 94.80% ($0.98), BEAM-10M 72.54% ($0.79), [LoCoMo](https://github.com/snap-research/locomo) 91.95% Cat 1-4 and 82.74% Cat 5 ($5.59) | Evaluated over OpenRouter API endpoints using open-weight 3B-active and 4B-active MoE models that can be self-hosted. |
| Live `KernelRuntime` stress audit (3 runs x 10 checked fields, 0% judge, **v0.4.0**) | **29/30 fields**: `Gemini-3.8-Flash` 10/10, `DeepSeek-V4.1-Flash` 10/10, `gpt-6-luna` 9/10 | Up from 18/30 fields in v0.3.0 on the same stress task (no held-out runtime task yet). Rolling `LLM_COMPACTION` still gets 30/30 and is 3.4x–3.7x cheaper on DeepSeek and `gpt-6-luna`; on `Gemini-3.8-Flash`, KerneLLM ties 10/10 at $0.080 vs $0.085 (40.9s vs 72.3s in this single run). |

[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) also reports results on [LongMemEval-M](https://github.com/xiaowu0162/LongMemEval) (88.80% at 418x L1 compression over 1.28M raw tokens per query), [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (96.0% CR-SH and 26.0% CR-MH SubEM), and [MemoryArena](https://huggingface.co/datasets/ZexueHe/memoryarena) Physics (N=20; 80% vs 50% on `gpt-6-luna`, 70% vs 80% on `Gemini-3.8-Flash`).

![LongMemEval-S Categories and Cross-Suite Benchmarks](docs/assets/fig4_categories_and_suites.png)

![Live KernelRuntime v0.3.0 to v0.4.0 Audit](docs/assets/fig5_runtime_audit.png)

## Quickstart

### 1. Offline verification (no API keys required)

```bash
# Install dev dependencies and run offline unit tests
uv sync --extra dev
uv run pytest -q

# Check SHA-256 hashes and provenance for all 83 committed benchmark artifacts
uv run python scripts/verify_results.py
```

### 2. Live runtime and CLI (requires `OPENROUTER_API_KEY`)

```bash
export OPENROUTER_API_KEY="sk-or-..."

# Start the interactive CLI with hybrid embeddings and intra-run checkpoints
uv run kernellm chat --hybrid-embed
```

Python runtime example using `KernelRuntime` (v0.4.0 includes per-run recall deduplication and loop protection):

```python
from kernellm import CognitiveMMU, KernelRuntime, KernelStore, MMUConfig, RuntimeConfig
from kernellm.decisions import OpenRouterDecisionsProvider

with KernelStore("agent_memory.sqlite") as store:
    mmu = CognitiveMMU(
        store=store,
        provider=OpenRouterDecisionsProvider(model="liquid/d1.3-ultra"),
        config=MMUConfig(),
    )
    with KernelRuntime(
        mmu=mmu,
        config=RuntimeConfig(reader_model="google/gemini-3.8-flash", max_working_tokens=24_000),
    ) as rt:
        result = rt.execute_run("Summarize our active constraints from prior sessions.")
        print(result.response_text)
```

## Reproducible benchmark scripts

The scripts under `benchmarks/` require a clean git tree (`git_dirty: false`) by default, record SHA-256 hashes of datasets, prompts, and evaluators, validate resume configurations, share domain-agnostic prompts across paired arms, and record persistent empty reader responses as errors rather than sending them to the judge.

```bash
uv sync --extra benchmarks --extra dev
uv run python -m benchmarks.longmemeval_official --help
uv run python -m benchmarks.beam_official --help
uv run python -m benchmarks.locomo_official --help
uv run python -m benchmarks.chunk_dense_rerank_lme --help
uv run python -m benchmarks.memory_agent_bench --help
uv run python -m benchmarks.memory_arena_official --help
uv run python -m benchmarks.runtime_live_bench --help
```

## Licensing and third-party benchmark data

KerneLLM source code (`src/`, `benchmarks/`, `tests/`, `scripts/`) and documentation are licensed under Apache-2.0 (see [LICENSE](LICENSE)). Result files under `results/official/` echo questions and reference answers from upstream benchmarks (BEAM-10M CC BY-SA 4.0, LoCoMo CC BY-NC 4.0, LongMemEval MIT, MemoryAgentBench, and MemoryArena). Those excerpts keep their original upstream licenses. Read [`NOTICE`](NOTICE) and [`results/README.md`](results/README.md) before redistributing result artifacts commercially.
