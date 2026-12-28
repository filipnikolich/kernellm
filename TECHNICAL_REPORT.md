# KerneLLM v0.3.0 technical report

Zero-compaction virtual memory evaluated across 100K to 115M token histories, open-weight small-active-parameter models, and multimodal agent trajectories.

- **Code locks.** All 80 core memory benchmark artifacts were self-run against locked `v0.3.0` (`3bbdfb863671e772ebfa9a46f904963a603af6e9`, `git_dirty: false`). The 3 updated live `KernelRuntime` artifacts were self-run against locked `v0.4.0` (`12488a71df55a136b04e04fe2fcab5c621e41cbc`, `git_dirty: false`).
- **Artifact integrity.** All 83 committed files under [`results/official/`](results/README.md) (53 JSON result and metadata files across 50 arms, 15 `.hyp.jsonl` hypothesis files, and 15 `.eval-results-gpt-4o` judge logs) pass `uv run python scripts/verify_results.py` (`git_dirty: false`, `complete: true`, `empty_count: 0`, `failed_count: 0`) and match [`results/SHA256SUMS.txt`](results/SHA256SUMS.txt). Checksums verify file integrity and internal consistency, not independent third-party execution.
- **External leaderboard files.** Self-reported `LongMemEval-V2` Small (N=451) and Medium (N=451) metrics, adapter code, and a separate SHA-256 manifest live under [`docs/leaderboards/lme_v2/`](docs/leaderboards/lme_v2/).
- **Dataset licenses.** Upstream benchmark licenses (BEAM-10M CC BY-SA 4.0, LoCoMo CC BY-NC 4.0, LongMemEval MIT, MemoryAgentBench, and MemoryArena) are documented in [`NOTICE`](NOTICE) and [`results/README.md`](results/README.md).

---

## 1. Executive summary

Long-horizon agent memory systems usually make one of two lossy trade-offs. Write-time LLM compaction (rolling summaries, notes, or entity graphs) incurs ongoing write-time LLM cost, introduces drift across updates, and discards verbatim details. Lexical or vector RAG keeps raw text on disk, but misses multi-session updates, temporal ordering, implicit constraints, and visual UI state.

KerneLLM v0.3.0 removes write-time LLM summarization ($0.00 write-time LLM cost) and splits memory into three layers.

- **Immutable verbatim Disk.** The runtime writes user turns, assistant turns, tool outputs, and trajectory chunks verbatim into SQLite WAL with FTS5 BM25 and optional dense embeddings.
- **System-1 Decision-Model MMU (`CognitiveMMU`).** At read time, a non-autoregressive Decision Model called via `/api/v1/decisions` scores a session directory (Level 1) and candidate events (Level 2) in single forward passes, packing an L1 Cache made strictly of `VERBATIM` records and deterministic `[POINTER evt_<id>]` handles.
- **Page-fault recall (System-2).** When L1 pointers or truncated records omit a needed detail, the reader or an optional bounded multimodal verifier loads exact verbatim chunks from Disk through `recall_events` or `search_memory_disk`.

### Summary of findings

1. **Controlled Decision Model arena on [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) (N=500, `openai/gpt-6-luna` reader).** All 6 Decision Models score higher than `Chunk-Dense + BGE-Reranker-v2-m3` (88.20%, $1.664) and `FTS5 Verbatim` (86.60%, $0.721), and 5 of 6 cost less than BGE-Reranker. After Holm-Bonferroni correction across 6 models, 3 of 6 beat both BGE-Reranker and FTS5 (`liquid/d1.3-ultra` 92.80%, `p_adj = 0.0004`; `google/gemini-decision-2` 92.60%, `p_adj = 0.0006`; `perplexity/pplx-decider-v1.3:free` 91.40%, `p_adj = 0.036`). `d1.3-ultra` matches `Full-Context` (92.80%, $7.472) at 5.6x lower cost ($1.344). `pplx-decider-v1.3:free` reaches 91.40% at $0.288 total, 26x cheaper than `Full-Context`.
2. **Controlled [BEAM-10M](https://huggingface.co/datasets/Mohammadta/BEAM-10M) ablation (N=200, 115.9M raw tokens, `google/gemini-3.8-flash` reader).** `ck_hybrid` reaches 73.18% (1,111x unique / 299x billed reader / 241.6x total read-pipeline compression, $5.31 excluding $0.41 judge). It beats `fts5_verbatim` (64.22%, +8.96 pp, exact 10-conversation permutation `p = 0.0078`). It leads in 8 of 10 conversations over `dense_verbatim` (68.92%, +4.26 pp, `p = 0.0938`) and `hybrid_verbatim` (67.88%, +5.30 pp, `p = 0.0762`), though neither difference reaches alpha = 0.05. Total cost ($5.31) sits slightly below the other three arms ($5.38–$5.44, within 1–2.5% single-run variation). Among uncontrolled published external results, [past.dev](https://past.dev/) reports 85.03% (with `gpt-5.6-luna` as reader and judge; our `gpt-5.6-luna` run scores 64.73% with a different judge), and its benchmark table lists Graphon (73.0%), Exabase M-1 (68.0%), and Hindsight (64.1%); [LongMemOS](https://longmemos.com/) reports 57.13% rubric mean (62.00% pass rate on BEAM-10M; 65.24% mean across BEAM tiers in [arXiv:2612.04831](https://arxiv.org/abs/2612.04831)).
3. **Self-reported [LongMemEval-V2](https://xiaowu0162.github.io/longmemeval-v2/) Small and Medium (N=451 each, unmodified upstream harness, fixed `Qwen/Qwen3.5-9B` reader and `GPT-5.2` judge).** Official submission archives have been submitted and are pending leaderboard review. On Small, our three operating points (`deep_parallel` 55.88% at 3.24s, `deep_mm` 57.21% at 4.21s, `sys2_mm` 73.39% at 20.72s) achieve +7.100 LAFS gain (62.865 vs 55.765 reference) and add +3.46 marginal LAFS over all published Small submissions combined. On raw accuracy alone, `AgentRunbook-C` (74.9% at 108.3s), `AgentRunbook-C v2 Online` (75.61% at 130.5s), and `OPS-Agentic-Memory-v1` (81.37% at 153.6s) score higher at 5.2x to 7.4x higher latency. On Medium (~500 trajectories per query, 5x Small), `deep_mm` (50.11% at 7.08s) and `sys2_mm` (72.06% at 23.73s) achieve +6.312 LAFS gain (57.386 vs 51.074 reference), running 5.9x faster than `AgentRunbook-C` (70.1% at 139.9s; 95% Wilson CI [67.7, 76.0] overlaps 70.1%) while dropping 1.33 pp from Small across a 5x larger haystack.
4. **Open-weight small-active-parameter stack (evaluated via OpenRouter API).** `qwen/qwen4-35b-a3b` (3B active MoE) paired with `baseten/groundhog-1` (4B active MoE) scores 94.80% on LongMemEval-S ($0.98), 72.54% on BEAM-10M ($0.79), and 91.95% Cat 1-4 / 82.74% Cat 5 on LoCoMo ($5.59).
5. **Known weaknesses and v0.4.0 runtime fix.** On the live `KernelRuntime` stress audit (3 single-run tasks, 10 checked fields per run, 0% LLM judge), v0.3.0 recovered 18/30 fields vs 30/30 for `LLM_COMPACTION`. Adding `MemoryToolGuard`, cache-coherent unflushed search, and IDF snippet ranking in v0.4.0 raised recovery to **29/30 fields** on the same task (no held-out runtime task yet). Rolling compaction still gets 30/30 and remains 3.4x–3.7x cheaper on `deepseek-v4.1-flash-1214` and `gpt-6-luna`. Because the 10 checked fields within a single run are dependent, binomial confidence intervals do not apply. On short 23K-token histories (LoCoMo), MMU scanning costs more than raw `Full-Context`. Small-N benchmarks (`MemoryArena` N=20) carry wide confidence intervals.

---

## 2. Decision model arena and stronger readers on LongMemEval-S (N=500)

All runs use `longmemeval_s_cleaned.json` ([Wu et al., arXiv:2410.10813](https://arxiv.org/abs/2410.10813); 500 questions, 129,089 measured mean raw haystack tokens per question / ~115K paper estimate), shared domain-agnostic system prompts, `l1_budget_tokens = 10000`, and the pinned `openai/gpt-4o-2024-08-06` judge (`complete = True`, `empty = 0`, `failed = 0`). Reported API costs exclude judge spend (~$0.23–$0.35 per 500-question run). Including Decision Model scanning tokens alongside reader tokens, total read-pipeline token reduction on `d1.3-ultra` is ~2.4x (yielding 5.6x lower dollar spend because Decision Model tokens are priced lower than reader tokens).

### 2.1 Controlled decision model arena (`openai/gpt-6-luna` reader, 9 systems)

McNemar p-values use exact two-sided binomial tests on discordant pairs (N=500). Holm-Bonferroni adjusted p-values (`p_adj`, m = 6 models per baseline) appear in parentheses.

| System or Decision Model | Overall (N=500) | 95% Wilson CI | Task-Avg | Abs (N=30) | DirGold (N=948) | Billed comp. | Total cost | McNemar p (`p_adj`) vs BGE | McNemar p (`p_adj`) vs FTS5 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| KerneLLM + `liquid/d1.3-ultra` | 92.80% (464/500) | [90.19, 94.75] | 93.14% | 93.33% | 99.26% (941/948) | 13.5x (32.8x L1) | $1.344 | 0.00007 (0.0004) | 0.00001 (0.0001) |
| Baseline: `Full-Context` (`gpt-6-luna`) | 92.80% (464/500) | [90.19, 94.75] | 92.10% | 93.33% | none | 1.1x | $7.472 | none | none |
| KerneLLM + `google/gemini-decision-2` | 92.60% (463/500) | [89.97, 94.58] | 93.33% | 90.00% | 96.62% (916/948) | 17.9x | $2.443 | 0.00011 (0.0006) | 0.00002 (0.0001) |
| KerneLLM + `perplexity/pplx-decider-v1.3:free` | 91.40% (457/500) | [88.62, 93.55] | 92.40% | 90.00% | 96.31% (913/948) | 20.2x (63.9x L1) | $0.288 | 0.00904 (0.0362) | 0.00094 (0.0038) |
| KerneLLM + `typesafe/jev-1.16` | 90.00% (450/500) | [87.06, 92.33] | 89.26% | 90.00% | 98.21% (931/948) | 16.5x | $0.783 | 0.21102 (0.633) | 0.02409 (0.072, n.s.) |
| KerneLLM + `baseten/groundhog-1` | 89.60% (448/500) | [86.62, 91.98] | 88.78% | 86.67% | 96.31% (913/948) | 14.3x | $1.202 | 0.33678 (0.674) | 0.04438 (0.089, n.s.) |
| KerneLLM + `subquadratic/subq-snap-1.3` | 88.80% (444/500) | [85.73, 91.27] | 90.00% | 93.33% | 91.77% (870/948) | 21.8x | $0.671 | 0.77087 (0.771) | 0.16078 (0.161, n.s.) |
| Baseline: `Chunk-Dense + BGE-Reranker-v2-m3` | 88.20% (441/500) | [85.08, 90.74] | 87.73% | 93.33% | 96.52% (915/948) | 9.4x | $1.664 | ref | none |
| Baseline: `FTS5 BM25 Verbatim` | 86.60% (433/500) | [83.33, 89.31] | 87.24% | 90.00% | 91.77% (870/948) | 7.4x | $0.721 | none | ref |

Holding the reader, prompt, and L1 budget fixed, the top 3 Decision Models (`d1.3-ultra`, `gemini-decision-2`, and `pplx-decider-v1.3:free`) survive Holm-Bonferroni correction against both `Chunk-Dense + BGE-Reranker` (`p_adj <= 0.036`) and `FTS5` (`p_adj <= 0.0038`). On latency, `Full-Context` averages 3.0s per query while `d1.3-ultra` averages 8.1s because of the extra MMU scoring pass, so KerneLLM is on the cost frontier here rather than the latency frontier.

### 2.2 Stronger readers (`Claude Opus 5.6` and `Qwen4-35B-A3B`)

External published LongMemEval-S scores ([ContextStream Benchmarks](https://contextstream.io/benchmarks) at 96.8% with Claude Opus 5.5 — whose comparison table also cites `agentmemory` 96.2%, `Mastra` 94.87%, `Mem0` 94.4%, and `supermemory` 94.0% — and [LongMemOS](https://longmemos.com/) at 95.40% with `deepseek-v4.1-flash`) use different readers and are uncontrolled references. Our `Claude Opus 5.6` run (98.20%) does not include a paired Opus `Full-Context` control, so reader strength cannot be separated from MMU contribution on that row.

| Question category | KerneLLM + `Claude Opus 5.6` | KerneLLM + `Qwen4-35B-A3B` | KerneLLM + `gpt-6-luna` + `d1.3-ultra` |
|---|---:|---:|---:|
| `single-session-user` (N=70) | 100.0% (70/70) | 98.6% (69/70) | 98.6% (69/70) |
| `single-session-assistant` (N=56) | 100.0% (56/56) | 100.0% (56/56) | 100.0% (56/56) |
| `single-session-preference` (N=30) | 100.0% (30/30) | 93.3% (28/30) | 83.3% (25/30) |
| `knowledge-update` (N=78) | 98.7% (77/78) | 98.7% (77/78) | 98.7% (77/78) |
| `temporal-reasoning` (N=133) | 98.5% (131/133) | 94.7% (126/133) | 92.5% (123/133) |
| `multi-session` (N=133) | 95.5% (127/133) | 88.7% (118/133) | 85.7% (114/133) |
| Overall (N=500) | 98.20% (491/500, CI [96.61, 99.05]) | 94.80% (474/500, CI [92.49, 96.43]) | 92.80% (464/500, CI [90.19, 94.75]) |
| Task-Avg / Abstention (N=30) | 98.78% / 96.67% (29/30) | 95.68% / 96.67% (29/30) | 93.14% / 93.33% (28/30) |
| L1 unique / billed comp. / cost | 50.4x / 12.3x / $25.48 | 31.6x / 12.3x / $0.98 | 32.8x / 13.5x / $1.34 |

---

## 3. BEAM-10M controlled ablation (115.9M raw tokens, N=200)

We evaluated all 10 [BEAM-10M](https://huggingface.co/datasets/Mohammadta/BEAM-10M) conversations (200 questions, 115.9M raw tokens, `gpt-4.1-mini` rubric-item judge). In the 4-arm ablation, every arm uses the same `google/gemini-3.8-flash` reader, SQLite Disk, FTS5 and embedding index, and L1 budget. Exact two-sided cluster permutation p-values run over all 1,024 sign flips of the 10 conversation-level deltas.

| Arm or stack | Reader | Decision Model | Accuracy (N=200) | Unique comp. | Billed comp. | Total cost ($/q) | Conv. wins | Exact 10-conv perm p |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ck_hybrid` (KerneLLM) | `gemini-3.8-flash` | `gemini-decision-2` | 73.18% | 1,111x (10.4K tok) | 299x | $5.31 ($0.0266) | none | none |
| Baseline: `dense_verbatim` | `gemini-3.8-flash` | none | 68.92% (-4.26 pp) | 832x (13.9K tok) | 219x | $5.44 ($0.0272) | 8/10 | 0.0938 (n.s.) |
| Baseline: `hybrid_verbatim` | `gemini-3.8-flash` | none | 67.88% (-5.30 pp) | 825x (14.0K tok) | 228x | $5.38 ($0.0269) | 8/10 | 0.0762 (n.s.) |
| Baseline: `fts5_verbatim` | `gemini-3.8-flash` | none | 64.22% (-8.96 pp) | 744x (15.6K tok) | 208x | $5.40 ($0.0270) | 8/10 | 0.0078 |
| `ck_hybrid` (open-weight MoE) | `qwen4-35b-a3b` | `groundhog-1` | 72.54% | 920x (12.6K tok) | 398x | $0.79 ($0.0039) | none | none |
| `ck_hybrid` | `gpt-5.6-luna` | `gemini-decision-2` | 64.73% | 1,284x (9.0K tok) | 752x | $1.70 ($0.0085) | none | none |
| `ck_hybrid` | `gpt-6-luna` | `d1.3-ultra` | 63.44% | 999x (11.6K tok) | 409x | $1.05 ($0.0053) | none | none |
| `ck_hybrid` | `muse-glimmer-1.5` | `groundhog-1` | 61.24% | 858x (13.5K tok) | 278x | $2.02 ($0.0101) | none | none |

Within the 4-arm ablation, `ck_hybrid` beats `fts5_verbatim` (`p = 0.0078`), leads in 8 of 10 conversations over `dense_verbatim` (`p = 0.0938`) and `hybrid_verbatim` (`p = 0.0762`, not significant at alpha = 0.05 with 10 clusters), and has the lowest total cost because tighter L1 packing reduces follow-up reader recall turns (38.8K billed reader tokens vs 50.9K to 55.6K for baselines).

Uncontrolled published external references on BEAM-10M (different readers, judges, and undisclosed costs; our costs exclude $0.37–$0.49 judge spend across runs, $0.41 on `ck_hybrid`): [past.dev](https://past.dev/) reports 85.03% (using `gpt-5.6-luna` as reader and judge; our `gpt-5.6-luna` run scores 64.73% with a `gpt-4.1-mini` judge), and its BEAM-10M benchmark table lists Graphon (73.0%), Exabase M-1 (68.0%), and Hindsight (64.1%). [LongMemOS](https://longmemos.com/) reports 57.13% rubric mean and 62.00% pass rate (124/200) on BEAM-10M (and 65.24% mean across BEAM tiers in [arXiv:2612.04831](https://arxiv.org/abs/2612.04831)). KerneLLM does not lead BEAM-10M on raw accuracy.

![BEAM-10M Controlled Ablation and Cross-Reader Context](docs/assets/fig3_beam10m_leaderboard.png)

---

## 4. LongMemEval-M (1.28M raw tokens per query, N=500)

We ran all 500 questions across 500 sessions per question (roughly 1.28M raw tokens per query) using `hybrid_ologn` (O(log N) shortlist plus Level-1 and Level-2 `google/gemini-decision-2`, $0 write-time LLM cost).

| Reader and Decision Model | Overall (N=500) | 95% Wilson CI | Task-Avg | Abs (N=30) | DirGold recall (N=948) | L1 unique / billed comp. | Total cost ($/q) |
|---|---:|---|---:|---:|---:|---:|---:|
| `gemini-3.8-flash` + `gemini-decision-2` | 88.80% (444/500) | [85.73, 91.27] | 86.70% | 80.00% | 95.04% (901/948) | 417.6x / 57.7x | $11.45 ($0.0229) |
| `gpt-6-luna` + `gemini-decision-2` | 86.20% (431/500) | [82.90, 88.95] | 85.61% | 86.67% | 95.04% (901/948) | 417.7x / 138.2x | $4.87 ($0.0097) |

Despite 95.04% gold-session recall across 500 sessions (including 29/30 = 96.7% on `single-session-preference`), `single-session-preference` scored 56.7% (17/30) on `gemini-3.8-flash` and 60.0% (18/30) on `gpt-6-luna` because both readers wrote overly terse answers. By comparison, `single-session-assistant` scored 100.0%, `single-session-user` scored 95.7% to 97.1%, and `knowledge-update` scored 94.9%. As an uncontrolled external reference, [LongMemOS](https://longmemos.com/) reports 92.40% on LongMemEval-M with a `deepseek-v4.1-flash` reader.

---

## 5. Open-weight small-active-parameter stack

All runs in this block called OpenRouter API endpoints (`qwen/qwen4-35b-a3b`, 3B active MoE; `meta/muse-glimmer-1.5`; and `baseten/groundhog-1`, 26B/4B MoE Decision Model) to measure an open-weight stack whose weights can be self-hosted.

| Benchmark | Open-weight stack | Result (95% Wilson CI where binary) | OpenRouter API cost | Comparison notes |
|---|---|---|---:|---|
| LongMemEval-S (N=500) | `qwen4-35b-a3b` + `groundhog-1` | 94.80% [92.49, 96.43] (Task-Avg 95.68%, Abs 96.67%, 31.6x L1) | $0.98 | Uncontrolled reference: `gpt-6-luna` Full-Context 92.80% ($7.47) |
| LongMemEval-S (N=500) | `muse-glimmer-1.5` + `groundhog-1` | 93.00% [90.42, 94.92] (Task-Avg 92.97%, Abs 96.67%) | $3.17 | Controlled same-reader `muse-glimmer-1.5` FTS5 scored 91.00% at $3.46 (+2.00 pp at lower cost) |
| BEAM-10M (N=200) | `qwen4-35b-a3b` + `groundhog-1` | 72.54% (920x unique, 398x billed) | $0.79 ($0.0039/q) | Within 0.64 pp of `gemini-3.8-flash` `ck_hybrid` (73.18%) at 6.7x lower API cost |
| LoCoMo (N=1,986) | `qwen4-35b-a3b` + `groundhog-1` | 91.95% Cat 1-4, 82.74% Cat 5 (89.88% overall) | $5.59 | Uncontrolled reference: [LongMemOS](https://longmemos.com/) reports 92.86% Cat 1-4, 65.02% Cat 5, and 86.61% overall |

---

## 6. LoCoMo, MemoryAgentBench, MemoryArena, and live KernelRuntime

### 6.1 [LoCoMo](https://github.com/snap-research/locomo) (10 conversations, N=1,986 including 446 Cat 5 adversarial questions)

| Reader | Arm | Cat 1-4 (N=1,540) | Cat 5 Adv (N=446) | Overall (N=1,986) | Billed reader tokens | Total cost |
|---|---|---:|---:|---:|---:|---:|
| `qwen4-35b-a3b` | `ck_head` (`groundhog-1`) | 91.95% | 82.74% | 89.88% | 12,204 (1.87x) | $5.59 |
| `gpt-6-luna` | `full_context` | 90.13% | 73.77% | 86.46% | 23,570 (0.97x) | $5.92 |
| `gpt-6-luna` | `ck_head` (`gemini-decision-2`) | 89.61% | 63.00% | 83.64% | 5,409 (4.23x) | $10.99 |
| `gpt-6-luna` | `fts5_verbatim` | 87.21% | 73.32% | 84.09% | 16,012 (1.43x) | $3.29 |
| `gpt-6-luna` | `dense_verbatim` | 85.52% | 73.54% | 82.83% | 18,467 (1.24x) | $3.39 |

### 6.2 [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) (ICLR 2026, 0% LLM judge, 64K context, N=100)

| Split (N=100, `gpt-6-luna`) | KerneLLM (`ck`) SubEM [95% CI] | `bm25_agentic` SubEM [95% CI] | Uncontrolled ref [LongMemOS](https://longmemos.com/) |
|---|---|---|---:|
| Conflict Resolution Single-Hop (`CR-SH`) | 96.0% [90.2, 98.4] (34.0% EM) | 94.0% [87.5, 97.2] (29.0% EM) | 91.0% SubEM |
| Conflict Resolution Multi-Hop (`CR-MH`) | 26.0% [18.4, 35.4] (5.0% EM) | 21.0% [14.2, 30.0] (1.0% EM) | 10.0% SubEM |

### 6.3 [MemoryArena](https://huggingface.co/datasets/ZexueHe/memoryarena) Physics (ICML 2026, N=20 papers / 86 multi-session derivations)

Because N=20 is small, exact 95% Wilson confidence intervals span roughly 35 to 40 percentage points.

| Solver | Arm | FinalPass (N=20) | 95% Wilson CI | AvgProgress | Avg mem tok | Write cost | Decision cost | Solver cost |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `gpt-6-luna` | `COGNITIVE_KERNEL` | 80.0% (16/20) | [58.4, 91.9] | 76.25% | 930 | $0.000 | $0.030 | $0.105 |
| `gpt-6-luna` | `LLM_COMPACTION` | 50.0% (10/20) | [29.9, 70.1] | 63.89% | 238 | $0.034 | $0.000 | $0.088 |
| `gpt-6-luna` | `NO_MEMORY` | 45.0% (9/20) | [25.8, 65.8] | 54.96% | 0 | $0.000 | $0.000 | $0.112 |
| `gemini-3.8-flash` | `LLM_COMPACTION` | 80.0% (16/20) | [58.4, 91.9] | 78.68% | 284 | $0.425 | $0.000 | $2.360 |
| `gemini-3.8-flash` | `COGNITIVE_KERNEL` | 70.0% (14/20) | [48.1, 85.5] | 78.26% | 1,517 | $0.000 | $0.035 | $2.878 |
| `gemini-3.8-flash` | `NO_MEMORY` | 25.0% (5/20) | [11.2, 46.9] | 48.01% | 0 | $0.000 | $0.000 | $2.765 |

### 6.4 Live `KernelRuntime` stress audit (0% judge, 3 single-run tasks x 10 checked fields: v0.3.0 vs v0.4.0)

Each model runs 1 long stateful task whose final answer is checked programmatically against 10 ground-truth fields (3 runs total, 30 checked fields). Because the 10 fields inside one trajectory are not independent trials, binomial confidence intervals are omitted. In v0.3.0 (`3bbdfb8636`), `LLM_COMPACTION_RUNTIME` beat `KERNELLM_RUNTIME` on 2 of 3 readers: 30/30 fields vs 18/30 fields. In v0.4.0 (`12488a71df`), adding per-run `recall_events` and `search_memory_disk` deduplication, a consecutive-thrash loop guard (`runtime/guard.py`), cache-coherent unflushed buffer scanning, and IDF line-frequency snippet ranking raised `KERNELLM_RUNTIME` to **29/30 fields** on the same stress task (no held-out runtime eval yet). Note that total billed tokens remained similar (`DeepSeek` 290K to 282K, `gpt-6-luna` 231K to 233K, `Gemini` 136K to 136K) and wall times are single-run observations (`gpt-6-luna` compaction varied from 27.4s in v0.3.0 to 36.4s in v0.4.0). Both v0.3.0 and v0.4.0 JSON logs are committed and checksummed under `results/official/runtime/`.

| Reader | `KERNELLM_RUNTIME` v0.3.0 | `KERNELLM_RUNTIME` v0.4.0 | `LLM_COMPACTION_RUNTIME` (v0.4.0 paired) | Outcome in v0.4.0 |
|---|---|---|---|---|
| `google/gemini-3.8-flash` | 10/10 ($0.0848, 48.5s, 0 recalled IDs, 0 disk searches) | **10/10** ($0.0803, 40.9s, 0 recalled IDs, 0 disk searches) | 10/10 ($0.0852, 72.3s) | Tied 10/10; KerneLLM 6% cheaper and 43% faster in this single run |
| `deepseek/deepseek-v4.1-flash-1214` | 5/10 ($0.0314, 65.3s, 31 recalled IDs, 22 disk searches) | **10/10** ($0.0287, 71.9s, 32 recalled IDs, 13 disk searches) | 10/10 ($0.0083, 21.8s) | Tied 10/10 (+5 fields vs v0.3.0); compaction 3.4x cheaper and 3.3x faster |
| `openai/gpt-6-luna` | 3/10 ($0.0271, 63.2s, 51 recalled IDs, 7 disk searches) | **9/10** ($0.0285, 69.5s, 34 recalled IDs, 11 disk searches) | 10/10 ($0.0076, 36.4s) | +6 fields vs v0.3.0 (KerneLLM missed `webhook_hmac_header`); compaction 3.7x cheaper and 1.9x faster |
| Aggregate (3 runs x 10 fields) | 18/30 fields | **29/30 fields** | 30/30 fields | Recovers 29/30 fields on same task; compaction still gets 30/30 |

![LongMemEval-S Categories and Cross-Suite Benchmarks](docs/assets/fig4_categories_and_suites.png)

![Live KernelRuntime v0.3.0 to v0.4.0 Audit](docs/assets/fig5_runtime_audit.png)

---

## 7. Multimodal [LongMemEval-V2](https://xiaowu0162.github.io/longmemeval-v2/) (Small and Medium, N=451 each, self-reported)

We ran the unmodified upstream `evaluation/harness.py` locally with the required `Qwen/Qwen3.5-9B` reader (`temperature = 0.6`, `top_p = 0.95`, `top_k = 20`, `max_completion_tokens = 20000`) and `openai/gpt-5.2` judge (`reasoning_effort = medium`). The memory backend uses locked `kernellm==0.3.0` ($0 write-time LLM summarization) and native multimodal `google/gemini-decision-2` screenshot verification. The `sys2_mm` operating point adds a bounded 3-step `google/gemini-3.8-flash` verifier inside `memory.query()` that calls a single Disk tool (`recall_events`). Submission archives (`kernellm_v030_small.tar.gz` and `kernellm_v030_medium.tar.gz`) were packaged with the upstream packager, submitted via the official form, and are pending leaderboard review. Published comparison entries come from [`leaderboard.json`](https://xiaowu0162.github.io/longmemeval-v2/static/data/leaderboard.json) as of December 27, 2026.

### 7.1 LongMemEval-V2 Small (N=451: 240 Web + 211 Enterprise, 100 trajectories per query)

| Operating point or published entry | Web (N=240) | Ent (N=211) | Combined (N=451) [95% CI] | Avg latency | LAFS | LAFS gain |
|---|---:|---:|---|---:|---:|---:|
| KerneLLM v0.3.0 (3 operating points, self-reported) | none | none | 55.88% to 73.39% | 3.24s to 20.72s | 62.865 | +7.100 |
| `sys2_mm` (System-2, single tool `recall_events`) | 74.17% | 72.51% | 73.39% [69.1, 77.3] (non-abs 82.66%, abs 50.00%) | 20.72s | 60.757 | +4.992 |
| `deep_mm` (System-1 multimodal MMU) | 59.17% | 54.98% | 57.21% [52.6, 61.7] | 4.21s | 57.938 | +2.173 |
| `deep_parallel` (parallel System-1 multimodal MMU) | 58.33% | 53.08% | 55.88% [51.3, 60.4] | 3.24s | 57.713 | +1.948 |
| Published: [`AgentRunbook-C v2 Online`](https://xiaowu0162.github.io/longmemeval-v2/) | none | none | 65.41% / 72.73% / 75.61% (low / med / xhigh) | 26.1s / 56.7s / 130.5s | 58.588 | +2.823 |
| Published: [`Perpetual Recall V3`](https://xiaowu0162.github.io/longmemeval-v2/) | none | none | 53.22% | 1.96s | 56.861 | +1.096 |
| Published: [`OPS-Agentic-Memory-v1`](https://xiaowu0162.github.io/longmemeval-v2/) | none | none | 81.37% | 153.6s | 56.087 | +0.322 |
| Reference frontier (`RAG+notes` / `AR-R` / `AR-C`) | none | none | 51.0% / 58.6% / 74.9% | 0.2s / 26.9s / 108.3s | 55.765 | 0.000 |

When combined with all published Small submissions on the global frontier, all three KerneLLM operating points remain undominated and add +3.46 marginal LAFS (compared to 0.02 to 0.29 marginal LAFS for each published entry). On raw accuracy alone, `AgentRunbook-C` (74.9% at 108.3s), `AgentRunbook-C v2 Online` (75.61% at 130.5s), and `OPS-Agentic-Memory-v1` (81.37% at 153.6s) score higher than `sys2_mm` (73.39% at 20.72s). Note also that `sys2_mm` is a single run at temperature 0.6 and its 95% Wilson CI [69.1%, 77.3%] overlaps `AgentRunbook-C` (74.9%).

Controlled ablations on LongMemEval-V2 Small:
- Turning off Level-2 `gemini-decision-2` scoring (`skip_l2_scoring = true`) drops Web accuracy by 12.94 pp (from 60.00% to 47.06%).
- Adding multimodal `gemini-decision-2` screenshot verification and dense hybrid retrieval raises System-1 accuracy by 10.87 pp (from 46.34% text-only to 57.21%).
- Adding the 3-step System-2 `recall_events` verifier raises accuracy by 16.18 pp (from 57.21% to 73.39%) and doubles abstention accuracy (from roughly 25% to 50.00%).

### 7.2 LongMemEval-V2 Medium (N=451: ~500 trajectories per query, 5x Small)

| Operating point or reference frontier | Web (N=240) | Ent (N=211) | Combined (N=451) [95% CI] | Avg latency | LAFS | LAFS gain |
|---|---:|---:|---|---:|---:|---:|
| KerneLLM v0.3.0 (2 operating points, self-reported) | none | none | 50.11% to 72.06% | 7.08s to 23.73s | 57.386 | +6.312 |
| `sys2_mm` (System-2, single tool `recall_events`) | 74.58% | 69.19% | 72.06% [67.7, 76.0] (gotchas 58.6%, static 75.7%, dynamic 70.9%, procedure 70.8%) | 23.73s | 56.425 | +5.351 |
| `deep_mm` (System-1 multimodal MMU) | 50.42% | 49.76% | 50.11% [45.5, 54.7] | 7.08s | 52.101 | +1.027 |
| Reference: `AgentRunbook-C` | none | none | 70.10% | 139.9s | none | dominated |
| Reference: `AgentRunbook-R` | none | none | 57.00% | 25.8s | none | dominated |
| Reference: `RAG: query -> slice + notes` | none | none | 45.90% | 0.3s | 51.074 | 0.000 |

Scaling the haystack 5x from Small (100 trajectories) to Medium (~500 trajectories per query) lowers `sys2_mm` accuracy by 1.33 pp (from 73.39% to 72.06%) and increases query latency by 3.01s (from 20.72s to 23.73s). `sys2_mm` runs 5.9x faster than `AgentRunbook-C` (70.1% at 139.9s), though its 95% Wilson CI [67.7%, 76.0%] overlaps 70.1%. As of December 27, 2026, no external submissions appear on the public Medium leaderboard.

---

## 8. Limitations and v0.4.0 engineering updates

### 8.1 Completed in v0.4.0 (`12488a71df`)

- Added `MemoryToolGuard` (`src/kernellm/runtime/guard.py`) with per-run `recall_events` and `search_memory_disk` deduplication, consecutive-thrash loop circuit breaking, and cache-coherent scanning of unflushed active turns, plus IDF-weighted snippet ranking in `handle_search_memory_disk`. Aggregate live `KernelRuntime` recovery rose from 18/30 fields in v0.3.0 to 29/30 fields in v0.4.0 on the same stress task (rolling compaction scores 30/30).
- Replaced all 16 `assert` statements in `src/` with explicit `TypeError` checks so invariants hold under `python -O`.
- Added explicit `ShortlistSnapshot` passing to `CognitiveMMU.assemble_l1` alongside backwards-compatible thread-local consumption.
- Updated `HTTP-Referer` to `https://github.com/filipnikolich/kernellm`, aligned the `pyproject.toml` description with `README.md`, marked `code`/`run` CLI subcommands as experimental with clean error handling when `google-antigravity` is absent, and enabled `ruff` linting in GitHub Actions CI.

### 8.2 Remaining limitations

1. **Short-history cost break-even.** On LoCoMo (22.9K raw tokens per conversation) and on short live audits with cheap readers (`gpt-6-luna` and `deepseek-v4.1-flash-1214`), MMU scoring and recall turns cost more than raw `Full-Context` or rolling compaction. Cost savings appear above roughly 100K tokens or with higher-priced readers (`gemini-3.8-flash`).
2. **Abstention calibration on `gpt-6-luna` (LoCoMo Cat 5).** `ck_head` drops to 63.00% on Cat 5 adversarial queries with `gpt-6-luna` (compared to 73.77% `Full-Context`) because partial pointers encourage guessing. The same memory layer scores 82.74% with `qwen4-35b-a3b`.
3. **Raw accuracy ceilings on BEAM-10M, LongMemEval-M, and LongMemEval-V2 Small.** [past.dev](https://past.dev/) reports 85.03% on BEAM-10M vs our 73.18%, [LongMemOS](https://longmemos.com/) reports 92.40% on LongMemEval-M vs our 88.80%, and `OPS-Agentic-Memory-v1` reaches 81.37% at 153.6s on LongMemEval-V2 Small vs our 73.39% at 20.72s.
4. **Broad exception narrowing.** Remaining `except Exception` handlers in optional/best-effort paths (such as embedding fallbacks and CLI plugin loading) remain scoped for future hardening.

---

## 9. Verification commands

```bash
# Confirm zero edits to src/ or benchmarks/ since locked v0.4.0 (v0.3.0 holds all 80 core memory artifacts; v0.4.0 adds the 3 live runtime guard artifacts)
git diff v0.4.0..HEAD -- src/ benchmarks/

# Inspect the exact v0.3.0 -> v0.4.0 runtime and hardening diff
git diff --stat v0.3.0..v0.4.0 -- src/ benchmarks/

# Check SHA-256 hashes and completeness across all 83 committed core artifacts
uv run python scripts/verify_results.py

# Check SHA-256 hashes for archived LongMemEval-V2 summaries and adapter files
(cd docs/leaderboards/lme_v2 && shasum -a 256 -c SHA256SUMS.txt)

# Run offline unit tests (no API keys required)
uv run pytest -q
```
