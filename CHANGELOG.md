# Changelog

## [0.4.0] - 2026-12-28

### Added
- `MemoryToolGuard` (`src/kernellm/runtime/guard.py`) adding per-run `recall_events` and `search_memory_disk` deduplication, consecutive-thrash loop circuit breaking, and cache-coherent scanning of unflushed active turns.
- IDF inverse-line-frequency snippet ranking in `handle_search_memory_disk` so rare signal lines outrank boilerplate headers and logs.
- Explicit `ShortlistSnapshot` dataclass and `shortlist=` parameter on `CognitiveMMU.assemble_l1`.
- Three verified `v0.4.0` live `KernelRuntime` benchmark artifacts (`results/official/runtime/v0.4.0_runtime_*.json`, raising aggregate 3-model accuracy from 18/30 to 29/30) and publication benchmark figures under `docs/assets/`.
- `ruff` linting step in `.github/workflows/ci.yml` and 4 new offline unit tests (`84 passed, 1 skipped`).

### Changed
- Replaced all 16 `assert` checks in `src/` with explicit `TypeError` exceptions so invariants hold under `python -O`.
- Updated `OpenRouterDecisionsProvider` and `OpenRouterChatClient` `HTTP-Referer` headers to `https://github.com/filipnikolich/kernellm`.
- Aligned `pyproject.toml` description (`zero-compaction`), added `[project.urls]`, and marked experimental `code`/`run` CLI subcommands with clean error handling when `google-antigravity` is not installed.

## [0.3.0] - 2026-12-27

### Added
- Standalone `kernellm` Apache-2.0 runtime (`KernelStore` SQLite WAL + FTS5 + persistent run/chunk embeddings, `CognitiveMMU` two-level System-1 Decision Model paging, `IntraRunContextManager`, `KernelRuntime`, CLI, and local HTTP API).
- Reproducible official benchmark harnesses under `benchmarks/` with strict provenance tracking (`git_commit`, `git_dirty: false`, dataset/prompt SHA-256 hashing, resume config validation, and empty-response auditing).
- Full verified `v0.3.0` benchmark suite (`80` SHA-256 verified files across `LongMemEval-S`, `LongMemEval-M`, `BEAM-10M`, `LoCoMo`, `MemoryAgentBench`, `MemoryArena`, and live `KernelRuntime` stress tests) plus self-reported multimodal `LongMemEval-V2` `Small` & `Medium` evaluations under `docs/leaderboards/lme_v2/`.
- Full [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) with Wilson 95% confidence intervals, paired McNemar and conversation-cluster permutation tests, and documented limitations.
