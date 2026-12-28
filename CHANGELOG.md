# Changelog

## [0.3.0] - 2026-12-27

### Added
- Standalone `kernellm` Apache-2.0 runtime (`KernelStore` SQLite WAL + FTS5 + persistent run/chunk embeddings, `CognitiveMMU` two-level System-1 Decision Model paging, `IntraRunContextManager`, `KernelRuntime`, CLI, and local HTTP API).
- Reproducible official benchmark harnesses under `benchmarks/` with strict provenance tracking (`git_commit`, `git_dirty: false`, dataset/prompt SHA-256 hashing, resume config validation, and empty-response auditing).
- Full verified `v0.3.0` benchmark suite (`80` SHA-256 verified files across `LongMemEval-S`, `LongMemEval-M`, `BEAM-10M`, `LoCoMo`, `MemoryAgentBench`, `MemoryArena`, and live `KernelRuntime` stress tests) plus self-reported multimodal `LongMemEval-V2` `Small` & `Medium` evaluations under `docs/leaderboards/lme_v2/`.
- Full [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) with Wilson 95% confidence intervals, paired McNemar and conversation-cluster permutation tests, and documented limitations.
