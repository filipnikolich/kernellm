# Benchmark result artifacts (v0.3.0 and v0.4.0)

This directory stores all 83 committed benchmark artifacts:

- 80 core benchmark artifacts produced against the locked `v0.3.0` commit (`3bbdfb863671e772ebfa9a46f904963a603af6e9`, `git_dirty: false`): 50 JSON result and provenance metadata files across 44 arms, 15 `.hyp.jsonl` LongMemEval hypothesis files, and 15 `.eval-results-gpt-4o` judge logs.
- 3 live `KernelRuntime` stress-test artifacts produced against the locked `v0.4.0` commit (`12488a71df55a136b04e04fe2fcab5c621e41cbc`, `git_dirty: false`) under `official/runtime/v0.4.0_runtime_*.json`.

All 83 files are listed in [`SHA256SUMS.txt`](SHA256SUMS.txt) and checked with:

```bash
uv run python scripts/verify_results.py
```

## Third-party dataset licenses

KerneLLM code is licensed under Apache-2.0. Result files in this directory echo evaluation questions and reference answers from upstream benchmarks. Those excerpts keep their original upstream licenses and are not relicensed under Apache-2.0.

| Directory or files | Upstream benchmark | Upstream license |
|---|---|---|
| `official/lme_s/`, `official/lme_m/`, `official/local_apache2/*lme_s*` | [LongMemEval](https://github.com/xiaowu0162/LongMemEval) | MIT |
| `official/beam10m/`, `official/local_apache2/*beam10m*` | [BEAM-10M](https://huggingface.co/datasets/Mohammadta/BEAM-10M) | CC BY-SA 4.0 |
| `official/locomo/`, `official/local_apache2/*locomo*` | [LoCoMo](https://github.com/snap-research/locomo) | CC BY-NC 4.0 (Non-Commercial) |
| `official/mab/` | [MemoryAgentBench](https://github.com/HUST-AI-HYZ/MemoryAgentBench) | Upstream repository license |
| `official/memory_arena/` | [MemoryArena](https://huggingface.co/datasets/ZexueHe/memoryarena) | Upstream dataset license |
| `official/runtime/` | KerneLLM synthetic live runtime probes | Apache-2.0 |

Read the root [`NOTICE`](../NOTICE) file before redistributing result artifacts.
