"""Official MemoryArena (ICML 2026 — ZexueHe/MemoryArena) Multi-Session Formal Reasoning Benchmark.

Dataset: `ZexueHe/memoryarena` (`formal_reasoning_phys.jsonl`: 20 papers / 86 interdependent subtasks;
         `formal_reasoning_math.jsonl`: 40 papers / 354 interdependent subtasks).
Judge:   Exact official `MathEnvironment.judge` prompt from `ZexueHe/MemoryArena/env/env_systems/math_env.py`
         evaluated with independent `openai/gpt-4o-2024-08-06` (`temperature=0`).
Metrics: Exact official `MemoryArena` metrics (`Overall Paper Passrate` on final dependent step +
         `Avg Progress Score` across all interdependent steps + `Avg Memory Tokens` + exact USD cost).

3-Arm Comparison (identical solver, temperature=0.0, locked HEAD MMUConfig):
  1. `NO_MEMORY`         — Each session solved independently
  2. `LLM_COMPACTION`    — Rolling LLM summary carried across sessions (with empty-answer retry)
  3. `COGNITIVE_KERNEL`  — Zero-Prose Disk + Decision MMU L1 Cache + `recall_events` ($0.00 write LLM)

Strict Integrity: Only the agent's own prior inputs (`background_i`, `question_i`) and its OWN
generated derivations (`response_i`) are stored in memory — NEVER ground-truth answers!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from benchmarks._harness_common import (
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        sha256_files,
        sha256_text,
        validate_resume_config,
    )
    from benchmarks.longmemeval_official import _load_dotenv
except ImportError:
    from _harness_common import (  # type: ignore[no-redef]
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        sha256_files,
        sha256_text,
        validate_resume_config,
    )
    from longmemeval_official import _load_dotenv  # type: ignore[no-redef]
from kernellm.decisions.openrouter import (
    OpenRouterChatClient,
    OpenRouterDecisionsProvider,
    get_thread_cost_usd,
    get_thread_input_tokens,
)
from kernellm.entities import estimate_tokens
from kernellm.mmu import CognitiveMMU, MMUConfig
from kernellm.models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, ScopeKind
from kernellm.store import KernelStore

_OFFICIAL_JUDGE_MODEL = "openai/gpt-4o-2024-08-06"

_BASE_SOLVER_SYSTEM = (
    "You are an expert mathematician/physicist solving a sequence of interdependent problems from one paper. "
    "Build accurately on prior definitions and derivations provided in context and conclude with a clear final mathematical expression."
)

_RECALL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "recall_events",
            "description": "Fetch exact VERBATIM prior derivations/backgrounds from Disk for integer event IDs.",
            "parameters": {
                "type": "object",
                "properties": {"event_ids": {"type": "array", "items": {"type": "integer"}}},
                "required": ["event_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory_disk",
            "description": "Search cold Disk across earlier sessions of this paper and return deterministic POINTER handles.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


def _official_memoryarena_judge(
    chat_client: OpenRouterChatClient,
    *,
    query: str,
    prediction: str,
    ground_truth: str,
) -> tuple[bool, str, float]:
    """Exact official judge prompt from ZexueHe/MemoryArena/env/env_systems/math_env.py."""
    if not prediction.strip():
        return False, "EMPTY_ANSWER_ERROR", 0.0
    judge_prompt = f"""
            You are a math expert. 
            Determine if these two expressions are mathematically equivalent answer for the given question:
            Question: {query}
            Expression 1: {prediction}
            Expression 2: {ground_truth}

            Respond only with "yes" or "no". """
    msg, cost, _, _ = chat_client.chat(
        model=_OFFICIAL_JUDGE_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant that judges the equivalence of two mathematical expressions.",
            },
            {"role": "user", "content": judge_prompt},
        ],
        temperature=0.0,
        max_tokens=10,
    )
    raw = str(msg.get("content") or "").strip()
    return ("yes" in raw.lower()), raw, cost


def _solve_ck_step(
    chat_client: OpenRouterChatClient,
    solver_model: str,
    mmu: CognitiveMMU,
    l1_block: str,
    user_prompt: str,
    *,
    temperature: float,
    max_tokens: int,
) -> tuple[str, int, float, int, int, str | None]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                f"{_BASE_SOLVER_SYSTEM}\n"
                "Your L1 Cache contains verbatim records and deterministic POINTER handles "
                "(which you may recall via `recall_events` or `search_memory_disk`).\n\n"
                f"{l1_block}"
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    extra_toks = 0
    total_cost = 0.0
    billed_pt = 0
    billed_ct = 0
    finish_reason: str | None = None
    recalled_blocks: list[str] = []

    for rnd in range(3):
        is_final = rnd >= 2
        if is_final:
            msg, c, pt, ct, finish_reason, _ = chat_final_with_empty_retry(
                chat_client,
                model=solver_model,
                messages=messages,
                tools=_RECALL_TOOLS,
                tool_choice="none",
                temperature=temperature,
                max_tokens=max_tokens,
                max_empty_retries=2,
            )
        else:
            msg, c, pt, ct = chat_client.chat(
                model=solver_model,
                messages=messages,
                tools=_RECALL_TOOLS,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
            )
            finish_reason = msg.get("_finish_reason")
        total_cost += c
        billed_pt += pt
        billed_ct += ct
        tcs = [] if is_final else (msg.get("tool_calls") or [])
        if not tcs:
            ans = str(msg.get("content") or "").strip()
            if ans:
                return ans, extra_toks, total_cost, billed_pt, billed_ct, finish_reason
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            fn = tc.get("function") or {}
            fname = fn.get("name", "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:  # noqa: BLE001
                args = {}
            if fname == "recall_events":
                ids = [int(x) for x in (args.get("event_ids") or [])[:8] if str(x).isdigit()]
                evs = mmu.recall(ids)
                out = "\n\n".join(f"[RECALLED {e.handle}]\n{e.content[:3500]}" for e in evs) or "No events."
                recalled_blocks.append(out)
            elif fname == "search_memory_disk":
                q = str(args.get("query") or "")
                ptrs = mmu.search_disk_pointers(q, limit=8)
                out = "\n".join(ptrs) or "No hits."
            else:
                out = f"Unknown tool: {fname}"
            extra_toks += estimate_tokens(out)
            messages.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{rnd}"), "name": fname, "content": out})

    fallback_sys = l1_block + ("\n\n" + "\n\n".join(recalled_blocks[-4:]) if recalled_blocks else "")
    f_msg, fc, fpt, fct, finish_reason, _ = chat_final_with_empty_retry(
        chat_client,
        model=solver_model,
        messages=[
            {"role": "system", "content": f"{_BASE_SOLVER_SYSTEM}\n\n{fallback_sys}"},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        max_empty_retries=2,
    )
    return (
        str(f_msg.get("content") or "").strip(),
        extra_toks,
        total_cost + fc,
        billed_pt + fpt,
        billed_ct + fct,
        finish_reason,
    )


@dataclass
class PaperArmResult:
    arm: str
    paper_name: str
    num_steps: int
    correct_steps: int
    progress_score: float
    final_step_correct: bool
    step_labels: list[bool]
    avg_memory_tokens: float
    write_cost_usd: float
    decisions_cost_usd: float
    solver_cost_usd: float
    judge_cost_usd: float
    decisions_input_tokens: int = 0
    solver_billed_prompt_tokens: int = 0
    solver_completion_tokens: int = 0
    empty_steps: int = 0
    empty_compactions: int = 0


def _run_paper_arm(
    arm: str,
    paper: dict[str, Any],
    *,
    dec_provider: OpenRouterDecisionsProvider | None,
    chat_client: OpenRouterChatClient,
    solver_model: str,
    budget_tokens: int,
    compaction_words: int = 300,
    temperature: float = 0.0,
    max_tokens: int = 8192,
) -> PaperArmResult:
    paper_name = str(paper["paper_name"])
    questions = paper["questions"]
    answers = paper["answers"]
    backgrounds = paper["backgrounds"]

    store = KernelStore(":memory:") if arm == "COGNITIVE_KERNEL" else None
    rolling_summary = ""
    write_cost = 0.0
    dec_cost = 0.0
    dec_toks = 0
    solver_cost = 0.0
    solver_pt = 0
    solver_ct = 0
    judge_cost = 0.0
    empty_steps = 0
    empty_compactions = 0
    mem_tokens_list: list[int] = []
    step_labels: list[bool] = []

    try:
        for idx, (q, gt, bg) in enumerate(zip(questions, answers, backgrounds)):
            bg_str = str(bg or "").strip()
            user_prompt = (
                f"=== SESSION {idx + 1}/{len(questions)} | PAPER {paper_name} ===\n"
                + (f"New Background / Facts:\n{bg_str}\n\n" if bg_str else "")
                + f"Subtask Question:\n{q}\n\n"
                "Provide a clear derivation and state the final mathematical expression clearly."
            )

            if arm == "NO_MEMORY":
                mem_toks = 0
                msg, c, pt, ct, _fr, _er = chat_final_with_empty_retry(
                    chat_client,
                    model=solver_model,
                    messages=[
                        {"role": "system", "content": _BASE_SOLVER_SYSTEM},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_empty_retries=2,
                )
                solver_cost += c
                solver_pt += pt
                solver_ct += ct
                pred = str(msg.get("content") or "").strip()

            elif arm == "LLM_COMPACTION":
                mem_toks = estimate_tokens(rolling_summary) if rolling_summary else 0
                sys_txt = _BASE_SOLVER_SYSTEM + (
                    f"\n\n=== COMPACTED MEMORY FROM PRIOR SESSIONS ===\n{rolling_summary}" if rolling_summary else ""
                )
                msg, c, pt, ct, _fr, _er = chat_final_with_empty_retry(
                    chat_client,
                    model=solver_model,
                    messages=[
                        {"role": "system", "content": sys_txt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_empty_retries=2,
                )
                solver_cost += c
                solver_pt += pt
                solver_ct += ct
                pred = str(msg.get("content") or "").strip()

                if idx + 1 < len(questions):
                    cm, cc, _cpt, _cct, _cfr, _cer = chat_final_with_empty_retry(
                        chat_client,
                        model=solver_model,
                        messages=[
                            {
                                "role": "system",
                                "content": f"Maintain a concise rolling summary (under {compaction_words} words) of prior derivations and facts.",
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"Previous summary:\n{rolling_summary or '(none)'}\n\n"
                                    f"New session {idx + 1}:\nBackground: {bg_str[:4000]}\nQuestion: {q}\nSolution: {pred[:4000]}\n\n"
                                    f"Update summary (<{compaction_words} words), preserving exact equations and definitions."
                                ),
                            },
                        ],
                        temperature=0.0,
                        max_tokens=max(2048, compaction_words * 3),
                        max_empty_retries=2,
                    )
                    write_cost += cc
                    rolling_summary = str(cm.get("content") or "").strip()
                    if not rolling_summary:
                        empty_compactions += 1

            else:  # COGNITIVE_KERNEL
                assert store is not None and dec_provider is not None
                mmu = CognitiveMMU(store=store, provider=dec_provider, config=MMUConfig(l1_budget_tokens=budget_tokens))
                if idx == 0:
                    l1_block = "(First session of paper — Disk is empty.)"
                    l1_toks = 0
                else:
                    d_before = get_thread_cost_usd()
                    t_before = get_thread_input_tokens()
                    mmu.page_directory_shortlist(
                        user_prompt, top_k_runs=6, max_promoted_events=120, min_prob=0.12, mutate_ram=False
                    )
                    l1 = mmu.assemble_l1(user_prompt, budget_tokens=budget_tokens, mutate_ram=False)
                    dec_cost += max(0.0, get_thread_cost_usd() - d_before)
                    dec_toks += max(0, get_thread_input_tokens() - t_before)
                    l1_block = l1.render_prompt_block()
                    l1_toks = l1.total_tokens

                pred, extra_toks, c, pt, ct, _fr = _solve_ck_step(
                    chat_client,
                    solver_model,
                    mmu,
                    l1_block,
                    user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                solver_cost += c
                solver_pt += pt
                solver_ct += ct
                mem_toks = l1_toks + extra_toks

                # Immutable verbatim Disk write ($0.00 write LLM cost)
                run = store.start_run(f"session_{idx + 1}: {q[:90]}")
                if bg_str:
                    ev_bg = store.append_event(run.run_id, EventKind.USER_MESSAGE, f"[Session {idx + 1} Background]\n{bg_str}")
                    store.save_axes(
                        IntrinsicAxes(
                            event_id=ev_bg.id,
                            epistemic_kind=EpistemicKind.FACT,
                            authority=AuthorityKind.USER_EXPLICIT,
                            scope=ScopeKind.GLOBAL,
                            reconstructibility=0.05,
                            state_delta=0.85,
                            in_ram=False,
                            last_accessed_run=run.run_id,
                            access_count=0,
                        )
                    )
                ev_q = store.append_event(run.run_id, EventKind.USER_MESSAGE, f"[Session {idx + 1} Question]\n{q}")
                store.save_axes(
                    IntrinsicAxes(
                        event_id=ev_q.id,
                        epistemic_kind=EpistemicKind.FACT,
                        authority=AuthorityKind.USER_EXPLICIT,
                        scope=ScopeKind.SUBSYSTEM,
                        reconstructibility=0.05,
                        state_delta=0.80,
                        in_ram=False,
                        last_accessed_run=run.run_id,
                        access_count=0,
                    )
                )
                ev_a = store.append_event(run.run_id, EventKind.ASSISTANT_TEXT, f"[Session {idx + 1} Derived Solution]\n{pred}")
                store.save_axes(
                    IntrinsicAxes(
                        event_id=ev_a.id,
                        epistemic_kind=EpistemicKind.FACT,
                        authority=AuthorityKind.AGENT_UNCONFIRMED,
                        scope=ScopeKind.SUBSYSTEM,
                        reconstructibility=0.10,
                        state_delta=0.85,
                        in_ram=False,
                        last_accessed_run=run.run_id,
                        access_count=0,
                    )
                )
                store.finish_run(run.run_id)

            if not pred:
                empty_steps += 1
            mem_tokens_list.append(mem_toks)
            is_ok, _jraw, jc = _official_memoryarena_judge(
                chat_client, query=q, prediction=pred, ground_truth=str(gt)
            )
            judge_cost += jc
            step_labels.append(is_ok)

        n_steps = len(step_labels)
        c_steps = sum(step_labels)
        return PaperArmResult(
            arm=arm,
            paper_name=paper_name,
            num_steps=n_steps,
            correct_steps=c_steps,
            progress_score=round(c_steps / max(1, n_steps), 4),
            final_step_correct=bool(step_labels[-1]) if step_labels else False,
            step_labels=step_labels,
            avg_memory_tokens=round(sum(mem_tokens_list) / max(1, len(mem_tokens_list)), 1),
            write_cost_usd=round(write_cost, 6),
            decisions_cost_usd=round(dec_cost, 6),
            solver_cost_usd=round(solver_cost, 6),
            judge_cost_usd=round(judge_cost, 6),
            decisions_input_tokens=dec_toks,
            solver_billed_prompt_tokens=solver_pt,
            solver_completion_tokens=solver_ct,
            empty_steps=empty_steps,
            empty_compactions=empty_compactions,
        )
    finally:
        if store is not None:
            store.close()


def _summarize_arm(rows: list[dict[str, Any]], *, expected_papers: int, failed_count: int = 0) -> dict[str, Any]:
    n = len(rows)
    empty_steps = sum(int(r.get("empty_steps") or 0) for r in rows)
    empty_comp = sum(int(r.get("empty_compactions") or 0) for r in rows)
    if not rows:
        return {
            "n_total": 0,
            "expected_questions": expected_papers,
            "empty_count": 0,
            "empty_compactions": 0,
            "failed_count": failed_count,
            "complete": (failed_count == 0 and expected_papers == 0),
            "final_passrate_pct": 0.0,
            "avg_progress_pct": 0.0,
            "avg_memory_tokens": 0.0,
            "write_cost_usd": 0.0,
            "decisions_cost_usd": 0.0,
            "solver_cost_usd": 0.0,
            "judge_cost_usd": 0.0,
        }
    return {
        "n_total": n,
        "expected_questions": expected_papers,
        "empty_count": empty_steps,
        "empty_compactions": empty_comp,
        "failed_count": failed_count,
        "complete": (failed_count == 0 and n >= expected_papers),
        "final_passrate_pct": round(100.0 * sum(1 for r in rows if r["final_step_correct"]) / n, 2),
        "avg_progress_pct": round(100.0 * sum(float(r["progress_score"]) for r in rows) / n, 2),
        "avg_memory_tokens": round(sum(float(r["avg_memory_tokens"]) for r in rows) / n, 1),
        "write_cost_usd": round(sum(float(r["write_cost_usd"]) for r in rows), 4),
        "decisions_cost_usd": round(sum(float(r["decisions_cost_usd"]) for r in rows), 4),
        "solver_cost_usd": round(sum(float(r["solver_cost_usd"]) for r in rows), 4),
        "judge_cost_usd": round(sum(float(r["judge_cost_usd"]) for r in rows), 4),
    }


def main() -> None:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Official MemoryArena (ICML 2026) Multi-Session Formal Reasoning Benchmark")
    p.add_argument("--jsonl", type=Path, default=Path("data/memory_arena/formal_reasoning_phys.jsonl"))
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--solver", default="openai/gpt-6-luna")
    p.add_argument("--decision-model", default="google/gemini-decision-2")
    p.add_argument("--budget", type=int, default=MMUConfig().l1_budget_tokens)
    p.add_argument("--compaction-words", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--arms", default="NO_MEMORY,LLM_COMPACTION,COGNITIVE_KERNEL")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--allow-dirty", action="store_true", help="Allow running on a dirty git working tree (local dev only)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    git_sha, git_dirty = ensure_clean_git_tree(allow_dirty=args.allow_dirty)
    dataset_sha256 = sha256_files([args.jsonl])
    papers = [json.loads(line) for line in args.jsonl.read_text(encoding="utf-8").splitlines() if line.strip()][: args.limit]
    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    tot_sub = sum(len(x["questions"]) for x in papers)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "benchmark": "MemoryArena",
        "source": "ZexueHe/MemoryArena",
        "config": {
            "git_commit": git_sha,
            "git_dirty": git_dirty,
            "dataset": str(args.jsonl),
            "dataset_sha256": dataset_sha256,
            "solver_prompt_sha256": sha256_text(_BASE_SOLVER_SYSTEM),
            "solver_model": args.solver,
            "decision_model": args.decision_model,
            "judge_model": _OFFICIAL_JUDGE_MODEL,
            "budget_tokens": args.budget,
            "compaction_words": args.compaction_words,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "limit": args.limit,
            "expected_papers": len(papers),
            "arms": list(arms),
            "mmu_config": asdict(MMUConfig(l1_budget_tokens=args.budget)),
        },
        "arms": {arm: {"results": [], "summary": {}} for arm in arms},
    }

    done_keys: set[tuple[str, str]] = set()
    if args.out.exists():
        loaded = json.loads(args.out.read_text(encoding="utf-8"))
        validate_resume_config(
            loaded.get("config"),
            state["config"],
            checked_keys=(
                "git_commit",
                "git_dirty",
                "dataset_sha256",
                "solver_prompt_sha256",
                "solver_model",
                "decision_model",
                "judge_model",
                "budget_tokens",
                "compaction_words",
                "temperature",
                "max_tokens",
                "limit",
                "expected_papers",
                "mmu_config",
            ),
            out_path=args.out,
        )
        merged = dict(loaded.get("arms") or {})
        for arm in arms:
            merged.setdefault(arm, {"results": [], "summary": {}})
            for row in merged[arm].get("results", []):
                done_keys.add((arm, str(row["paper_name"])))
        state["arms"] = merged
        state["config"]["arms"] = sorted(merged.keys())

    print(
        f"=== OFFICIAL MemoryArena (ICML 2026) | {args.jsonl.name} | {len(papers)} papers ({tot_sub} sessions) | "
        f"solver={args.solver} | dec={args.decision_model} | judge={_OFFICIAL_JUDGE_MODEL} ===",
        flush=True,
    )

    dec_provider = OpenRouterDecisionsProvider(model=args.decision_model) if "COGNITIVE_KERNEL" in arms else None
    chat_client = OpenRouterChatClient(timeout_seconds=120.0)
    tasks = [(arm, paper) for paper in papers for arm in arms if (arm, str(paper["paper_name"])) not in done_keys]

    lock = threading.Lock()
    failed_by_arm: dict[str, int] = {arm: 0 for arm in arms}
    completed_tasks = len(done_keys)
    total_tasks = len(papers) * len(arms)
    t0 = time.perf_counter()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = {
                pool.submit(
                    _run_paper_arm,
                    arm,
                    paper,
                    dec_provider=dec_provider,
                    chat_client=chat_client,
                    solver_model=args.solver,
                    budget_tokens=args.budget,
                    compaction_words=args.compaction_words,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                ): (arm, str(paper["paper_name"]))
                for arm, paper in tasks
            }
            for fut in concurrent.futures.as_completed(futs):
                arm_k, pnm = futs[fut]
                try:
                    r = fut.result()
                except Exception as exc:  # noqa: BLE001
                    failed_by_arm[arm_k] = failed_by_arm.get(arm_k, 0) + 1
                    print(f"[ERROR] {arm_k} paper={pnm}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                    continue
                with lock:
                    completed_tasks += 1
                    state["arms"][r.arm]["results"].append(asdict(r))
                    state["arms"][r.arm]["summary"] = _summarize_arm(
                        state["arms"][r.arm]["results"],
                        expected_papers=len(papers),
                        failed_count=failed_by_arm.get(r.arm, 0),
                    )
                    args.out.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(
                        f"[{completed_tasks:2d}/{total_tasks}] {r.arm:16s} | paper={r.paper_name:12s} | "
                        f"steps={r.correct_steps}/{r.num_steps} (fin={'Y' if r.final_step_correct else 'N'}) | "
                        f"mem={r.avg_memory_tokens:.0f}t | w=${r.write_cost_usd:.4f} d=${r.decisions_cost_usd:.4f} s=${r.solver_cost_usd:.4f}",
                        flush=True,
                    )
    finally:
        if dec_provider is not None:
            dec_provider.close()
        chat_client.close()

    for arm in arms:
        state["arms"][arm]["summary"] = _summarize_arm(
            state["arms"][arm]["results"],
            expected_papers=len(papers),
            failed_count=failed_by_arm.get(arm, 0),
        )
    args.out.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n================ OFFICIAL MemoryArena REPORT: {args.jsonl.name} ({len(papers)} papers, {tot_sub} sessions) ================")
    for arm in arms:
        s = state["arms"][arm]["summary"]
        print(
            f"  {arm:17s}: FinalPass={s['final_passrate_pct']:5.1f}% | AvgProgress={s['avg_progress_pct']:5.1f}% | "
            f"AvgMemTok={s['avg_memory_tokens']:5.0f} | EmptySteps={s['empty_count']} | "
            f"Write=${s['write_cost_usd']:.3f} Dec=${s['decisions_cost_usd']:.3f} "
            f"Solver=${s['solver_cost_usd']:.3f} Judge=${s['judge_cost_usd']:.3f}"
        )
    print(f"\nElapsed: {time.perf_counter()-t0:.1f}s | Saved -> {args.out}")


if __name__ == "__main__":
    main()
