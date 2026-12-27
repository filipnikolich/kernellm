"""Official MemoryAgentBench (ICLR 2026) Benchmark Runner for KerneLLM.

Dataset: ai-hyz/MemoryAgentBench (`data/memory_agent_bench/*.parquet`).
Metrics: Exact official deterministic `substring_exact_match_score`, `drqa_exact_match_score`,
         and `f1_score` (from `HUST-AI-HYZ/MemoryAgentBench/utils/eval_other_utils.py`) —
         ZERO LLM-as-judge subjectivity!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import re
import string
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

try:
    from benchmarks._harness_common import (
        GENERIC_MEMORY_READER_SYSTEM,
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        json_path_for_prefix,
        sha256_files,
        sha256_text,
        strip_json_suffix,
        validate_resume_config,
    )
    from benchmarks.longmemeval_official import _load_dotenv
except ImportError:
    from _harness_common import (  # type: ignore[no-redef]
        GENERIC_MEMORY_READER_SYSTEM,
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        json_path_for_prefix,
        sha256_files,
        sha256_text,
        strip_json_suffix,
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


# ---------------------------------------------------------------------------
# Exact official MemoryAgentBench deterministic metrics (eval_other_utils.py)
# ---------------------------------------------------------------------------


def normalize_answer(answer_text: str) -> str:
    text = str(answer_text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1_score(prediction: str, ground_truth: str) -> float:
    np_str = normalize_answer(prediction)
    ng_str = normalize_answer(ground_truth)
    special = {"yes", "no", "noanswer"}
    if (np_str in special or ng_str in special) and np_str != ng_str:
        return 0.0
    p_toks = np_str.split()
    g_toks = ng_str.split()
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return (2 * prec * rec) / (prec + rec)


def drqa_exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def substring_exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(ground_truth) in normalize_answer(prediction)


def metric_max_over_gts(fn: Any, pred: str, gts: Any) -> float:
    if isinstance(gts, str):
        gt_list = [gts]
    elif gts and isinstance(gts[0], list):
        gt_list = [str(g) for sub in gts for g in sub]
    else:
        gt_list = [str(g) for g in gts]
    return float(max(fn(pred, g) for g in gt_list))


# ---------------------------------------------------------------------------
# Deterministic Disk Ingestion (Zero LLM prose, $0.00 write cost)
# ---------------------------------------------------------------------------


def _chunk_context_to_blocks(context: str, max_block_chars: int = 720) -> list[str]:
    """Deterministically pack lines/paragraphs into verbatim blocks <= max_block_chars."""
    lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
    blocks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lines:
        if len(ln) > max_block_chars:
            if cur:
                blocks.append("\n".join(cur))
                cur, cur_len = [], 0
            for start in range(0, len(ln), max_block_chars):
                blocks.append(ln[start : start + max_block_chars])
            continue
        if cur and cur_len + len(ln) + 1 > max_block_chars:
            blocks.append("\n".join(cur))
            cur, cur_len = [], 0
        cur.append(ln)
        cur_len += len(ln) + 1
    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _ingest_mab_disk(context: str, *, blocks_per_run: int = 5) -> tuple[KernelStore, int, int]:
    """Ingest a MemoryAgentBench context immutably onto Disk with exact sequential ordering."""
    blocks = _chunk_context_to_blocks(context, max_block_chars=720)
    store = KernelStore(":memory:")
    total_tokens = 0
    run_idx = 0
    for start in range(0, len(blocks), blocks_per_run):
        run_idx += 1
        chunk = blocks[start : start + blocks_per_run]
        run = store.start_run(f"page_{run_idx} (blocks {start + 1}-{start + len(chunk)})")
        for blk in chunk:
            ev = store.append_event(run.run_id, EventKind.USER_MESSAGE, blk)
            total_tokens += ev.token_count
            store.save_axes(
                IntrinsicAxes(
                    event_id=ev.id,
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
        store.finish_run(run.run_id)
    return store, total_tokens, run_idx


# Neutral shared reader prompt plus format line required by deterministic EM extraction (identical across arms).
_MAB_SYSTEM = (
    f"{GENERIC_MEMORY_READER_SYSTEM}\n"
    "5. Output your concise final answer prefixed with `Answer: `."
)

_MAB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "recall_events",
            "description": "Fetch exact VERBATIM blocks from cold Disk for integer event IDs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Integer event IDs to fetch verbatim (max 12 per call).",
                    }
                },
                "required": ["event_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory_disk",
            "description": "Search cold Disk blocks by keywords or entity name and return matching verbatim blocks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Plain keywords or entity name (do NOT use Boolean OR/AND operators).",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


@dataclass
class MABQuestionResult:
    source: str
    q_idx: int
    question: str
    ground_truths: list[str]
    raw_output: str
    parsed_answer: str
    sub_em: bool
    em: bool
    f1: float
    raw_context_tokens: int
    l1_tokens: int
    extra_recall_tokens: int
    total_context_tokens: int
    compression_ratio: float
    recalls: list[int]
    searches: list[str]
    dir_ms: float
    l2_ms: float
    reader_ms: float
    decisions_cost_usd: float
    reader_cost_usd: float
    write_cost_usd: float = 0.0
    decisions_input_tokens: int = 0
    reader_billed_prompt_tokens: int = 0
    reader_completion_tokens: int = 0
    finish_reason: str | None = None
    empty_error: bool = False
    empty_retries: int = 0


def _parse_answer(text: str) -> str:
    m = re.search(r"Answer\s*:\s*(.+?)(?:\n|$)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().strip("*").strip()
    first = text.strip().splitlines()[0] if text.strip() else ""
    return first.strip()


def _run_mab_reader(
    chat_client: OpenRouterChatClient,
    reader_model: str,
    mmu: CognitiveMMU,
    l1_text: str,
    question: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    max_tool_rounds: int = 6,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{_MAB_SYSTEM}\n\n{l1_text}"},
        {"role": "user", "content": f"Question: {question}"},
    ]
    recalled_ids: list[int] = []
    disk_queries: list[str] = []
    recalled_blocks: list[str] = []
    extra_tokens = 0
    total_cost = 0.0
    billed_pt = 0
    billed_ct = 0
    finish_reason: str | None = None
    empty_retries = 0
    t0 = time.perf_counter()

    for round_idx in range(max_tool_rounds + 1):
        is_final = round_idx >= max_tool_rounds
        if is_final:
            messages.append(
                {
                    "role": "user",
                    "content": "Tool limit reached. Do NOT call any tools. Give your final `Answer: ...` now.",
                }
            )
            msg, cost, pt, ct, finish_reason, empty_retries = chat_final_with_empty_retry(
                chat_client,
                model=reader_model,
                messages=messages,
                tools=_MAB_TOOLS,
                tool_choice="none",
                temperature=temperature,
                max_tokens=max_tokens,
                max_empty_retries=2,
            )
        else:
            msg, cost, pt, ct = chat_client.chat(
                model=reader_model,
                messages=messages,
                tools=_MAB_TOOLS,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
            )
            finish_reason = msg.get("_finish_reason")
        total_cost += cost
        billed_pt += pt
        billed_ct += ct
        tool_calls = [] if is_final else (msg.get("tool_calls") or [])
        if not tool_calls:
            content = str(msg.get("content") or "").strip()
            if content:
                return {
                    "raw_output": content,
                    "recalls": recalled_ids,
                    "searches": disk_queries,
                    "extra_tokens": extra_tokens,
                    "reader_cost_usd": total_cost,
                    "reader_billed_prompt_tokens": billed_pt,
                    "reader_completion_tokens": billed_ct,
                    "reader_ms": (time.perf_counter() - t0) * 1000.0,
                    "finish_reason": finish_reason,
                    "empty_retries": empty_retries,
                }
            break

        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
        for tc in tool_calls:
            tc_id = tc.get("id", f"call_{round_idx}")
            fn = tc.get("function") or {}
            fname = fn.get("name", "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:  # noqa: BLE001
                args = {}

            if fname == "recall_events":
                clean_ids = []
                for x in (args.get("event_ids") or [])[:12]:
                    try:
                        clean_ids.append(int(x))
                    except (TypeError, ValueError):
                        pass
                recalled_ids.extend(clean_ids)
                evs = mmu.recall(clean_ids)
                if not evs:
                    tool_out = "No events found."
                else:
                    tool_out = "\n\n".join(
                        f"[RECALLED VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content[:3000]}" for ev in evs
                    )
                    recalled_blocks.append(tool_out)
            elif fname == "search_memory_disk":
                q = str(args.get("query") or "").strip()
                disk_queries.append(q)
                hits = mmu.store.search_disk(q, limit=8) if q else []
                if not hits:
                    tool_out = "No matching Disk blocks."
                else:
                    hits_chrono = sorted(hits, key=lambda e: e.id)
                    tool_out = "\n\n".join(
                        f"[DISK HIT {ev.handle} run_{ev.run_id}]\n{ev.content}" for ev in hits_chrono
                    )
                    recalled_blocks.append(tool_out)
            else:
                tool_out = f"Unknown tool: {fname}"

            extra_tokens += estimate_tokens(tool_out)
            messages.append({"role": "tool", "tool_call_id": tc_id, "name": fname, "content": tool_out})

    fallback_ctx = l1_text
    if recalled_blocks:
        fallback_ctx += "\n\n=== RECALLED DISK BLOCKS ===\n" + "\n\n".join(recalled_blocks[-6:])
    f_msg, f_cost, fpt, fct, finish_reason, empty_retries = chat_final_with_empty_retry(
        chat_client,
        model=reader_model,
        messages=[
            {"role": "system", "content": f"{_MAB_SYSTEM}\n\n{fallback_ctx}"},
            {"role": "user", "content": f"Question: {question}"},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        max_empty_retries=2,
    )
    total_cost += f_cost
    billed_pt += fpt
    billed_ct += fct
    return {
        "raw_output": str(f_msg.get("content") or "").strip(),
        "recalls": recalled_ids,
        "searches": disk_queries,
        "extra_tokens": extra_tokens,
        "reader_cost_usd": total_cost,
        "reader_billed_prompt_tokens": billed_pt,
        "reader_completion_tokens": billed_ct,
        "reader_ms": (time.perf_counter() - t0) * 1000.0,
        "finish_reason": finish_reason,
        "empty_retries": empty_retries,
    }


def _eval_one_question(
    *,
    source: str,
    q_idx: int,
    question: str,
    gts: list[str],
    context: str,
    dec_provider: OpenRouterDecisionsProvider,
    chat_client: OpenRouterChatClient,
    reader_model: str,
    top_k_runs: int,
    budget_tokens: int,
    temperature: float,
    mode: str = "ck",
) -> MABQuestionResult:
    store, raw_toks, _n_runs = _ingest_mab_disk(context, blocks_per_run=5)
    try:
        cfg = MMUConfig(l1_budget_tokens=budget_tokens)
        mmu = CognitiveMMU(store=store, provider=dec_provider, config=cfg)

        if mode == "bm25_agentic":
            t_dir0 = time.perf_counter()
            hits = store.search_disk(question, limit=40)
            lines = ["=== ACTIVE L1 CACHE (BM25 INITIAL RETRIEVAL) ==="]
            used = estimate_tokens(lines[0])
            picked = []
            for ev in hits:
                line = f"[VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content}"
                lt = estimate_tokens(line)
                if used + lt <= budget_tokens:
                    picked.append((ev.id, line))
                    used += lt
            picked.sort(key=lambda pair: pair[0])
            l1_block = "\n\n".join([lines[0], *(ln for _, ln in picked)])
            l1_toks = used
            dir_ms = (time.perf_counter() - t_dir0) * 1000.0
            l2_ms = 0.0
            dec_cost = 0.0
            dec_toks = 0
        else:
            dec_before = get_thread_cost_usd()
            tok_before = get_thread_input_tokens()
            t_dir0 = time.perf_counter()
            mmu.page_directory_shortlist(
                question,
                top_k_runs=top_k_runs,
                max_promoted_events=max(top_k_runs * 6, 120),
                min_prob=0.12,
                include_assistant_snippets=False,
                mutate_ram=False,
            )
            dir_ms = (time.perf_counter() - t_dir0) * 1000.0

            l1 = mmu.assemble_l1(question, budget_tokens=budget_tokens, mutate_ram=False)
            dec_cost = max(0.0, get_thread_cost_usd() - dec_before)
            dec_toks = max(0, get_thread_input_tokens() - tok_before)
            l1_block = l1.render_prompt_block()
            l1_toks = l1.total_tokens
            l2_ms = l1.mmu_latency_ms

        rdr = _run_mab_reader(
            chat_client,
            reader_model,
            mmu,
            l1_block,
            question,
            temperature=temperature,
        )
        raw_out = rdr["raw_output"]
        empty_error = not bool(raw_out.strip())
        if empty_error:
            parsed = ""
            sub_em = False
            em = False
            f1 = 0.0
        else:
            parsed = _parse_answer(raw_out)
            sub_em = bool(metric_max_over_gts(substring_exact_match_score, parsed, gts)) or bool(
                metric_max_over_gts(substring_exact_match_score, raw_out, gts)
            )
            em = bool(metric_max_over_gts(drqa_exact_match_score, parsed, gts))
            f1 = metric_max_over_gts(f1_score, parsed, gts)
        tot_ctx = l1_toks + rdr["extra_tokens"]
        return MABQuestionResult(
            source=source,
            q_idx=q_idx,
            question=question,
            ground_truths=gts,
            raw_output=raw_out,
            parsed_answer=parsed,
            sub_em=sub_em,
            em=em,
            f1=round(f1, 4),
            raw_context_tokens=raw_toks,
            l1_tokens=l1_toks,
            extra_recall_tokens=rdr["extra_tokens"],
            total_context_tokens=tot_ctx,
            compression_ratio=round(raw_toks / max(1, tot_ctx), 1),
            recalls=rdr["recalls"],
            searches=rdr["searches"],
            dir_ms=round(dir_ms, 1),
            l2_ms=round(l2_ms, 1),
            reader_ms=round(rdr["reader_ms"], 1),
            decisions_cost_usd=round(dec_cost, 6),
            reader_cost_usd=round(rdr["reader_cost_usd"], 6),
            write_cost_usd=0.0,
            decisions_input_tokens=dec_toks,
            reader_billed_prompt_tokens=rdr["reader_billed_prompt_tokens"],
            reader_completion_tokens=rdr["reader_completion_tokens"],
            finish_reason=rdr["finish_reason"],
            empty_error=empty_error,
            empty_retries=rdr["empty_retries"],
        )
    finally:
        store.close()


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main() -> None:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Official MemoryAgentBench (ICLR 2026) Runner")
    p.add_argument("--parquet", type=Path, required=True)
    p.add_argument("--source", required=True, help="Exact metadata.source (e.g. factconsolidation_mh_64k)")
    p.add_argument("--limit", type=int, default=100, help="Number of questions to evaluate (default 100 = full row)")
    p.add_argument("--reader", default="openai/gpt-6-luna")
    p.add_argument("--decision-model", default="google/gemini-decision-2")
    p.add_argument("--top-k-runs", type=int, default=8)
    p.add_argument("--budget", type=int, default=MMUConfig().l1_budget_tokens)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--mode", choices=("ck", "bm25_agentic"), default="ck")
    p.add_argument("--allow-dirty", action="store_true", help="Allow running on a dirty git working tree (local dev only)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    git_sha, git_dirty = ensure_clean_git_tree(allow_dirty=args.allow_dirty)
    dataset_sha256 = sha256_files([args.parquet])

    tbl = pq.read_table(args.parquet)
    row_idx = None
    for i in range(tbl.num_rows):
        meta = tbl["metadata"][i].as_py()
        if isinstance(meta, dict) and meta.get("source") == args.source:
            row_idx = i
            break
    if row_idx is None:
        raise ValueError(f"Source '{args.source}' not found in {args.parquet}")

    context = str(tbl["context"][row_idx].as_py())
    questions = list(tbl["questions"][row_idx].as_py())[: args.limit]
    answers = list(tbl["answers"][row_idx].as_py())[: args.limit]

    out_base = strip_json_suffix(args.out)
    json_path = json_path_for_prefix(out_base)
    meta_path = Path(f"{out_base}.meta.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    current_meta: dict[str, Any] = {
        "benchmark": "MemoryAgentBench",
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "dataset": str(args.parquet),
        "dataset_sha256": dataset_sha256,
        "reader_prompt_sha256": sha256_text(_MAB_SYSTEM),
        "source": args.source,
        "mode": args.mode,
        "reader_model": args.reader,
        "decision_model": args.decision_model,
        "top_k_runs": args.top_k_runs,
        "budget_tokens": args.budget,
        "temperature": args.temperature,
        "limit": args.limit,
        "expected_questions": len(questions),
        "mmu_config": asdict(MMUConfig(l1_budget_tokens=args.budget)),
    }

    completed: dict[int, MABQuestionResult] = {}
    if json_path.exists():
        prev_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
        validate_resume_config(
            prev_meta,
            current_meta,
            checked_keys=(
                "git_commit",
                "git_dirty",
                "dataset_sha256",
                "reader_prompt_sha256",
                "source",
                "mode",
                "reader_model",
                "decision_model",
                "top_k_runs",
                "budget_tokens",
                "temperature",
                "limit",
                "expected_questions",
                "mmu_config",
            ),
            out_path=json_path,
        )
        for rec in json.loads(json_path.read_text(encoding="utf-8")):
            completed[rec["q_idx"]] = MABQuestionResult(**rec)

    pending = [i for i in range(len(questions)) if i not in completed]
    print(
        f"=== OFFICIAL MemoryAgentBench | source={args.source} | ctx~{len(context)//4:,} tok | "
        f"total={len(questions)} | cached={len(completed)} | pending={len(pending)} | "
        f"reader={args.reader} | dec={args.decision_model} | mode={args.mode} ===",
        flush=True,
    )

    dec_provider = OpenRouterDecisionsProvider(model=args.decision_model)
    chat_client = OpenRouterChatClient(timeout_seconds=120.0)
    lock = threading.Lock()
    failed_count = 0
    t0 = time.perf_counter()

    def _ordered() -> list[MABQuestionResult]:
        return [completed[i] for i in range(len(questions)) if i in completed]

    def _save_meta(ordered_now: list[MABQuestionResult]) -> None:
        emp = sum(1 for r in ordered_now if r.empty_error or not r.raw_output.strip())
        meta_path.write_text(
            json.dumps(
                {
                    **current_meta,
                    "completed_questions": len(ordered_now),
                    "empty_count": emp,
                    "failed_count": failed_count,
                    "complete": (failed_count == 0 and len(ordered_now) >= len(questions)),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    _save_meta(_ordered())

    try:
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = {
                    pool.submit(
                        _eval_one_question,
                        source=args.source,
                        q_idx=i,
                        question=str(questions[i]),
                        gts=[str(x) for x in (answers[i] if isinstance(answers[i], list) else [answers[i]])],
                        context=context,
                        dec_provider=dec_provider,
                        chat_client=chat_client,
                        reader_model=args.reader,
                        top_k_runs=args.top_k_runs,
                        budget_tokens=args.budget,
                        temperature=args.temperature,
                        mode=args.mode,
                    ): i
                    for i in pending
                }
                for fut in concurrent.futures.as_completed(futs):
                    qi = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as err:  # noqa: BLE001
                        failed_count += 1
                        print(f"[ERROR] q#{qi}: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
                        continue
                    with lock:
                        completed[res.q_idx] = res
                        ordered = _ordered()
                        json_path.write_text(
                            json.dumps([asdict(r) for r in ordered], indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        _save_meta(ordered)
                        sub_acc = sum(1 for r in ordered if r.sub_em) / len(ordered)
                        em_acc = sum(1 for r in ordered if r.em) / len(ordered)
                        sys_usd = sum(r.decisions_cost_usd + r.reader_cost_usd for r in ordered)
                        print(
                            f"[{len(ordered):3d}/{len(questions)}] q#{res.q_idx:03d} | "
                            f"{'PASS' if res.sub_em else 'FAIL'} (EM={int(res.em)} F1={res.f1:.2f}) | "
                            f"Tok={res.total_context_tokens:4d} ({res.compression_ratio:5.1f}x) | "
                            f"Srch={len(res.searches)} | SubEM={sub_acc:5.1%} EM={em_acc:5.1%} | "
                            f"Sys$={sys_usd:.3f} | A={res.parsed_answer[:28]!r} vs GT={res.ground_truths[0][:28]!r}",
                            flush=True,
                        )
    finally:
        dec_provider.close()
        chat_client.close()

    ordered = _ordered()
    json_path.write_text(json.dumps([asdict(r) for r in ordered], indent=2, ensure_ascii=False), encoding="utf-8")
    _save_meta(ordered)

    n = len(ordered)
    n_sub = sum(1 for r in ordered if r.sub_em)
    n_em = sum(1 for r in ordered if r.em)
    avg_f1 = sum(r.f1 for r in ordered) / max(1, n)
    lo, hi = _wilson_ci(n_sub, n)
    dec_usd = sum(r.decisions_cost_usd for r in ordered)
    rdr_usd = sum(r.reader_cost_usd for r in ordered)
    avg_ctx = sum(r.total_context_tokens for r in ordered) / max(1, n)
    avg_raw = sum(r.raw_context_tokens for r in ordered) / max(1, n)
    avg_comp = sum(r.compression_ratio for r in ordered) / max(1, n)

    print(f"\n================ OFFICIAL MemoryAgentBench REPORT: {args.source} (N={n}) ================")
    print(f"  Substring EM (official):  {n_sub}/{n} ({n_sub/max(1,n):.2%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}])")
    print(f"  Exact Match (EM):         {n_em}/{n} ({n_em/max(1,n):.2%})")
    print(f"  Token F1:                 {avg_f1:.2%}")
    print(f"  Mean Context Tokens:      {avg_ctx:,.0f} vs {avg_raw:,.0f} raw ({avg_comp:.1f}x compression)")
    print(f"  EXACT USD COST:           Write=$0.0000 | Decisions=${dec_usd:.4f} | Reader=${rdr_usd:.4f} | Total=${dec_usd+rdr_usd:.4f}")
    print(f"  Elapsed: {time.perf_counter()-t0:.1f}s | Saved: {json_path}")


if __name__ == "__main__":
    main()
