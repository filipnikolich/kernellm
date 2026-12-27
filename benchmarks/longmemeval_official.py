"""Official LongMemEval (S & M) Benchmark Runner via OpenRouter.

Uses ONE OpenRouter API key (`OPENROUTER_API_KEY`) for the entire pipeline:
  1. Write-time LLM cost: $0.00 (immutable Disk ingestion + 0ms deterministic indexing)
  2. Level-1 Page Directory + Level-2 Page Table MMU:
       `google/gemini-decision-2` via OpenRouter `/api/v1/decisions`
       (0% vector embeddings, 0% LLM-generated prose)
  3. Level-3 Agentic Reader with live `recall_events` & deterministic IDF-weighted
       `search_memory_disk` Disk fallback:
       Any OpenRouter chat model (e.g. `google/gemini-3.8-flash`, `openai/gpt-4o-2024-08-06`).
       Supports `--mode ck | keyword_only | full_context` for controlled internal ablations
       using the exact same reader and system prompt.
  4. Official Leaderboard Judge:
       Exact unmodified `get_anscheck_prompt` loaded directly from
       `data/official_longmemeval/evaluate_qa.py` (xiaowu0162/LongMemEval) evaluated with
       `openai/gpt-4o-2024-08-06` (`temperature=0`, `max_tokens=10`).

Outputs:
  - `<out>.json`: full per-question telemetry + exact USD costs from OpenRouter `usage.cost`
  - `<out>.hyp.jsonl`: official LongMemEval hypothesis file
  - `<out>.hyp.jsonl.eval-results-gpt-4o`: official eval-results compatible with `print_qa_metrics.py`
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import math
import os
import random
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx

try:
    from benchmarks._harness_common import (
        GENERIC_FULLCTX_SYSTEM,
        GENERIC_MEMORY_READER_SYSTEM,
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        json_path_for_prefix,
        sha256_files,
        sha256_text,
        strip_json_suffix,
        validate_resume_config,
    )
except ImportError:
    from _harness_common import (  # type: ignore[no-redef]
        GENERIC_FULLCTX_SYSTEM,
        GENERIC_MEMORY_READER_SYSTEM,
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        json_path_for_prefix,
        sha256_files,
        sha256_text,
        strip_json_suffix,
        validate_resume_config,
    )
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


def _ingest_longmemeval_disk(item: dict[str, Any]) -> tuple[KernelStore, int]:
    """Load all haystack sessions immutably onto SQLite Disk with exact session dates."""
    store = KernelStore(":memory:")
    dates = item["haystack_dates"]
    sessions = item["haystack_sessions"]
    total_tokens = 0

    for s_idx, (s_date, sess) in enumerate(zip(dates, sessions), start=1):
        run = store.start_run(f"session_{s_idx} ({s_date})")
        for turn in sess:
            role = turn.get("role", "user")
            text = str(turn.get("content", "")).strip()
            if not text:
                continue
            stamped = f"[DATE: {s_date} | session_{s_idx} | {role}]\n{text}"
            kind = EventKind.USER_MESSAGE if role == "user" else EventKind.ASSISTANT_TEXT
            ev = store.append_event(run.run_id, kind, stamped)
            total_tokens += ev.token_count
            store.save_axes(
                IntrinsicAxes(
                    event_id=ev.id,
                    epistemic_kind=EpistemicKind.FACT,
                    authority=AuthorityKind.USER_EXPLICIT if role == "user" else AuthorityKind.AGENT_UNCONFIRMED,
                    scope=ScopeKind.SUBSYSTEM,
                    reconstructibility=0.05 if role == "user" else 0.30,
                    state_delta=0.80,
                    in_ram=False,
                    last_accessed_run=run.run_id,
                    access_count=0,
                )
            )
        store.finish_run(run.run_id)
    return store, total_tokens

_OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
_OFFICIAL_EVAL_SCRIPT = Path("data/official_longmemeval/evaluate_qa.py")
_OFFICIAL_JUDGE_MODEL = "openai/gpt-4o-2024-08-06"

_LME_SYSTEM = GENERIC_MEMORY_READER_SYSTEM
_LME_SYSTEM_FULLCTX = GENERIC_FULLCTX_SYSTEM

_RECALL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "recall_events",
            "description": (
                "Fetch exact VERBATIM content from cold Disk memory for one or more integer event IDs "
                "(e.g. from [POINTER evt_42] pass [42])."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "event_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Integer event IDs to fetch verbatim (max 10 per call).",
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
            "description": (
                "Search cold Disk history by keywords/entities and return deterministic POINTER handles "
                "with event IDs that can then be fetched via recall_events."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords, names, dates, or entities to search in cold Disk.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


def _load_dotenv() -> None:
    if os.environ.get("OPENROUTER_API_KEY"):
        return
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("OPENROUTER_API_KEY="):
            os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
            return


def _load_official_anscheck_prompt_fn(script_path: Path = _OFFICIAL_EVAL_SCRIPT):
    """Extract and load the unmodified `get_anscheck_prompt` from official `evaluate_qa.py`."""
    if not script_path.exists():
        raise FileNotFoundError(
            f"Official LongMemEval script missing at {script_path}. "
            "Download from xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py."
        )
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_anscheck_prompt"]
    if not fn_nodes:
        raise RuntimeError(f"`get_anscheck_prompt` not found in {script_path}")
    mod = ast.Module(body=fn_nodes, type_ignores=[])
    ns: dict[str, Any] = {}
    exec(compile(mod, str(script_path), "exec"), ns)
    return ns["get_anscheck_prompt"]


@dataclass
class OfficialLMEResult:
    question_id: str
    question_type: str
    is_abstention: bool
    question_date: str
    question: str
    ground_truth: str
    hypothesis: str
    official_label: bool
    official_judge_raw: str
    raw_haystack_tokens: int
    total_sessions: int
    total_turns: int
    gold_sessions_total: int
    dir_gold_hits: int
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
    judge_cost_usd: float
    write_cost_usd: float = 0.0
    decisions_input_tokens: int = 0
    reader_billed_prompt_tokens: int = 0
    reader_completion_tokens: int = 0
    finish_reason: str | None = None
    empty_error: bool = False
    empty_retries: int = 0


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _run_agentic_reader(
    chat_client: OpenRouterChatClient,
    reader_model: str,
    mmu: CognitiveMMU,
    l1_text: str,
    prompt_with_date: str,
    *,
    max_tool_rounds: int = 4,
    temperature: float | None = 0.0,
    max_tokens: int = 2048,
    diag_out: dict[str, Any] | None = None,
) -> tuple[str, list[int], list[str], int, float, float, int, int]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": f"{_LME_SYSTEM}\n\n{l1_text}"},
        {"role": "user", "content": prompt_with_date},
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
                    "content": (
                        "Tool limit reached. Do NOT call any more tools. "
                        "Provide your final concise answer now based on all context and recalled events above."
                    ),
                }
            )
        msg, cost, pt, ct = chat_client.chat(
            model=reader_model,
            messages=messages,
            tools=_RECALL_TOOLS,
            tool_choice="none" if is_final else "auto",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_cost += cost
        billed_pt += pt
        billed_ct += ct
        finish_reason = msg.get("_finish_reason")
        tool_calls = [] if is_final else (msg.get("tool_calls") or [])
        if not tool_calls:
            content = str(msg.get("content") or "").strip()
            if content:
                if diag_out is not None:
                    diag_out["finish_reason"] = finish_reason
                    diag_out["empty_retries"] = empty_retries
                return (
                    content,
                    recalled_ids,
                    disk_queries,
                    extra_tokens,
                    total_cost,
                    (time.perf_counter() - t0) * 1000.0,
                    billed_pt,
                    billed_ct,
                )
            break

        # Keep clean OpenAI assistant tool-call message
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": tool_calls,
        }
        messages.append(assistant_msg)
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
                raw_ids = args.get("event_ids") or []
                clean_ids: list[int] = []
                for x in raw_ids[:10]:
                    try:
                        clean_ids.append(int(x))
                    except (TypeError, ValueError):
                        pass
                recalled_ids.extend(clean_ids)
                evs = mmu.recall(clean_ids)
                if not evs:
                    tool_out = "No events found for those IDs."
                else:
                    tool_out = "\n\n".join(
                        f"[RECALLED VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content[:4000]}" for ev in evs
                    )
                    recalled_blocks.append(tool_out)
            elif fname == "search_memory_disk":
                q = str(args.get("query") or "").strip()
                disk_queries.append(q)
                ptrs = mmu.search_disk_pointers(q, limit=10) if q else []
                tool_out = "\n".join(ptrs) if ptrs else "No matching Disk events."
            else:
                tool_out = f"Unknown tool: {fname}"

            extra_tokens += estimate_tokens(tool_out)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fname,
                    "content": tool_out,
                }
            )

    # Guaranteed retry fallback on empty response: plain tool-free call with L1 + recalled verbatim blocks
    fallback_ctx = l1_text
    if recalled_blocks:
        fallback_ctx += "\n\n=== RECALLED VERBATIM EVENTS ===\n" + "\n\n".join(recalled_blocks[-6:])
    f_msg, f_cost, fpt, fct, finish_reason, empty_retries = chat_final_with_empty_retry(
        chat_client,
        model=reader_model,
        messages=[
            {"role": "system", "content": f"{_LME_SYSTEM}\n\n{fallback_ctx}"},
            {"role": "user", "content": prompt_with_date},
        ],
        temperature=0.0 if temperature is None else temperature,
        max_tokens=max_tokens,
        max_empty_retries=2,
    )
    total_cost += f_cost
    billed_pt += fpt
    billed_ct += fct
    if diag_out is not None:
        diag_out["finish_reason"] = finish_reason
        diag_out["empty_retries"] = empty_retries
    return (
        str(f_msg.get("content") or "").strip(),
        recalled_ids,
        disk_queries,
        extra_tokens,
        total_cost,
        (time.perf_counter() - t0) * 1000.0,
        billed_pt,
        billed_ct,
    )


def _evaluate_one_item(
    item: dict[str, Any],
    *,
    dec_provider: OpenRouterDecisionsProvider,
    chat_client: OpenRouterChatClient,
    get_anscheck_prompt: Any,
    reader_model: str,
    top_k_runs: int,
    max_promoted_events: int,
    budget_tokens: int,
    include_assistant_snippets: bool,
    mode: str = "ck",
    hierarchical: bool = False,
    top_k_epochs: int = 5,
    epoch_size: int = 25,
    reranker_model: str = "qwen/qwen4-35b-a3b",
    temperature: float | None = None,
    legacy_lme_thresholds: bool = False,
) -> OfficialLMEResult:
    qid = item["question_id"]
    qtype = item["question_type"]
    qdate = item["question_date"]
    question = item["question"]
    gt = str(item["answer"])
    is_abs = "_abs" in qid
    prompt_with_date = f"[Current Date: {qdate}]\nQuestion: {question}"
    gold_sids = set(item["answer_session_ids"])
    run_to_sid = {i + 1: sid for i, sid in enumerate(item["haystack_session_ids"])}

    store, raw_toks = _ingest_longmemeval_disk(item)
    total_turns = len(store.list_all_events())
    total_sessions = len(item["haystack_sessions"])

    try:
        if legacy_lme_thresholds:
            cfg = MMUConfig(
                l1_budget_tokens=budget_tokens,
                max_ram_items=max(120, max_promoted_events),
                constrains_verbatim_threshold=0.50,
                continues_verbatim_threshold=0.55,
                referenced_verbatim_threshold=0.55,
                pointer_threshold=0.25,
            )
        else:
            # Locked shipped HEAD MMUConfig defaults (zero per-benchmark threshold overrides)
            cfg = MMUConfig(
                l1_budget_tokens=budget_tokens,
                max_ram_items=max(120, max_promoted_events),
            )
        mmu = CognitiveMMU(store=store, provider=dec_provider, config=cfg)

        dir_gold_hits = 0
        dir_ms = 0.0
        l2_ms = 0.0
        dec_cost_acc = 0.0
        dec_in_toks = 0
        reader_billed_pt = 0
        reader_billed_ct = 0
        reader_diag: dict[str, Any] = {}

        if mode == "full_context":
            all_evs = store.list_all_events()
            full_text = "\n\n".join(f"[VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content}" for ev in all_evs)
            l1_tokens = estimate_tokens(full_text)
            t_r0 = time.perf_counter()
            f_msg, reader_cost, reader_billed_pt, reader_billed_ct, fr, er = chat_final_with_empty_retry(
                chat_client,
                model=reader_model,
                messages=[
                    {"role": "system", "content": f"{_LME_SYSTEM_FULLCTX}\n\n{full_text}"},
                    {"role": "user", "content": prompt_with_date},
                ],
                temperature=0.0 if temperature is None else temperature,
                max_tokens=2048,
                max_empty_retries=2,
            )
            reader_diag["finish_reason"] = fr
            reader_diag["empty_retries"] = er
            reader_ms = (time.perf_counter() - t_r0) * 1000.0
            hyp = str(f_msg.get("content") or "").strip()
            recs: list[int] = []
            srchs: list[str] = []
            extra_toks = 0
        elif mode == "hybrid_ologn":
            # Hybrid Shortlist + Decision MMU Architecture (0% LLM prose):
            #   Stage 0: Dense top-40 (openai/text-embedding-3-small) U SQLite FTS5 Okapi BM25 top-15 (~45 sessions)
            #   Stage 1: Decision-Model Page Directory ONLY over those ~45 candidates (1 pass, ~32k tok instead of 338k!)
            #   Stage 2: Decision-Model L1 Cache assembly (exact VERBATIM + deterministic POINTERs)
            import math as _math

            dec_cost_before = _get_thread_dec_cost()
            dec_toks_before = _get_thread_dec_tokens()
            t_dir0 = time.perf_counter()

            runs_list = store.list_runs()
            all_evs_by_run: dict[int, list[Any]] = {}
            for ev in store.list_all_events():
                all_evs_by_run.setdefault(ev.run_id, []).append(ev)

            # Build deterministic verbatim snippets per session (0% LLM prose)
            sess_texts: list[str] = []
            sess_rids: list[int] = []
            for r in runs_list:
                evs = all_evs_by_run.get(r.run_id, [])
                parts = []
                for ev in evs:
                    if ev.kind == EventKind.USER_MESSAGE:
                        parts.append(ev.content[:650])
                    elif include_assistant_snippets and ev.kind == EventKind.ASSISTANT_TEXT:
                        parts.append(ev.content[:180])
                sess_texts.append(("\n".join(parts) or r.trigger_prompt)[:1800])
                sess_rids.append(r.run_id)

            # Batched embeddings (chunk=128) with retry
            all_inputs = [prompt_with_date[:1800], *sess_texts]
            vecs: list[list[float]] = []
            emb_cost_total = 0.0
            emb_toks_total = 0
            for start_i in range(0, len(all_inputs), 128):
                chunk_in = all_inputs[start_i : start_i + 128]
                for attempt in range(4):
                    try:
                        emb_resp = chat_client._client.post(
                            "https://openrouter.ai/api/v1/embeddings",
                            headers=chat_client._headers,
                            json={"model": "openai/text-embedding-3-small", "input": chunk_in},
                        )
                        if emb_resp.status_code in (429, 500, 502, 503, 504):
                            raise httpx.HTTPStatusError(
                                f"HTTP {emb_resp.status_code}",
                                request=emb_resp.request,
                                response=emb_resp,
                            )
                        emb_resp.raise_for_status()
                        ej = emb_resp.json()
                        vecs.extend(x["embedding"] for x in sorted(ej["data"], key=lambda x: x["index"]))
                        emb_cost_total += float((ej.get("usage") or {}).get("cost") or 0.0)
                        emb_toks_total += int((ej.get("usage") or {}).get("prompt_tokens") or 0)
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(1.5 * (2**attempt))

            def _cos(a: list[float], b: list[float]) -> float:
                dot = sum(x * y for x, y in zip(a, b))
                na = _math.sqrt(sum(x * x for x in a)) or 1.0
                nb = _math.sqrt(sum(y * y for y in b)) or 1.0
                return dot / (na * nb)

            q_vec = vecs[0]
            dense_ranked = sorted(
                ((rid, _cos(q_vec, v)) for rid, v in zip(sess_rids, vecs[1:])),
                key=lambda p: p[1],
                reverse=True,
            )
            cand_rids: set[int] = {rid for rid, _ in dense_ranked[:40]}

            # Union with SQLite FTS5 Okapi BM25 top-15 sessions (catches exact rare entities/IDs!)
            fts_hits = store.search_disk(question, limit=60, use_fts5=True)
            fts_run_scores: dict[int, float] = {}
            for ri, hev in enumerate(fts_hits):
                fts_run_scores[hev.run_id] = fts_run_scores.get(hev.run_id, 0.0) + 1.0 / (ri + 1.0)
            for rid, _ in sorted(fts_run_scores.items(), key=lambda p: p[1], reverse=True)[:15]:
                cand_rids.add(rid)

            # Stage 1: Decision-Model Page Directory ONLY over shortlisted ~45-50 candidates
            winners = mmu.page_directory_shortlist(
                prompt_with_date,
                top_k_runs=top_k_runs,
                max_promoted_events=max_promoted_events,
                min_prob=0.15,
                include_assistant_snippets=include_assistant_snippets,
                allowed_run_ids=cand_rids,
            )
            dir_ms = (time.perf_counter() - t_dir0) * 1000.0
            winner_sids = {run_to_sid[rid] for rid, _ in winners}
            dir_gold_hits = len(gold_sids & winner_sids)

            # Stage 2: Decision-Model L2 Event Paging into compact verbatim L1 Cache
            l1 = mmu.assemble_l1(prompt_with_date, budget_tokens=budget_tokens)
            l2_ms = l1.mmu_latency_ms
            l1_tokens = l1.total_tokens
            # Note: include BOTH Decision MMU cost AND one-time embedding index cost in dec_cost_acc for conservative accounting
            dec_cost_acc = max(0.0, _get_thread_dec_cost() - dec_cost_before) + emb_cost_total
            dec_in_toks = max(0, _get_thread_dec_tokens() - dec_toks_before)

            hyp, recs, srchs, extra_toks, reader_cost, reader_ms, reader_billed_pt, reader_billed_ct = _run_agentic_reader(
                chat_client,
                reader_model,
                mmu,
                l1.render_prompt_block(),
                prompt_with_date,
                temperature=temperature,
                diag_out=reader_diag,
            )
        elif mode == "hybrid_openweight":
            # Vendor-independent Open-Weight Reranker control on exact same Hybrid Shortlist:
            #   Stage 0: Dense top-40 (openai/text-embedding-3-small) U SQLite FTS5 Okapi BM25 top-15 (~48 sessions)
            #   Stage 1: Open-weight LLM listwise reranker (e.g. qwen/qwen4-35b-a3b, $0.02/M in, ZERO /decisions API!)
            #            outputs strictly integer session IDs JSON {"selected_runs": [...]}.
            #   Stage 2: Deterministic verbatim L1 packing under exact same budget_tokens (0% LLM prose) + same reader.
            import math as _math
            import re as _re
            from kernellm.entities import render_pointer

            t_dir0 = time.perf_counter()
            runs_list = store.list_runs()
            all_evs_by_run: dict[int, list[Any]] = {}
            for ev in store.list_all_events():
                all_evs_by_run.setdefault(ev.run_id, []).append(ev)
            trigger_by_run = {r.run_id: r.trigger_prompt for r in runs_list}

            sess_texts: list[str] = []
            sess_rids: list[int] = []
            for r in runs_list:
                evs = all_evs_by_run.get(r.run_id, [])
                parts = []
                for ev in evs:
                    if ev.kind == EventKind.USER_MESSAGE:
                        parts.append(ev.content[:650])
                    elif include_assistant_snippets and ev.kind == EventKind.ASSISTANT_TEXT:
                        parts.append(ev.content[:180])
                sess_texts.append(("\n".join(parts) or r.trigger_prompt)[:1800])
                sess_rids.append(r.run_id)

            all_inputs = [prompt_with_date[:1800], *sess_texts]
            vecs: list[list[float]] = []
            emb_cost_total = 0.0
            for start_i in range(0, len(all_inputs), 128):
                chunk_in = all_inputs[start_i : start_i + 128]
                for attempt in range(4):
                    try:
                        emb_resp = chat_client._client.post(
                            "https://openrouter.ai/api/v1/embeddings",
                            headers=chat_client._headers,
                            json={"model": "openai/text-embedding-3-small", "input": chunk_in},
                        )
                        if emb_resp.status_code in (429, 500, 502, 503, 504):
                            raise httpx.HTTPStatusError(
                                f"HTTP {emb_resp.status_code}",
                                request=emb_resp.request,
                                response=emb_resp,
                            )
                        emb_resp.raise_for_status()
                        ej = emb_resp.json()
                        vecs.extend(x["embedding"] for x in sorted(ej["data"], key=lambda x: x["index"]))
                        emb_cost_total += float((ej.get("usage") or {}).get("cost") or 0.0)
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(1.5 * (2**attempt))

            def _cos(a: list[float], b: list[float]) -> float:
                dot = sum(x * y for x, y in zip(a, b))
                na = _math.sqrt(sum(x * x for x in a)) or 1.0
                nb = _math.sqrt(sum(y * y for y in b)) or 1.0
                return dot / (na * nb)

            q_vec = vecs[0]
            dense_ranked = sorted(
                ((rid, _cos(q_vec, v)) for rid, v in zip(sess_rids, vecs[1:])),
                key=lambda p: p[1],
                reverse=True,
            )
            cand_rids: set[int] = {rid for rid, _ in dense_ranked[:40]}
            fts_hits = store.search_disk(question, limit=60, use_fts5=True)
            fts_run_scores: dict[int, float] = {}
            for ri, hev in enumerate(fts_hits):
                fts_run_scores[hev.run_id] = fts_run_scores.get(hev.run_id, 0.0) + 1.0 / (ri + 1.0)
            for rid, _ in sorted(fts_run_scores.items(), key=lambda p: p[1], reverse=True)[:15]:
                cand_rids.add(rid)

            # Build exact same deterministic verbatim session directory over shortlisted candidates
            dir_lines: list[str] = []
            for r in runs_list:
                if r.run_id not in cand_rids:
                    continue
                evs = all_evs_by_run.get(r.run_id, [])
                parts = []
                for ev in evs:
                    if ev.kind == EventKind.USER_MESSAGE:
                        parts.append(f"USER: {ev.content[:800]}")
                    elif include_assistant_snippets and ev.kind == EventKind.ASSISTANT_TEXT:
                        parts.append(f"ASST: {ev.content[:220]}")
                body = "\n  ".join(parts) if parts else r.trigger_prompt
                dir_lines.append(f"=== SESSION run_{r.run_id} ===\n  {body}")
            dir_text = "\n\n".join(dir_lines)

            rerank_sys = (
                f"You are a precision session reranker. Given a user query and candidate past sessions "
                f"(labeled `run_<id>`), select the {top_k_runs} sessions most likely to contain facts, "
                f"updates, preferences, dates, or context needed to answer the query.\n"
                f"Output ONLY valid JSON: {{\"selected_runs\": [id1, id2, ...]}} with up to {top_k_runs} "
                f"integer run IDs ordered from MOST relevant to LEAST relevant. Do not write prose."
            )
            rerank_user = f"QUERY:\n{prompt_with_date}\n\nCANDIDATE SESSIONS:\n{dir_text}"

            rr_cost = 0.0
            rr_in_tok = 0
            rr_raw = ""
            for attempt in range(4):
                try:
                    rr_resp = chat_client._client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=chat_client._headers,
                        json={
                            "model": reranker_model,
                            "temperature": 0.0,
                            "max_tokens": 160,
                            "reasoning": {"effort": "none"},
                            "response_format": {"type": "json_object"},
                            "messages": [
                                {"role": "system", "content": rerank_sys},
                                {"role": "user", "content": rerank_user},
                            ],
                        },
                    )
                    if rr_resp.status_code in (429, 500, 502, 503, 504):
                        raise httpx.HTTPStatusError(
                            f"HTTP {rr_resp.status_code}",
                            request=rr_resp.request,
                            response=rr_resp,
                        )
                    rr_resp.raise_for_status()
                    rr_j = rr_resp.json()
                    rr_raw = str(((rr_j.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                    u = rr_j.get("usage") or {}
                    rr_cost = float(u.get("cost") or 0.0)
                    rr_in_tok = int(u.get("prompt_tokens") or 0)
                    break
                except Exception:
                    if attempt == 3:
                        rr_raw = ""
                    else:
                        time.sleep(1.5 * (2**attempt))

            picked_rids: list[int] = []
            try:
                parsed = json.loads(rr_raw)
                raw_ids = parsed.get("selected_runs") or []
                for x in raw_ids:
                    if isinstance(x, str):
                        m = _re.search(r"\d+", x)
                        if m:
                            x = int(m.group(0))
                    if isinstance(x, int) and x in cand_rids and x not in picked_rids:
                        picked_rids.append(x)
            except Exception:
                for m in _re.findall(r"\b(\d+)\b", rr_raw):
                    xi = int(m)
                    if xi in cand_rids and xi not in picked_rids:
                        picked_rids.append(xi)

            # Backfill from dense ranking if model returned fewer than top_k_runs valid IDs
            for rid, _ in dense_ranked:
                if len(picked_rids) >= top_k_runs:
                    break
                if rid not in picked_rids:
                    picked_rids.append(rid)
            top_rids = picked_rids[:top_k_runs]

            dir_ms = (time.perf_counter() - t_dir0) * 1000.0
            winner_sids = {run_to_sid[rid] for rid in top_rids if rid in run_to_sid}
            dir_gold_hits = len(gold_sids & winner_sids)

            # Deterministic Verbatim L1 packing under exact same budget_tokens (ZERO Decision Model calls)
            packed_items: list[tuple[int, str]] = []
            used_tok = 0
            cand_evs: list[Any] = []
            for rid in top_rids:
                cand_evs.extend(all_evs_by_run.get(rid, []))
            for ev in cand_evs[:max_promoted_events]:
                if used_tok + ev.token_count <= budget_tokens:
                    packed_items.append((ev.id, f"[VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content}"))
                    used_tok += ev.token_count
                else:
                    ptr = render_pointer(ev, store.get_axes(ev.id), run_trigger=trigger_by_run.get(ev.run_id))
                    pt = estimate_tokens(ptr)
                    if used_tok + pt <= budget_tokens:
                        packed_items.append((ev.id, ptr))
                        used_tok += pt
            packed_items.sort(key=lambda pair: pair[0])
            ow_block = (
                f"=== L1 CACHE (HYBRID SHORTLIST + OPEN-WEIGHT RERANKER [{reranker_model}], VERBATIM) ===\n\n"
                + ("\n\n".join(txt for _, txt in packed_items) if packed_items else "(No hits.)")
            )
            l1_tokens = used_tok
            dec_cost_acc = rr_cost + emb_cost_total
            dec_in_toks = rr_in_tok

            hyp, recs, srchs, extra_toks, reader_cost, reader_ms, reader_billed_pt, reader_billed_ct = _run_agentic_reader(
                chat_client,
                reader_model,
                mmu,
                ow_block,
                prompt_with_date,
                temperature=temperature,
                diag_out=reader_diag,
            )
        elif mode == "dense_verbatim_l1":
            # Fair Dense-Embedding control: embed all sessions + query with OpenRouter `openai/text-embedding-3-small`,
            # rank sessions by cosine similarity, pack top-k sessions VERBATIM under the exact same `budget_tokens`,
            # ZERO Decision Model calls, same reader/prompt/tools.
            import math as _math
            from kernellm.entities import render_pointer

            t_emb0 = time.perf_counter()
            runs_list = store.list_runs()
            all_evs_by_run: dict[int, list[Any]] = {}
            for ev in store.list_all_events():
                all_evs_by_run.setdefault(ev.run_id, []).append(ev)
            trigger_by_run = {r.run_id: r.trigger_prompt for r in runs_list}

            sess_texts: list[str] = []
            sess_rids: list[int] = []
            for r in runs_list:
                evs = all_evs_by_run.get(r.run_id, [])
                parts = []
                for ev in evs:
                    if ev.kind == EventKind.USER_MESSAGE:
                        parts.append(ev.content[:700])
                    elif include_assistant_snippets and ev.kind == EventKind.ASSISTANT_TEXT:
                        parts.append(ev.content[:220])
                sess_texts.append(("\n".join(parts) or r.trigger_prompt)[:2400])
                sess_rids.append(r.run_id)

            vecs, emb_cost, emb_toks = chat_client.embed(
                [prompt_with_date[:2000], *sess_texts],
                model="openai/text-embedding-3-small",
            )
            dec_cost_acc = emb_cost
            dec_in_toks = emb_toks

            def _cos(a: list[float], b: list[float]) -> float:
                dot = sum(x * y for x, y in zip(a, b))
                na = _math.sqrt(sum(x * x for x in a)) or 1.0
                nb = _math.sqrt(sum(y * y for y in b)) or 1.0
                return dot / (na * nb)

            q_vec = vecs[0]
            scored_runs = sorted(
                ((rid, _cos(q_vec, v)) for rid, v in zip(sess_rids, vecs[1:])),
                key=lambda p: p[1],
                reverse=True,
            )
            top_rids = [rid for rid, _ in scored_runs[:top_k_runs]]
            winner_sids = {run_to_sid[rid] for rid in top_rids if rid in run_to_sid}
            dir_gold_hits = len(gold_sids & winner_sids)
            dir_ms = (time.perf_counter() - t_emb0) * 1000.0

            packed_items: list[tuple[int, str]] = []
            used_tok = 0
            cand_evs: list[Any] = []
            for rid in top_rids:
                cand_evs.extend(all_evs_by_run.get(rid, []))
            for ev in cand_evs[:max_promoted_events]:
                if used_tok + ev.token_count <= budget_tokens:
                    packed_items.append((ev.id, f"[VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content}"))
                    used_tok += ev.token_count
                else:
                    ptr = render_pointer(ev, store.get_axes(ev.id), run_trigger=trigger_by_run.get(ev.run_id))
                    pt = estimate_tokens(ptr)
                    if used_tok + pt <= budget_tokens:
                        packed_items.append((ev.id, ptr))
                        used_tok += pt
            packed_items.sort(key=lambda pair: pair[0])
            dense_block = (
                "=== L1 CACHE (DENSE EMBEDDING TOP-K VERBATIM CONTROL, NO DECISION MMU) ===\n\n"
                + ("\n\n".join(txt for _, txt in packed_items) if packed_items else "(No hits.)")
            )
            l1_tokens = used_tok
            hyp, recs, srchs, extra_toks, reader_cost, reader_ms, reader_billed_pt, reader_billed_ct = _run_agentic_reader(
                chat_client,
                reader_model,
                mmu,
                dense_block,
                prompt_with_date,
                temperature=temperature,
                diag_out=reader_diag,
            )
        elif mode in ("bm25_verbatim_l1", "fts5_verbatim_l1"):
            # Format-matched lexical control: rank sessions via deterministic IDF-weighted search_disk,
            # pack top-k sessions' events VERBATIM under the exact same `budget_tokens` budget (overflow
            # downgraded to deterministic POINTERs), ZERO Decision Model calls, same reader/prompt/tools.
            from kernellm.entities import render_pointer

            t_kw0 = time.perf_counter()
            hit_evs = store.search_disk(question, limit=60)
            # Rank runs by aggregate lexical hit rank (Reciprocal Rank Fusion over matched events)
            run_scores: dict[int, float] = {}
            for rank_i, hev in enumerate(hit_evs):
                run_scores[hev.run_id] = run_scores.get(hev.run_id, 0.0) + 1.0 / (rank_i + 1.0)
            top_rids = [rid for rid, _ in sorted(run_scores.items(), key=lambda p: p[1], reverse=True)[:top_k_runs]]
            winner_sids = {run_to_sid[rid] for rid in top_rids if rid in run_to_sid}
            dir_gold_hits = len(gold_sids & winner_sids)

            all_evs_by_run: dict[int, list[Any]] = {}
            for ev in store.list_all_events():
                all_evs_by_run.setdefault(ev.run_id, []).append(ev)
            trigger_by_run = {r.run_id: r.trigger_prompt for r in store.list_runs()}

            # Prioritize directly matched hit events first, then remaining turns from top_rids
            hit_id_set = {he.id for he in hit_evs}
            cand_evs: list[Any] = []
            seen_ids: set[int] = set()
            for he in hit_evs:
                if he.run_id in top_rids and he.id not in seen_ids:
                    cand_evs.append(he)
                    seen_ids.add(he.id)
            for rid in top_rids:
                for ev in all_evs_by_run.get(rid, []):
                    if ev.id not in seen_ids:
                        cand_evs.append(ev)
                        seen_ids.add(ev.id)

            packed_items: list[tuple[int, str]] = []
            used_tok = 0
            for ev in cand_evs[:max_promoted_events]:
                if used_tok + ev.token_count <= budget_tokens:
                    packed_items.append((ev.id, f"[VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content}"))
                    used_tok += ev.token_count
                else:
                    ptr = render_pointer(ev, store.get_axes(ev.id), run_trigger=trigger_by_run.get(ev.run_id))
                    pt = estimate_tokens(ptr)
                    if used_tok + pt <= budget_tokens:
                        packed_items.append((ev.id, ptr))
                        used_tok += pt
            packed_items.sort(key=lambda pair: pair[0])
            l2_ms = (time.perf_counter() - t_kw0) * 1000.0
            bm25_block = (
                "=== L1 CACHE (BM25 TOP-K VERBATIM CONTROL, NO DECISION MMU) ===\n\n"
                + ("\n\n".join(txt for _, txt in packed_items) if packed_items else "(No lexical hits.)")
            )
            l1_tokens = used_tok
            hyp, recs, srchs, extra_toks, reader_cost, reader_ms, reader_billed_pt, reader_billed_ct = _run_agentic_reader(
                chat_client,
                reader_model,
                mmu,
                bm25_block,
                prompt_with_date,
                temperature=temperature,
                diag_out=reader_diag,
            )
        elif mode == "keyword_only":
            # Same agentic reader + same _LME_SYSTEM + same search_memory_disk/recall_events, ZERO Decision MMU!
            t_kw0 = time.perf_counter()
            top_ptrs = mmu.search_disk_pointers(question, limit=15)
            l2_ms = (time.perf_counter() - t_kw0) * 1000.0
            kw_block = (
                "=== INITIAL KEYWORD DISK POINTERS (NO DECISION MMU) ===\n"
                + ("\n".join(top_ptrs) if top_ptrs else "(No initial lexical hits; use search_memory_disk.)")
            )
            l1_tokens = estimate_tokens(kw_block)
            hyp, recs, srchs, extra_toks, reader_cost, reader_ms, reader_billed_pt, reader_billed_ct = _run_agentic_reader(
                chat_client,
                reader_model,
                mmu,
                kw_block,
                prompt_with_date,
                temperature=temperature,
                diag_out=reader_diag,
            )
        else:
            dec_cost_before = _get_thread_dec_cost()
            dec_toks_before = _get_thread_dec_tokens()
            t_dir0 = time.perf_counter()
            if hierarchical:
                winners = mmu.hierarchical_page_directory_shortlist(
                    prompt_with_date,
                    top_k_runs=top_k_runs,
                    max_promoted_events=max_promoted_events,
                    min_prob=0.15,
                    epoch_size=epoch_size,
                    top_k_epochs=top_k_epochs,
                    include_assistant_snippets=include_assistant_snippets,
                )
            else:
                winners = mmu.page_directory_shortlist(
                    prompt_with_date,
                    top_k_runs=top_k_runs,
                    max_promoted_events=max_promoted_events,
                    min_prob=0.15,
                    include_assistant_snippets=include_assistant_snippets,
                )
            dir_ms = (time.perf_counter() - t_dir0) * 1000.0
            winner_sids = {run_to_sid[rid] for rid, _ in winners}
            dir_gold_hits = len(gold_sids & winner_sids)

            l1 = mmu.assemble_l1(prompt_with_date, budget_tokens=budget_tokens)
            l2_ms = l1.mmu_latency_ms
            l1_tokens = l1.total_tokens
            dec_cost_acc = max(0.0, _get_thread_dec_cost() - dec_cost_before)
            dec_in_toks = max(0, _get_thread_dec_tokens() - dec_toks_before)

            hyp, recs, srchs, extra_toks, reader_cost, reader_ms, reader_billed_pt, reader_billed_ct = _run_agentic_reader(
                chat_client,
                reader_model,
                mmu,
                l1.render_prompt_block(),
                prompt_with_date,
                temperature=temperature,
                diag_out=reader_diag,
            )

        empty_error = not bool(hyp.strip())
        if empty_error:
            j_raw = "EMPTY_ANSWER_ERROR"
            judge_cost = 0.0
            label = False
        else:
            # Official xiaowu0162/LongMemEval judge with exact gpt-4o-2024-08-06 (temperature=0, max_tokens=10)
            judge_prompt = get_anscheck_prompt(qtype, question, gt, hyp, abstention=is_abs)
            j_msg, judge_cost, _jpt, _jct = chat_client.chat(
                model=_OFFICIAL_JUDGE_MODEL,
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0,
                max_tokens=10,
            )
            j_raw = str(j_msg.get("content") or "").strip()
            label = "yes" in j_raw.lower()

        tot_ctx = l1_tokens + extra_toks
        return OfficialLMEResult(
            question_id=qid,
            question_type=qtype,
            is_abstention=is_abs,
            question_date=qdate,
            question=question,
            ground_truth=gt,
            hypothesis=hyp,
            official_label=label,
            official_judge_raw=j_raw,
            raw_haystack_tokens=raw_toks,
            total_sessions=total_sessions,
            total_turns=total_turns,
            gold_sessions_total=len(gold_sids),
            dir_gold_hits=dir_gold_hits,
            l1_tokens=l1_tokens,
            extra_recall_tokens=extra_toks,
            total_context_tokens=tot_ctx,
            compression_ratio=round(raw_toks / max(1, tot_ctx), 1),
            recalls=recs,
            searches=srchs,
            dir_ms=round(dir_ms, 1),
            l2_ms=round(l2_ms, 1),
            reader_ms=round(reader_ms, 1),
            decisions_cost_usd=round(dec_cost_acc, 6),
            reader_cost_usd=round(reader_cost, 6),
            judge_cost_usd=round(judge_cost, 6),
            write_cost_usd=0.0,
            decisions_input_tokens=dec_in_toks,
            reader_billed_prompt_tokens=reader_billed_pt,
            reader_completion_tokens=reader_billed_ct,
            finish_reason=reader_diag.get("finish_reason"),
            empty_error=empty_error,
            empty_retries=int(reader_diag.get("empty_retries", 0)),
        )
    finally:
        store.close()


# Backwards-compatible aliases pointing directly to OpenRouterDecisionsProvider's native thread tracking
_get_thread_dec_cost = get_thread_cost_usd
_get_thread_dec_tokens = get_thread_input_tokens
_ThreadTrackedDecisionsProvider = OpenRouterDecisionsProvider


def _write_outputs(out_prefix: Path, ordered_results: list[OfficialLMEResult]) -> None:
    base = strip_json_suffix(out_prefix)
    json_path = json_path_for_prefix(base)
    hyp_path = Path(f"{base}.hyp.jsonl")
    eval_path = Path(f"{base}.hyp.jsonl.eval-results-gpt-4o")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(
        json.dumps([asdict(r) for r in ordered_results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with hyp_path.open("w", encoding="utf-8") as hf, eval_path.open("w", encoding="utf-8") as ef:
        for r in ordered_results:
            hf.write(json.dumps({"question_id": r.question_id, "hypothesis": r.hypothesis}, ensure_ascii=False) + "\n")
            ef.write(
                json.dumps(
                    {
                        "question_id": r.question_id,
                        "hypothesis": r.hypothesis,
                        "autoeval_label": {
                            "model": "gpt-4o-2024-08-06",
                            "label": r.official_label,
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _print_official_report(results: list[OfficialLMEResult], label: str) -> None:
    n = len(results)
    if n == 0:
        return
    n_ok = sum(1 for r in results if r.official_label)
    lo, hi = _wilson_ci(n_ok, n)

    cats = [
        "single-session-user",
        "single-session-preference",
        "single-session-assistant",
        "multi-session",
        "temporal-reasoning",
        "knowledge-update",
    ]
    task_accs: list[float] = []
    print(f"\n================ OFFICIAL LongMemEval REPORT: {label} (N={n}) ================")
    print("By official task (gpt-4o-2024-08-06 judge, unmodified evaluate_qa.py rubric):")
    for cat in cats:
        sub = [r for r in results if r.question_type == cat]
        if not sub:
            continue
        ok = sum(1 for r in sub if r.official_label)
        acc = ok / len(sub)
        task_accs.append(acc)
        dh = sum(r.dir_gold_hits for r in sub)
        dt = sum(r.gold_sessions_total for r in sub)
        print(f"  {cat:26s}: {ok:3d}/{len(sub):<3d} ({acc:6.2%}) | DirGold={dh:3d}/{dt:<3d} ({dh/max(1,dt):5.1%})")

    abs_sub = [r for r in results if r.is_abstention]
    abs_ok = sum(1 for r in abs_sub if r.official_label)

    tot_gold = sum(r.gold_sessions_total for r in results)
    tot_hits = sum(r.dir_gold_hits for r in results)
    g_lo, g_hi = _wilson_ci(tot_hits, tot_gold)

    dec_usd = sum(r.decisions_cost_usd for r in results)
    rdr_usd = sum(r.reader_cost_usd for r in results)
    jdg_usd = sum(r.judge_cost_usd for r in results)
    avg_ctx = sum(r.total_context_tokens for r in results) / n
    avg_raw = sum(r.raw_haystack_tokens for r in results) / n
    avg_mmu_in = sum(r.decisions_input_tokens for r in results) / n
    avg_tot_pipe = avg_mmu_in + avg_ctx
    avg_dir_ms = sum(r.dir_ms for r in results) / n
    avg_l2_ms = sum(r.l2_ms for r in results) / n

    print(f"\n  Overall Accuracy:          {n_ok}/{n} ({n_ok/n:.2%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}])")
    if task_accs:
        print(f"  Task-Averaged Accuracy:    {sum(task_accs)/len(task_accs):.2%}")
    if abs_sub:
        print(f"  Abstention Accuracy:       {abs_ok}/{len(abs_sub)} ({abs_ok/len(abs_sub):.2%})")
    print(f"  Level-1 Dir Gold Recall:   {tot_hits}/{tot_gold} ({tot_hits/max(1,tot_gold):.2%}, 95% CI [{g_lo:.1%}, {g_hi:.1%}])")
    print(f"  Mean Reader Context:       {avg_ctx:,.0f} vs {avg_raw:,.0f} raw ({avg_raw/max(1.0,avg_ctx):.1f}x reader reduction)")
    print(f"  Mean Total Pipeline Input: {avg_tot_pipe:,.0f} (MMU={avg_mmu_in:,.0f} + Reader={avg_ctx:,.0f}; {avg_raw/max(1.0,avg_tot_pipe):.2f}x total)")
    print(f"  Mean MMU Latency:          Dir={avg_dir_ms:.0f}ms | L2={avg_l2_ms:.0f}ms")
    print(
        f"  EXACT USD COST (OpenRouter): Write=$0.0000 | Decisions=${dec_usd:.4f} | "
        f"Reader=${rdr_usd:.4f} | Judge(gpt-4o)=${jdg_usd:.4f} | "
        f"SystemTotal=${dec_usd + rdr_usd:.4f} (${(dec_usd + rdr_usd)/n:.5f}/q)"
    )


def main() -> None:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Official LongMemEval (S & M) Benchmark via OpenRouter")
    p.add_argument("--dataset", type=Path, default=Path("data/longmemeval_s_cleaned.json"))
    p.add_argument("--reader", default="google/gemini-3.8-flash")
    p.add_argument("--decision-model", default="google/gemini-decision-2")
    p.add_argument("--top-k-runs", type=int, default=6)
    p.add_argument("--max-promoted", type=int, default=220)
    p.add_argument("--budget", type=int, default=MMUConfig().l1_budget_tokens)
    p.add_argument("--no-assistant-snippets", action="store_true")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="0 = full dataset; >0 = first N or stratified sample")
    p.add_argument("--question-ids", default="", help="Comma-separated exact question_ids to run (smoke test)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--mode",
        choices=["ck", "keyword_only", "bm25_verbatim_l1", "fts5_verbatim_l1", "dense_verbatim_l1", "hybrid_ologn", "hybrid_openweight", "full_context"],
        default="ck",
    )
    p.add_argument("--temperature", type=float, default=0.0, help="Explicit sampling temperature (default 0.0)")
    p.add_argument("--legacy-lme-thresholds", action="store_true", help="Use legacy LME threshold overrides instead of locked HEAD MMUConfig defaults")
    p.add_argument("--reranker-model", default="qwen/qwen4-35b-a3b", help="Open-weight reranker model for --mode hybrid_openweight")
    p.add_argument("--hierarchical", action="store_true", help="Use 3-level Chronological Epoch->Session->Event directory")
    p.add_argument("--epoch-size", type=int, default=25)
    p.add_argument("--top-k-epochs", type=int, default=5)
    p.add_argument("--allow-dirty", action="store_true", help="Allow running on a dirty git working tree (local dev only)")
    p.add_argument("--out-prefix", type=Path, default=Path("official_lme_s"))
    args = p.parse_args()

    _git_sha, _git_dirty = ensure_clean_git_tree(allow_dirty=args.allow_dirty)
    _dataset_sha = sha256_files([args.dataset, _OFFICIAL_EVAL_SCRIPT])

    offsets_path = args.dataset.with_suffix(".offsets.json")
    use_offsets = offsets_path.exists()
    if use_offsets:
        index_meta: list[dict[str, Any]] = json.loads(offsets_path.read_text(encoding="utf-8"))
        if args.question_ids.strip():
            wanted = [x.strip() for x in args.question_ids.split(",") if x.strip()]
            by_id = {x["question_id"]: x for x in index_meta}
            selected_meta = [by_id[qid] for qid in wanted if qid in by_id]
        elif args.limit > 0 and args.limit < len(index_meta):
            rng = random.Random(args.seed)
            by_type: dict[str, list[dict[str, Any]]] = {}
            for x in index_meta:
                by_type.setdefault(x["question_type"], []).append(x)
            selected_meta = []
            per_cat = max(1, args.limit // max(1, len(by_type)))
            for qt in sorted(by_type.keys()):
                selected_meta.extend(rng.sample(by_type[qt], min(per_cat, len(by_type[qt]))))
            selected_meta = selected_meta[: args.limit]
        else:
            selected_meta = index_meta
        selected_ids = [x["question_id"] for x in selected_meta]
        selected_items_or_meta: list[dict[str, Any]] = selected_meta
    else:
        raw_data: list[dict[str, Any]] = json.loads(args.dataset.read_text(encoding="utf-8"))
        if args.question_ids.strip():
            wanted = [x.strip() for x in args.question_ids.split(",") if x.strip()]
            by_id = {x["question_id"]: x for x in raw_data}
            selected_items_or_meta = [by_id[qid] for qid in wanted if qid in by_id]
        elif args.limit > 0 and args.limit < len(raw_data):
            rng = random.Random(args.seed)
            by_type = {}
            for x in raw_data:
                by_type.setdefault(x["question_type"], []).append(x)
            selected_items_or_meta = []
            per_cat = max(1, args.limit // max(1, len(by_type)))
            for qt in sorted(by_type.keys()):
                selected_items_or_meta.extend(rng.sample(by_type[qt], min(per_cat, len(by_type[qt]))))
            selected_items_or_meta = selected_items_or_meta[: args.limit]
        else:
            selected_items_or_meta = raw_data
        selected_ids = [x["question_id"] for x in selected_items_or_meta]

    def _load_item_lazy(entry: dict[str, Any]) -> dict[str, Any]:
        if not use_offsets:
            return entry
        with args.dataset.open("rb") as fh:
            fh.seek(entry["start"])
            raw_bytes = fh.read(entry["end"] - entry["start"])
        return json.loads(raw_bytes.decode("utf-8"))

    get_anscheck_prompt = _load_official_anscheck_prompt_fn()

    _mmu_cfg = (
        MMUConfig(
            l1_budget_tokens=args.budget,
            max_ram_items=max(120, args.max_promoted),
            constrains_verbatim_threshold=0.50,
            continues_verbatim_threshold=0.55,
            referenced_verbatim_threshold=0.55,
            pointer_threshold=0.25,
        )
        if args.legacy_lme_thresholds
        else MMUConfig(l1_budget_tokens=args.budget, max_ram_items=max(120, args.max_promoted))
    )
    out_base = strip_json_suffix(args.out_prefix)
    meta_path = Path(f"{out_base}.meta.json")
    reader_prompt = _LME_SYSTEM_FULLCTX if args.mode == "full_context" else _LME_SYSTEM
    current_meta: dict[str, Any] = {
        "git_commit": _git_sha,
        "git_dirty": _git_dirty,
        "dataset": str(args.dataset),
        "dataset_sha256": _dataset_sha,
        "reader_prompt_sha256": sha256_text(reader_prompt),
        "mode": args.mode,
        "reader_model": args.reader,
        "decision_model": args.decision_model,
        "reranker_model": args.reranker_model,
        "temperature": args.temperature,
        "top_k_runs": args.top_k_runs,
        "max_promoted_events": args.max_promoted,
        "budget_tokens": args.budget,
        "legacy_lme_thresholds": args.legacy_lme_thresholds,
        "limit": args.limit,
        "seed": args.seed,
        "question_ids": args.question_ids.strip(),
        "hierarchical": args.hierarchical,
        "epoch_size": args.epoch_size,
        "top_k_epochs": args.top_k_epochs,
        "no_assistant_snippets": args.no_assistant_snippets,
        "mmu_config": asdict(_mmu_cfg),
        "expected_questions": len(selected_ids),
    }

    # Load resumable cache with strict provenance validation
    json_path = json_path_for_prefix(out_base)
    completed: dict[str, OfficialLMEResult] = {}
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
                "mode",
                "reader_model",
                "decision_model",
                "reranker_model",
                "temperature",
                "top_k_runs",
                "max_promoted_events",
                "budget_tokens",
                "legacy_lme_thresholds",
                "limit",
                "seed",
                "question_ids",
                "expected_questions",
                "hierarchical",
                "epoch_size",
                "top_k_epochs",
                "no_assistant_snippets",
                "mmu_config",
            ),
            out_path=json_path,
        )
        for rec in json.loads(json_path.read_text(encoding="utf-8")):
            completed[rec["question_id"]] = OfficialLMEResult(**rec)

    pending = [entry for entry in selected_items_or_meta if entry["question_id"] not in completed]
    print(
        f"=== OFFICIAL LongMemEval RUN | dataset={args.dataset.name} ({'lazy-seek' if use_offsets else 'ram'}) | "
        f"total={len(selected_ids)} | cached={len(selected_ids) - len(pending)} | pending={len(pending)} | "
        f"reader={args.reader} | dec={args.decision_model} | top_k={args.top_k_runs} | "
        f"budget={args.budget} | concurrency={args.concurrency} ===",
        flush=True,
    )

    dec_provider = _ThreadTrackedDecisionsProvider(model=args.decision_model)
    chat_client = OpenRouterChatClient()
    save_lock = threading.Lock()
    done_count = len(selected_ids) - len(pending)
    failed_count = 0
    t_start = time.perf_counter()

    def _ordered_now() -> list[OfficialLMEResult]:
        return [completed[qid] for qid in selected_ids if qid in completed]

    def _run_entry(entry: dict[str, Any]) -> OfficialLMEResult:
        item = _load_item_lazy(entry)
        return _evaluate_one_item(
            item,
            dec_provider=dec_provider,
            chat_client=chat_client,
            get_anscheck_prompt=get_anscheck_prompt,
            reader_model=args.reader,
            top_k_runs=args.top_k_runs,
            max_promoted_events=args.max_promoted,
            budget_tokens=args.budget,
            include_assistant_snippets=not args.no_assistant_snippets,
            mode=args.mode,
            hierarchical=args.hierarchical,
            top_k_epochs=args.top_k_epochs,
            epoch_size=args.epoch_size,
            reranker_model=args.reranker_model,
            temperature=args.temperature,
            legacy_lme_thresholds=args.legacy_lme_thresholds,
        )

    def _save_meta(ordered_now: list[OfficialLMEResult]) -> None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        empty_cnt = sum(1 for r in ordered_now if r.empty_error or not r.hypothesis.strip())
        meta_out = {
            **current_meta,
            "completed_questions": len(ordered_now),
            "empty_count": empty_cnt,
            "failed_count": failed_count,
            "complete": (failed_count == 0 and len(ordered_now) >= len(selected_ids)),
        }
        meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    _save_meta(_ordered_now())

    try:
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = {pool.submit(_run_entry, entry): entry for entry in pending}
                for fut in concurrent.futures.as_completed(futs):
                    entry = futs[fut]
                    try:
                        res = fut.result()
                    except Exception as err:  # noqa: BLE001
                        failed_count += 1
                        print(
                            f"[ERROR] question_id={entry['question_id']} failed: {type(err).__name__}: {str(err)[:220]}",
                            file=sys.stderr,
                            flush=True,
                        )
                        continue
                    with save_lock:
                        completed[res.question_id] = res
                        done_count += 1
                        ordered = _ordered_now()
                        _write_outputs(args.out_prefix, ordered)
                        _save_meta(ordered)
                        acc_so_far = sum(1 for r in ordered if r.official_label) / len(ordered)
                        sys_usd = sum(r.decisions_cost_usd + r.reader_cost_usd for r in ordered)
                        print(
                            f"[{done_count:3d}/{len(selected_ids)}] {res.question_type:25s} "
                            f"({'ABS' if res.is_abstention else 'STD'}) | "
                            f"{'PASS' if res.official_label else 'FAIL'} (gpt4o='{res.official_judge_raw[:6]}') | "
                            f"Dir={res.dir_gold_hits}/{res.gold_sessions_total} | "
                            f"Tok={res.total_context_tokens:4d} ({res.compression_ratio:5.1f}x) | "
                            f"Rec={len(res.recalls)} | Acc={acc_so_far:5.1%} | Sys$={sys_usd:.3f}",
                            flush=True,
                        )
    finally:
        dec_provider.close()
        chat_client.close()

    ordered_final = _ordered_now()
    _write_outputs(args.out_prefix, ordered_final)
    _save_meta(ordered_final)
    _print_official_report(ordered_final, f"{args.dataset.name} ({args.reader})")
    print(f"\nElapsed: {time.perf_counter() - t_start:.1f}s | Saved: {json_path}")


if __name__ == "__main__":
    main()
