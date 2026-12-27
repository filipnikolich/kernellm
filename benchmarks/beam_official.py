"""Official BEAM (1M & 10M, ICLR 2026 / arXiv:2510.27246) Paired Benchmark Harness for KerneLLM.

Uses the real KerneLLM core runtime (`KernelStore` WAL + FTS5 + persistent `run_embeddings` +
`CognitiveMMU.hybrid_page_directory_shortlist` + `assemble_l1`) and evaluates every answer using
the verbatim official BEAM rubric judge prompt (`unified_llm_judge_base_prompt` from
`mohammadtavakoli78/BEAM/src/prompts.py`) with the official BEAM judge (`openai/gpt-4.1-mini`,
`temperature=0`).

Paired arms run over the exact same ingested SQLite WAL store, embeddings, system prompt, reader
model, temperature, tools, and judge:
  - `ck_hybrid`      : KerneLLM real core Hybrid Shortlist (Dense Top-K U FTS5 Top-K) -> single-pass
                       Decision Model Page Directory + L2 Page Table -> Verbatim/Pointer L1 + Agentic Reader
  - `dense_verbatim` : Format-matched control: persistent cosine Dense Top-K runs -> Verbatim L1 +
                       same Agentic Reader (0 Decision Model calls)
  - `fts5_verbatim`  : Format-matched lexical control: SQLite FTS5 Okapi BM25 Top-K runs -> Verbatim L1 +
                       same Agentic Reader (0 Decision Model calls)

Zero leakage: only raw turn `role`, `content`, and chronological batch `time_anchor` are ingested.
`rubric`, `answer`, `ideal_answer`, `ideal_response`, `source_chat_ids`, and `plan_reference` are
never exposed to ingestion, retrieval, or reader; `rubric` is passed exclusively to the official
judge after answer generation.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import gc
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

try:
    from benchmarks._harness_common import (
        GENERIC_MEMORY_READER_SYSTEM,
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        sha256_files,
        sha256_text,
        validate_resume_config,
    )
except ImportError:
    from _harness_common import (  # type: ignore[no-redef]
        GENERIC_MEMORY_READER_SYSTEM,
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        sha256_files,
        sha256_text,
        validate_resume_config,
    )
from kernellm.decisions.openrouter import (
    OpenRouterChatClient,
    OpenRouterDecisionsProvider,
    get_thread_cost_usd,
    get_thread_input_tokens,
)
from kernellm.entities import estimate_tokens
from kernellm.mmu import CognitiveMMU, MMUConfig, _extract_run_header
from kernellm.models import (
    AuthorityKind,
    EpistemicKind,
    Event,
    EventKind,
    IntrinsicAxes,
    ScopeKind,
)
from kernellm.store import KernelStore


_BEAM_READER_SYSTEM = GENERIC_MEMORY_READER_SYSTEM

_MEMORY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "recall_events",
            "description": (
                "Fetch exact VERBATIM content of specific memory event IDs (e.g. from POINTER lines "
                "or neighbor event IDs around a hit) from immutable Disk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "event_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "List of integer event IDs to retrieve verbatim (max 12).",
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
                "Run sub-millisecond SQLite FTS5 + hybrid search over the full immutable Disk log "
                "to locate exact verbatim turns matching keywords, names, dates, numbers, or topics. "
                "Supports optional date_from/date_to (YYYY-MM-DD) filtering and chronological ordering."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Focused keywords, names, dates, or technical terms to search.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max matching events to return (default 12, max 25).",
                    },
                    "date_from": {
                        "type": "string",
                        "description": "Optional inclusive start date filter in YYYY-MM-DD format.",
                    },
                    "date_to": {
                        "type": "string",
                        "description": "Optional inclusive end date filter in YYYY-MM-DD format.",
                    },
                    "chronological": {
                        "type": "boolean",
                        "description": "If true, return one hit per matching session ordered chronologically (oldest to newest).",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def load_official_beam_judge_prompt(prompts_py: Path) -> str:
    """Extract `unified_llm_judge_base_prompt` verbatim from official BEAM `src/prompts.py`."""
    src = prompts_py.read_text(encoding="utf-8")
    marker = 'unified_llm_judge_base_prompt = """'
    idx = src.find(marker)
    if idx == -1:
        raise RuntimeError(f"Could not find unified_llm_judge_base_prompt in {prompts_py}")
    start = idx + len(marker)
    end = src.find('"""', start)
    if end == -1:
        raise RuntimeError("Unterminated unified_llm_judge_base_prompt string")
    return src[start:end]


def _parse_judge_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if s.startswith("```"):
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
        if m:
            s = m.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and "score" in obj:
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", s, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    m_num = re.search(r'"score"\s*:\s*([01](?:\.0|\.5)?)', s)
    if m_num:
        return {"score": float(m_num.group(1)), "reason": s[:300]}
    return {"score": 0.0, "reason": f"PARSE_FALLBACK: {s[:200]}"}


def _extract_beam_runs(chat: Any, *, tier: str) -> list[tuple[int, str, list[dict[str, Any]]]]:
    """Convert raw BEAM chat into chronological `(batch_num, time_anchor, turns)` run tuples.

    - For `10M`: uses BEAM's native turn-groups inside each of the 100 chronological batches (~6,200 runs).
    - For `1M`: pairs each chronological (user, assistant) exchange inside the 10 batches (~850 runs).
    """
    runs: list[tuple[int, str, list[dict[str, Any]]]] = []
    if tier == "10M":
        global_batch = 0
        for plan_entry in chat:
            if not isinstance(plan_entry, dict):
                continue
            for _pk, pv in plan_entry.items():
                if not pv:
                    continue
                for b in pv:
                    global_batch += 1
                    b_anchor = b.get("time_anchor") or ""
                    turns_groups = b.get("turns") or []
                    if not b_anchor:
                        for g in turns_groups:
                            if isinstance(g, list):
                                for t in g:
                                    if isinstance(t, dict) and t.get("time_anchor"):
                                        b_anchor = str(t["time_anchor"])
                                        break
                            if b_anchor:
                                break
                    for g in turns_groups:
                        if isinstance(g, list) and g:
                            clean = [t for t in g if isinstance(t, dict) and t.get("content")]
                            if clean:
                                runs.append((global_batch, b_anchor or f"Batch-{global_batch}", clean))
                        elif isinstance(g, dict) and g.get("content"):
                            runs.append((global_batch, b_anchor or f"Batch-{global_batch}", [g]))
    else:
        for bi, b in enumerate(chat, start=1):
            b_anchor = ""
            for t in b:
                if isinstance(t, dict) and t.get("time_anchor"):
                    b_anchor = str(t["time_anchor"])
                    break
            b_anchor = b_anchor or f"Batch-{bi}"
            buf: list[dict[str, Any]] = []
            for t in b:
                if not isinstance(t, dict) or not t.get("content"):
                    continue
                role = str(t.get("role") or "user").lower()
                if role == "user" and buf:
                    runs.append((bi, b_anchor, buf))
                    buf = [t]
                else:
                    buf.append(t)
            if buf:
                runs.append((bi, b_anchor, buf))
    return runs


def _neutral_axes(event_id: int, run_id: int, is_user: bool) -> IntrinsicAxes:
    return IntrinsicAxes(
        event_id=event_id,
        epistemic_kind=EpistemicKind.FACT,
        epistemic_probs={EpistemicKind.FACT.value: 0.5},
        authority=AuthorityKind.USER_EXPLICIT if is_user else AuthorityKind.AGENT_UNCONFIRMED,
        authority_probs={AuthorityKind.USER_EXPLICIT.value: 1.0} if is_user else {AuthorityKind.AGENT_UNCONFIRMED.value: 1.0},
        scope=ScopeKind.GLOBAL,
        scope_probs={ScopeKind.GLOBAL.value: 1.0},
        reconstructibility=0.0,
        state_delta=0.5,
        in_ram=False,
        last_accessed_run=run_id,
        access_count=1,
    )


def ingest_and_embed_conversation(
    db_path: Path,
    runs_data: list[tuple[int, str, list[dict[str, Any]]]],
    *,
    chat_client: OpenRouterChatClient,
    embed_model: str,
    embed_batch_size: int = 128,
    use_chunk_embeddings: bool = True,
) -> dict[str, Any]:
    """Ingest a BEAM conversation ONCE into real `KernelStore` + persistent SQLite chunk/run embeddings."""
    t0 = time.perf_counter()
    store = KernelStore(db_path)
    raw_chars = 0
    total_events = 0
    run_embed_texts: list[tuple[int, str]] = []
    chunk_embed_items: list[tuple[int, int, int, str]] = []

    with store.batch():
        for batch_num, anchor, turns in runs_data:
            first_user = next((str(t.get("content") or "") for t in turns if str(t.get("role", "")).lower() == "user"), "")
            hdr = f"[Batch {batch_num} | Date: {anchor}]"
            trigger = f"{hdr} {first_user[:240]}"
            rec = store.start_run(trigger_prompt=trigger, provider_name="beam_ingest")
            parts: list[str] = [hdr]
            run_evs: list[Event] = []
            for idx, t in enumerate(turns):
                role = str(t.get("role") or "user").lower()
                raw_txt = str(t.get("content") or "")
                raw_chars += len(raw_txt)
                # Stamp batch & date on first turn of each run so every verbatim excerpt carries time context
                content = f"{hdr} {raw_txt}" if idx == 0 else raw_txt
                is_user = role == "user"
                ev = store.append_event(
                    rec.run_id,
                    EventKind.USER_MESSAGE if is_user else EventKind.ASSISTANT_TEXT,
                    content,
                )
                store.save_axes(_neutral_axes(ev.id, rec.run_id, is_user))
                run_evs.append(ev)
                total_events += 1
                if is_user:
                    parts.append(raw_txt[:650])
                else:
                    parts.append(raw_txt[:180])
            store.finish_run(rec.run_id)
            if use_chunk_embeddings:
                for eid, cidx, ctxt in store.build_deterministic_run_chunks(
                    run_evs, run_header=hdr, chunk_chars=1800, overlap_chars=200, include_assistant=True
                ):
                    chunk_embed_items.append((rec.run_id, eid, cidx, ctxt))
            else:
                run_embed_texts.append((rec.run_id, "\n".join(parts)[:1800]))

    ingest_wall_s = time.perf_counter() - t0

    # One-time parallel chunked embedding into persistent SQLite chunk_embeddings (or legacy run_embeddings)
    t_emb = time.perf_counter()
    embed_cost = 0.0
    embed_tokens = 0
    if use_chunk_embeddings:
        c_batches = [
            chunk_embed_items[i : i + embed_batch_size]
            for i in range(0, len(chunk_embed_items), embed_batch_size)
        ]

        def _embed_c_batch(batch: list[tuple[int, int, int, str]]) -> tuple[list[tuple[int, int, int, list[float]]], float, int]:
            texts = [txt for _, _, _, txt in batch]
            vecs, c_usd, ptok = chat_client.embed(texts, model=embed_model)
            return [(rid, eid, cidx, vec) for (rid, eid, cidx, _), vec in zip(batch, vecs)], c_usd, ptok

        all_c_vecs: list[tuple[int, int, int, list[float]]] = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_embed_c_batch, ch) for ch in c_batches]
            for fut in as_completed(futs):
                rows, c_usd, ptok = fut.result()
                all_c_vecs.extend(rows)
                embed_cost += c_usd
                embed_tokens += ptok

        with store.batch():
            store.save_chunk_embeddings_batch(all_c_vecs, model=embed_model)
        n_runs_out = len(runs_data)
    else:
        chunks: list[list[tuple[int, str]]] = [
            run_embed_texts[i : i + embed_batch_size]
            for i in range(0, len(run_embed_texts), embed_batch_size)
        ]

        def _embed_chunk(chunk: list[tuple[int, str]]) -> tuple[list[tuple[int, list[float]]], float, int]:
            texts = [txt for _, txt in chunk]
            vecs, c_usd, ptok = chat_client.embed(texts, model=embed_model)
            return [(rid, vec) for (rid, _), vec in zip(chunk, vecs)], c_usd, ptok

        all_vecs: list[tuple[int, list[float]]] = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_embed_chunk, ch) for ch in chunks]
            for fut in as_completed(futs):
                pairs, c_usd, ptok = fut.result()
                all_vecs.extend(pairs)
                embed_cost += c_usd
                embed_tokens += ptok

        with store.batch():
            for rid, vec in all_vecs:
                store.save_run_embedding(rid, vec, model=embed_model)
        n_runs_out = len(run_embed_texts)
    store.close()
    embed_wall_s = time.perf_counter() - t_emb

    return {
        "n_runs": n_runs_out,
        "n_events": total_events,
        "n_chunks": len(chunk_embed_items) if use_chunk_embeddings else n_runs_out,
        "raw_chars": raw_chars,
        "raw_est_tokens": max(1, raw_chars // 4),
        "ingest_wall_s": round(ingest_wall_s, 3),
        "embed_wall_s": round(embed_wall_s, 3),
        "embed_tokens": embed_tokens,
        "embed_cost_usd": round(embed_cost, 6),
    }


def _pack_verbatim_l1_from_runs(
    store: KernelStore,
    run_ids: list[int],
    *,
    budget_tokens: int,
    include_run_header: bool = True,
) -> tuple[str, int, int, int]:
    """Deterministic format-matched L1 packer used by `dense_verbatim`, `hybrid_verbatim`, and `fts5_verbatim`.

    When `include_run_header=True`, prepends the exact same `[Batch N | Date: ...]` run headers
    and token budget as KerneLLM L1 so the ONLY difference between arms is which sessions/events
    enter L1 (Decision MMU vs Hybrid RRF vs Dense vs FTS5).
    """
    evs = store.get_events_for_runs(run_ids)
    header_by_run = (
        {r.run_id: _extract_run_header(r.trigger_prompt) for r in store.list_runs()}
        if include_run_header
        else {}
    )
    # Preserve rank order of run_ids so highest-ranked sessions get VERBATIM priority
    rank = {rid: i for i, rid in enumerate(run_ids)}
    evs.sort(key=lambda e: (rank.get(e.run_id, 999999), e.id))

    lines: list[str] = ["=== L1 MEMORY CONTEXT (VERBATIM + DETERMINISTIC POINTERS) ==="]
    used_toks = estimate_tokens(lines[0])
    v_cnt = 0
    p_cnt = 0
    for ev in evs:
        role_tag = "USER" if ev.kind == EventKind.USER_MESSAGE else "ASSISTANT"
        r_hdr = header_by_run.get(ev.run_id, "")
        hdr_part = f" {r_hdr}" if r_hdr else ""
        v_line = f"[VERBATIM evt_{ev.id} run_{ev.run_id}{hdr_part} {role_tag}]\n{ev.content}"
        v_tok = estimate_tokens(v_line)
        if used_toks + v_tok <= budget_tokens:
            lines.append(v_line)
            used_toks += v_tok
            v_cnt += 1
        else:
            snippet = ev.content[:120].replace("\n", " ")
            p_line = f"[POINTER evt_{ev.id} run_{ev.run_id}{hdr_part} {role_tag}] {snippet}"
            p_tok = estimate_tokens(p_line)
            if used_toks + p_tok <= budget_tokens:
                lines.append(p_line)
                used_toks += p_tok
                p_cnt += 1
    return "\n\n".join(lines), used_toks, v_cnt, p_cnt


def _run_agentic_reader(
    *,
    store: KernelStore,
    chat_client: OpenRouterChatClient,
    reader_model: str,
    question: str,
    l1_text: str,
    temperature: float,
    max_tokens: int,
    max_rounds: int = 6,
    embed_fn: Any = None,
    embed_model: str = "openai/text-embedding-3-small",
    hybrid_search_disk: bool = False,
) -> dict[str, Any]:
    header_by_run = {r.run_id: _extract_run_header(r.trigger_prompt) for r in store.list_runs()}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _BEAM_READER_SYSTEM},
        {
            "role": "user",
            "content": f"{l1_text}\n\n=== CURRENT QUESTION ===\n{question}",
        },
    ]

    total_cost = 0.0
    billed_prompt_toks = 0
    completion_toks = 0
    extra_unique_toks = 0
    rounds = 0
    used_search = False
    used_recall = False
    recalled_ids: set[int] = set()
    final_answer = ""
    finish_reason: str | None = None
    empty_retries = 0

    for rnd in range(max_rounds):
        rounds += 1
        allow_tools = rnd < max_rounds - 1
        req_msgs = messages
        if not allow_tools:
            req_msgs = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        "Tool budget reached. Do not call any more tools; synthesize your complete, "
                        "grounded final answer now from the verbatim evidence gathered above."
                    ),
                },
            ]
        msg, c_usd, ptok, ctok = chat_client.chat(
            model=reader_model,
            messages=req_msgs,
            tools=_MEMORY_TOOLS,
            tool_choice="auto" if allow_tools else "none",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_cost += c_usd
        billed_prompt_toks += ptok
        completion_toks += ctok
        finish_reason = msg.get("_finish_reason")
        tool_calls = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()

        if not tool_calls or not allow_tools:
            final_answer = content
            break

        messages.append(
            {
                "role": "assistant",
                "content": msg.get("content") or "",
                "tool_calls": tool_calls,
            }
        )
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id") or f"call_{rnd}"
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            fname = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if raw_args is None:
                raw_args = "{}"
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                args = dict(parsed) if isinstance(parsed, dict) else {}
            except (json.JSONDecodeError, ValueError, RecursionError):
                args = {}

            if fname == "recall_events":
                used_recall = True
                raw_ids = args.get("event_ids") if isinstance(args.get("event_ids"), list) else []
                ids: list[int] = []
                for x in raw_ids[:12]:
                    if isinstance(x, bool) or (isinstance(x, float) and not math.isfinite(x)):
                        continue
                    try:
                        ids.append(int(x))
                    except (TypeError, ValueError, OverflowError):
                        continue
                evs = store.get_events(ids)
                out_parts: list[str] = []
                for ev in evs:
                    tag = "USER" if ev.kind == EventKind.USER_MESSAGE else "ASSISTANT"
                    r_hdr = header_by_run.get(ev.run_id, "")
                    hdr_part = f" {r_hdr}" if r_hdr else ""
                    chunk = f"[VERBATIM evt_{ev.id} run_{ev.run_id}{hdr_part} {tag}]\n{ev.content}"
                    out_parts.append(chunk)
                    if ev.id not in recalled_ids:
                        recalled_ids.add(ev.id)
                        extra_unique_toks += estimate_tokens(chunk)
                tool_out = "\n\n".join(out_parts) if out_parts else "No events found for requested IDs."
            elif fname == "search_memory_disk":
                used_search = True
                q = str(args.get("query") or question)
                date_from = str(args.get("date_from") or "").strip() or None
                date_to = str(args.get("date_to") or "").strip() or None
                chronological = bool(args.get("chronological", False))
                raw_lim = args.get("limit", 12)
                if isinstance(raw_lim, bool) or (isinstance(raw_lim, float) and not math.isfinite(raw_lim)):
                    lim = 12
                else:
                    try:
                        lim = max(1, min(25, int(raw_lim)))
                    except (TypeError, ValueError, OverflowError):
                        lim = 12
                if hybrid_search_disk and embed_fn is not None:
                    q_vec = embed_fn([q[:1800]])[0]
                    hits = store.search_disk_hybrid(
                        q,
                        query_vector=q_vec,
                        limit=lim,
                        embedding_model=embed_model,
                        date_from=date_from,
                        date_to=date_to,
                        chronological=chronological,
                    )
                else:
                    hits = store.search_disk(
                        q,
                        limit=lim,
                        use_fts5=True,
                        date_from=date_from,
                        date_to=date_to,
                        chronological=chronological,
                    )
                out_parts = []
                max_snip = 700 if lim > 15 else 1400
                for ev in hits:
                    tag = "USER" if ev.kind == EventKind.USER_MESSAGE else "ASSISTANT"
                    r_hdr = header_by_run.get(ev.run_id, "")
                    hdr_part = f" {r_hdr}" if r_hdr else ""
                    chunk = f"[DISK_HIT evt_{ev.id} run_{ev.run_id}{hdr_part} {tag}]\n{ev.content[:max_snip]}"
                    out_parts.append(chunk)
                    if ev.id not in recalled_ids:
                        recalled_ids.add(ev.id)
                        extra_unique_toks += estimate_tokens(chunk)
                tool_out = "\n\n".join(out_parts) if out_parts else "No matching events found on Disk."
            else:
                tool_out = f"Unknown tool: {fname}"

            messages.append({"role": "tool", "tool_call_id": tc_id, "name": fname, "content": tool_out})

    if not final_answer:
        gathered: list[str] = []
        for m in messages[2:]:
            if m.get("role") == "tool" and m.get("content"):
                gathered.append(str(m["content"]))
        extra_block = "\n\n=== ADDITIONAL EVIDENCE GATHERED FROM DISK ===\n" + "\n\n".join(gathered) if gathered else ""
        flat_msgs = [
            {"role": "system", "content": _BEAM_READER_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"{l1_text}{extra_block}\n\n=== CURRENT QUESTION ===\n{question}\n\n"
                    "Provide your complete, grounded final answer now."
                ),
            },
        ]
        msg, c_usd, ptok, ctok, finish_reason, empty_retries = chat_final_with_empty_retry(
            chat_client,
            model=reader_model,
            messages=flat_msgs,
            tools=None,
            temperature=temperature,
            max_tokens=max_tokens,
            max_empty_retries=2,
        )
        total_cost += c_usd
        billed_prompt_toks += ptok
        completion_toks += ctok
        final_answer = (msg.get("content") or "").strip()

    return {
        "answer": final_answer,
        "finish_reason": finish_reason,
        "empty_retries": empty_retries,
        "reader_cost_usd": total_cost,
        "reader_billed_prompt_tokens": billed_prompt_toks,
        "reader_completion_tokens": completion_toks,
        "reader_extra_unique_tokens": extra_unique_toks,
        "reader_rounds": rounds,
        "used_search_disk": used_search,
        "used_recall": used_recall,
    }


def _evaluate_beam_question(
    *,
    chat_client: OpenRouterChatClient,
    judge_model: str,
    judge_prompt_template: str,
    rubric: list[str],
    answer: str,
) -> tuple[float, list[dict[str, Any]], float]:
    """Official BEAM per-rubric-item evaluation (exact `unified_llm_judge_base_prompt`)."""
    if not rubric:
        return 0.0, [], 0.0
    total_score = 0.0
    total_cost = 0.0
    responses: list[dict[str, Any]] = []
    for item in rubric:
        prompt = (
            judge_prompt_template.replace("<rubric_item>", str(item)).replace("<llm_response>", answer)
        )
        msg, c_usd, _pt, _ct = chat_client.chat(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=320,
        )
        total_cost += c_usd
        parsed = _parse_judge_json(msg.get("content") or "")
        raw_sc = parsed.get("score")
        try:
            sc = 0.0 if raw_sc is None else float(raw_sc)
        except (TypeError, ValueError):
            sc = 0.0
        if not math.isfinite(sc):
            sc = 0.0
        if sc not in (0.0, 0.5, 1.0):
            sc = max(0.0, min(1.0, sc))
        total_score += sc
        responses.append({"rubric_item": item, "score": sc, "reason": str(parsed.get("reason", ""))[:220]})
    return total_score / len(rubric), responses, total_cost


def _solve_one_question(
    *,
    db_path: Path,
    arm: str,
    q_item: dict[str, Any],
    chat_client: OpenRouterChatClient,
    decisions_provider: OpenRouterDecisionsProvider | None,
    reader_model: str,
    judge_model: str,
    judge_prompt_template: str,
    embed_model: str,
    top_k_runs: int,
    max_adaptive_runs: int | None,
    l1_budget_tokens: int,
    dense_top_k: int,
    fts_top_k: int,
    hybrid_search_disk: bool,
    v01_compat: bool = False,
    temperature: float,
    max_tokens: int,
    conv_meta: dict[str, Any],
    n_questions_in_conv: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Read-only SQLite connection per thread over the shared WAL store
    store = KernelStore(db_path)
    question = str(q_item["question"])
    category = str(q_item["category"])
    rubric = list(q_item["rubric"])

    q_embed_cost = 0.0
    q_embed_toks = 0
    mmu_cost = 0.0
    mmu_input_toks = 0
    mmu_latency_s = 0.0

    def _embed_fn(texts: list[str]) -> list[list[float]]:
        nonlocal q_embed_cost, q_embed_toks
        vecs, c_usd, ptok = chat_client.embed(texts, model=embed_model)
        q_embed_cost += c_usd
        q_embed_toks += ptok
        return vecs

    baseline_run_cap = (
        top_k_runs
        if v01_compat
        else max(top_k_runs, max_adaptive_runs or MMUConfig(l1_budget_tokens=l1_budget_tokens).max_adaptive_runs)
    )
    t_ret = time.perf_counter()
    if arm == "ck_hybrid":
        assert decisions_provider is not None
        dec_cost_0 = get_thread_cost_usd()
        dec_tok_0 = get_thread_input_tokens()
        cfg = (
            MMUConfig(
                l1_budget_tokens=l1_budget_tokens,
                packing_mode="budget_fill",
                l1_ram_fill_min_rel=1.0,
                zero_silent_drops=False,
                propagate_run_headers=False,
                max_adaptive_runs=top_k_runs,
                constraint_top_k=0,
            )
            if v01_compat
            else MMUConfig(l1_budget_tokens=l1_budget_tokens)
        )
        mmu = CognitiveMMU(store, decisions_provider, config=cfg)
        shortlisted = mmu.hybrid_page_directory_shortlist(
            question,
            embed_fn=_embed_fn,
            embedding_model=embed_model,
            dense_top_k=dense_top_k,
            fts_top_k=fts_top_k,
            top_k_runs=top_k_runs,
            max_adaptive_runs=top_k_runs if v01_compat else max_adaptive_runs,
            adaptive_high_prob=None if not v01_compat else 0.55,
            max_promoted_events=160 if v01_compat else 280,
            min_prob=0.12,
            mutate_ram=False,
        )
        l1 = mmu.assemble_l1(question, mutate_ram=False)
        l1_text = l1.render_prompt_block()
        l1_toks = l1.total_tokens
        v_cnt = sum(1 for e in l1.entries if e.mode == "VERBATIM")
        p_cnt = sum(1 for e in l1.entries if e.mode == "POINTER")
        selected_runs = [rid for rid, _ in shortlisted]
        mmu_cost = get_thread_cost_usd() - dec_cost_0
        mmu_input_toks = get_thread_input_tokens() - dec_tok_0
    elif arm == "dense_verbatim":
        q_vec = _embed_fn([question[:1800]])[0]
        hits = store.search_run_embeddings_cosine(q_vec, limit=baseline_run_cap, model=embed_model)
        selected_runs = [rid for rid, _ in hits]
        l1_text, l1_toks, v_cnt, p_cnt = _pack_verbatim_l1_from_runs(
            store, selected_runs, budget_tokens=l1_budget_tokens, include_run_header=not v01_compat
        )
    elif arm == "hybrid_verbatim":
        # Format-matched Hybrid Shortlist control (Dense Top-K U FTS5 Top-K via RRF, ZERO Decision MMU!)
        q_vec = _embed_fn([question[:1800]])[0]
        dense_hits = store.search_run_embeddings_cosine(q_vec, limit=dense_top_k, model=embed_model)
        fts_evs = store.search_disk(question, limit=120, use_fts5=True)
        fts_run_scores: dict[int, float] = {}
        for idx, ev in enumerate(fts_evs):
            fts_run_scores[ev.run_id] = fts_run_scores.get(ev.run_id, 0.0) + 1.0 / (idx + 1.0)
        fts_ranked = [rid for rid, _ in sorted(fts_run_scores.items(), key=lambda p: p[1], reverse=True)[:fts_top_k]]
        rrf: dict[int, float] = {}
        for r_idx, (rid, _sim) in enumerate(dense_hits):
            rrf[rid] = rrf.get(rid, 0.0) + 1.0 / (15.0 + r_idx)
        for r_idx, rid in enumerate(fts_ranked):
            rrf[rid] = rrf.get(rid, 0.0) + 1.0 / (15.0 + r_idx)
        selected_runs = [rid for rid, _ in sorted(rrf.items(), key=lambda p: p[1], reverse=True)[:baseline_run_cap]]
        l1_text, l1_toks, v_cnt, p_cnt = _pack_verbatim_l1_from_runs(
            store, selected_runs, budget_tokens=l1_budget_tokens, include_run_header=not v01_compat
        )
    elif arm == "fts5_verbatim":
        fts_evs = store.search_disk(question, limit=120, use_fts5=True)
        run_scores: dict[int, float] = {}
        for idx, ev in enumerate(fts_evs):
            run_scores[ev.run_id] = run_scores.get(ev.run_id, 0.0) + 1.0 / (idx + 1.0)
        selected_runs = [
            rid for rid, _ in sorted(run_scores.items(), key=lambda p: p[1], reverse=True)[:baseline_run_cap]
        ]
        l1_text, l1_toks, v_cnt, p_cnt = _pack_verbatim_l1_from_runs(
            store, selected_runs, budget_tokens=l1_budget_tokens, include_run_header=not v01_compat
        )
    else:
        store.close()
        raise ValueError(f"Unsupported arm: {arm}")
    mmu_latency_s = time.perf_counter() - t_ret

    uses_embeddings = arm != "fts5_verbatim"
    use_hyb_disk = hybrid_search_disk and uses_embeddings
    rdr = _run_agentic_reader(
        store=store,
        chat_client=chat_client,
        reader_model=reader_model,
        question=question,
        l1_text=l1_text,
        temperature=temperature,
        max_tokens=max_tokens,
        embed_fn=_embed_fn if use_hyb_disk else None,
        embed_model=embed_model,
        hybrid_search_disk=use_hyb_disk,
    )
    store.close()

    empty_error = not bool(rdr["answer"].strip())
    if empty_error:
        judge_score, judge_details, judge_cost = (
            0.0,
            [{"error": "empty_reader_answer", "finish_reason": rdr.get("finish_reason")}],
            0.0,
        )
    else:
        judge_score, judge_details, judge_cost = _evaluate_beam_question(
            chat_client=chat_client,
            judge_model=judge_model,
            judge_prompt_template=judge_prompt_template,
            rubric=rubric,
            answer=rdr["answer"],
        )

    amort_emb_toks = (conv_meta["embed_tokens"] / max(1, n_questions_in_conv)) if uses_embeddings else 0.0
    amort_emb_cost = (conv_meta["embed_cost_usd"] / max(1, n_questions_in_conv)) if uses_embeddings else 0.0
    est_unique_rdr_toks = l1_toks + rdr["reader_extra_unique_tokens"]
    total_amort_cost = amort_emb_cost + q_embed_cost + mmu_cost + rdr["reader_cost_usd"]

    return {
        "conversation_id": q_item["conversation_id"],
        "question_idx": q_item["question_idx"],
        "category": category,
        "question": question,
        "answer": rdr["answer"],
        "finish_reason": rdr.get("finish_reason"),
        "empty_error": empty_error,
        "empty_retries": rdr.get("empty_retries", 0),
        "n_rubric_items": len(rubric),
        "judge_score": round(judge_score, 4),
        "judge_details": judge_details,
        "selected_runs": selected_runs,
        "raw_conv_est_tokens": conv_meta["raw_est_tokens"],
        "l1_tokens": l1_toks,
        "l1_verbatim_count": v_cnt,
        "l1_pointer_count": p_cnt,
        "reader_est_unique_tokens": est_unique_rdr_toks,
        "reader_billed_prompt_tokens": rdr["reader_billed_prompt_tokens"],
        "reader_completion_tokens": rdr["reader_completion_tokens"],
        "reader_rounds": rdr["reader_rounds"],
        "used_search_disk": rdr["used_search_disk"],
        "used_recall": rdr["used_recall"],
        "mmu_input_tokens": mmu_input_toks,
        "query_embed_tokens": q_embed_toks,
        "amortized_write_embed_tokens": round(amort_emb_toks, 1),
        "mmu_cost_usd": round(mmu_cost, 6),
        "query_embed_cost_usd": round(q_embed_cost, 6),
        "amortized_write_embed_cost_usd": round(amort_emb_cost, 6),
        "reader_cost_usd": round(rdr["reader_cost_usd"], 6),
        "total_amortized_cost_usd": round(total_amort_cost, 6),
        "judge_cost_usd": round(judge_cost, 6),
        "retrieval_latency_s": round(mmu_latency_s, 3),
        "total_latency_s": round(time.perf_counter() - t0, 3),
    }


def _summarize_arm(results: list[dict[str, Any]], *, expected_questions: int | None = None, failed_count: int = 0) -> dict[str, Any]:
    if not results:
        exp = expected_questions if expected_questions is not None else 0
        return {
            "n_questions": 0,
            "expected_questions": exp,
            "empty_count": 0,
            "failed_count": failed_count,
            "complete": (failed_count == 0 and exp == 0),
            "overall_score": 0.0,
            "overall_pct": 0.0,
            "avg_raw_conv_tokens": 0.0,
            "avg_reader_est_unique_tokens": 0.0,
            "avg_reader_billed_prompt_tokens": 0.0,
            "avg_mmu_input_tokens": 0.0,
            "avg_amortized_write_embed_tokens": 0.0,
            "reader_context_reduction_x": 0.0,
            "billed_reader_reduction_x": 0.0,
            "read_pipeline_reduction_x": 0.0,
            "avg_total_amortized_cost_usd": 0.0,
            "avg_mmu_cost_usd": 0.0,
            "avg_reader_cost_usd": 0.0,
            "total_arm_cost_usd": 0.0,
            "total_judge_cost_usd": 0.0,
            "search_disk_rate": 0.0,
            "recall_rate": 0.0,
            "by_category": {},
        }
    n = len(results)
    empty_count = sum(1 for r in results if r.get("empty_error") or not str(r.get("answer") or "").strip())
    by_cat: dict[str, list[float]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(float(r["judge_score"]))
    cat_summary = {
        k: {"n": len(v), "score": round(sum(v) / len(v), 4)}
        for k, v in sorted(by_cat.items())
    }
    avg_score = sum(float(r["judge_score"]) for r in results) / n
    avg_raw = sum(int(r["raw_conv_est_tokens"]) for r in results) / n
    avg_rdr_est = sum(int(r["reader_est_unique_tokens"]) for r in results) / n
    avg_rdr_billed = sum(int(r["reader_billed_prompt_tokens"]) for r in results) / n
    avg_mmu_tok = sum(int(r["mmu_input_tokens"]) for r in results) / n
    avg_amort_emb = sum(float(r["amortized_write_embed_tokens"]) for r in results) / n
    avg_cost = sum(float(r["total_amortized_cost_usd"]) for r in results) / n
    avg_mmu_cost = sum(float(r["mmu_cost_usd"]) for r in results) / n
    avg_rdr_cost = sum(float(r["reader_cost_usd"]) for r in results) / n
    avg_judge_cost = sum(float(r["judge_cost_usd"]) for r in results) / n
    search_rate = sum(1 for r in results if r["used_search_disk"]) / n
    recall_rate = sum(1 for r in results if r["used_recall"]) / n
    read_pipe_toks = avg_mmu_tok + avg_rdr_est
    return {
        "n_questions": n,
        "expected_questions": expected_questions if expected_questions is not None else n,
        "empty_count": empty_count,
        "failed_count": failed_count,
        "complete": (failed_count == 0 and (expected_questions is None or n >= expected_questions)),
        "overall_score": round(avg_score, 4),
        "overall_pct": round(avg_score * 100.0, 2),
        "avg_raw_conv_tokens": round(avg_raw, 1),
        "avg_reader_est_unique_tokens": round(avg_rdr_est, 1),
        "avg_reader_billed_prompt_tokens": round(avg_rdr_billed, 1),
        "avg_mmu_input_tokens": round(avg_mmu_tok, 1),
        "avg_amortized_write_embed_tokens": round(avg_amort_emb, 1),
        "reader_context_reduction_x": round(avg_raw / max(1.0, avg_rdr_est), 1),
        "billed_reader_reduction_x": round(avg_raw / max(1.0, avg_rdr_billed), 1),
        "read_pipeline_reduction_x": round(avg_raw / max(1.0, read_pipe_toks), 1),
        "avg_total_amortized_cost_usd": round(avg_cost, 6),
        "avg_mmu_cost_usd": round(avg_mmu_cost, 6),
        "avg_reader_cost_usd": round(avg_rdr_cost, 6),
        "total_arm_cost_usd": round(sum(float(r["total_amortized_cost_usd"]) for r in results), 4),
        "total_judge_cost_usd": round(sum(float(r["judge_cost_usd"]) for r in results), 4),
        "search_disk_rate": round(search_rate, 4),
        "recall_rate": round(recall_rate, 4),
        "by_category": cat_summary,
    }


def _count_expected_beam_questions(parquet_paths: list[Path], *, limit_convs: int | None = None) -> int:
    """Pre-count exact expected probing questions without loading the multi-million-token `chat` column."""
    total = 0
    seen = 0
    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            for batch in pf.iter_batches(batch_size=1, row_groups=[rg], columns=["probing_questions"]):
                pq_raw = batch.to_pydict()["probing_questions"][0]
                try:
                    pq_obj = json.loads(pq_raw)
                except Exception:
                    pq_obj = ast.literal_eval(pq_raw)
                for items in pq_obj.values():
                    if isinstance(items, list):
                        total += len(items)
                seen += 1
                if limit_convs is not None and seen >= limit_convs:
                    return total
    return total


def _iter_parquet_conversations(parquet_paths: list[Path], *, limit_convs: int | None = None):
    yielded = 0
    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            for batch in pf.iter_batches(
                batch_size=1,
                row_groups=[rg],
                columns=["conversation_id", "chat", "probing_questions"],
            ):
                d = batch.to_pydict()
                cid = str(d["conversation_id"][0])
                chat = d["chat"][0]
                pq_raw = d["probing_questions"][0]
                try:
                    pq_obj = json.loads(pq_raw)
                except Exception:
                    pq_obj = ast.literal_eval(pq_raw)
                yield cid, chat, pq_obj
                del d, chat, pq_raw, pq_obj
                gc.collect()
                yielded += 1
                if limit_convs is not None and yielded >= limit_convs:
                    return


def main() -> None:
    parser = argparse.ArgumentParser(description="Official BEAM (1M / 10M) Paired Benchmark for KerneLLM")
    parser.add_argument("--tier", choices=["1M", "10M"], required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["fts5_verbatim", "dense_verbatim", "hybrid_verbatim", "ck_hybrid"],
        choices=["ck_hybrid", "hybrid_verbatim", "dense_verbatim", "fts5_verbatim"],
    )
    parser.add_argument("--reader-model", default="openai/gpt-5.6-luna")
    parser.add_argument("--decision-model", default="google/gemini-decision-2")
    parser.add_argument("--embed-model", default="openai/text-embedding-3-small")
    parser.add_argument("--judge-model", default="openai/gpt-4.1-mini")
    parser.add_argument("--top-k-runs", type=int, default=8)
    parser.add_argument("--max-adaptive-runs", type=int, default=None)
    parser.add_argument("--hybrid-search-disk", action="store_true")
    parser.add_argument("--l1-budget", type=int, default=MMUConfig().l1_budget_tokens)
    parser.add_argument("--dense-top-k", type=int, default=45)
    parser.add_argument("--fts-top-k", type=int, default=20)
    parser.add_argument(
        "--v01-compat",
        action="store_true",
        help="Reproduce the committed v0.1 3-arm BEAM-10M configuration (no L1 headroom fill, no zero-drop pointers, no run-header propagation, fixed top_k_runs)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--limit-convs", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--db-cache-dir", default=None, help="Optional directory to reuse ingested+embedded per-conv SQLite DBs across models/runs")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow running on a dirty git working tree (for local dev only)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompts-py", default="data/beam/official_eval/prompts.py")
    args = parser.parse_args()
    if args.v01_compat and args.hybrid_search_disk:
        parser.error("--v01-compat cannot be combined with --hybrid-search-disk (v0.1 used pure FTS5 search_memory_disk).")

    git_commit, git_dirty = ensure_clean_git_tree(allow_dirty=args.allow_dirty)

    # Load .env from cwd or repo root if OPENROUTER_API_KEY not already set
    if not os.environ.get("OPENROUTER_API_KEY"):
        for cand in (Path(".env"), Path(__file__).resolve().parents[1] / ".env"):
            if cand.exists():
                for line in cand.read_text().splitlines():
                    if line.startswith("OPENROUTER_API_KEY="):
                        os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
                if os.environ.get("OPENROUTER_API_KEY"):
                    break

    judge_prompt = load_official_beam_judge_prompt(Path(args.prompts_py))
    if args.tier == "10M":
        pq_paths = [Path("data/beam/10M-0.parquet"), Path("data/beam/10M-1.parquet")]
    else:
        pq_paths = [Path("data/beam/1M.parquet")]
    dataset_sha256 = sha256_files([*pq_paths, Path(args.prompts_py)])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mmu_defaults = (
        MMUConfig(
            l1_budget_tokens=args.l1_budget,
            packing_mode="budget_fill",
            l1_ram_fill_min_rel=1.0,
            zero_silent_drops=False,
            propagate_run_headers=False,
            max_adaptive_runs=args.top_k_runs,
            constraint_top_k=0,
        )
        if args.v01_compat
        else MMUConfig(l1_budget_tokens=args.l1_budget)
    )

    state: dict[str, Any] = {
        "benchmark": f"BEAM-{args.tier}",
        "source": "Mohammadta/BEAM-10M" if args.tier == "10M" else "Mohammadta/BEAM",
        "evaluator": (
            "official mohammadtavakoli78/BEAM unified_llm_judge_base_prompt "
            "(llm_judge_score across all 10 categories; secondary event_ordering Kendall-tau*F1 not computed)"
        ),
        "config": {
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "dataset_sha256": dataset_sha256,
            "reader_prompt_sha256": sha256_text(_BEAM_READER_SYSTEM),
            "v01_compat": args.v01_compat,
            "tier": args.tier,
            "arms": args.arms,
            "reader_model": args.reader_model,
            "decision_model": args.decision_model,
            "embed_model": args.embed_model,
            "judge_model": args.judge_model,
            "top_k_runs": args.top_k_runs,
            "max_adaptive_runs": args.top_k_runs if args.v01_compat else (args.max_adaptive_runs or mmu_defaults.max_adaptive_runs),
            "max_adaptive_runs_note": "applies to ck_hybrid only; verbatim baseline arms use fixed top_k_runs",
            "hybrid_search_disk": args.hybrid_search_disk,
            "hybrid_search_disk_note": "enabled for embedding arms (dense/hybrid/ck); fts5_verbatim uses pure FTS5",
            "l1_budget_tokens": args.l1_budget,
            "packing_mode": mmu_defaults.packing_mode,
            "use_chunk_embeddings": not args.v01_compat,
            "constraint_top_k": mmu_defaults.constraint_top_k,
            "dense_top_k": args.dense_top_k,
            "fts_top_k": args.fts_top_k,
            "max_promoted_events": 160 if args.v01_compat else 280,
            "mmu_l1_ram_fill_min_rel": mmu_defaults.l1_ram_fill_min_rel,
            "mmu_zero_silent_drops": mmu_defaults.zero_silent_drops,
            "mmu_propagate_run_headers": mmu_defaults.propagate_run_headers,
            "mmu_zero_drop_min_run_prob": mmu_defaults.zero_drop_min_run_prob,
            "mmu_zero_drop_min_event_rel": mmu_defaults.zero_drop_min_event_rel,
            "mmu_max_fallback_pointers": mmu_defaults.max_fallback_pointers,
            "mmu_config": dataclasses.asdict(mmu_defaults),
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "limit_convs": args.limit_convs,
        },
        "conversations": {},
        "arms": {arm: {"results": [], "summary": {}} for arm in args.arms},
    }
    if out_path.exists():
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        validate_resume_config(
            loaded.get("config"),
            state["config"],
            checked_keys=(
                "git_commit",
                "git_dirty",
                "dataset_sha256",
                "reader_prompt_sha256",
                "tier",
                "v01_compat",
                "reader_model",
                "decision_model",
                "embed_model",
                "judge_model",
                "top_k_runs",
                "max_adaptive_runs",
                "hybrid_search_disk",
                "l1_budget_tokens",
                "packing_mode",
                "use_chunk_embeddings",
                "constraint_top_k",
                "dense_top_k",
                "fts_top_k",
                "max_promoted_events",
                "mmu_l1_ram_fill_min_rel",
                "mmu_zero_silent_drops",
                "mmu_propagate_run_headers",
                "mmu_zero_drop_min_run_prob",
                "mmu_zero_drop_min_event_rel",
                "mmu_max_fallback_pointers",
                "mmu_config",
                "temperature",
                "max_tokens",
                "limit_convs",
            ),
            out_path=out_path,
        )
        state["conversations"] = loaded.get("conversations", {})
        merged_arms: dict[str, Any] = dict(loaded.get("arms") or {})
        for arm in args.arms:
            merged_arms.setdefault(arm, {"results": [], "summary": {}})
        state["arms"] = merged_arms
        state["config"]["arms"] = sorted(merged_arms.keys())

    chat_client = OpenRouterChatClient(timeout_seconds=120.0)
    decisions_provider = (
        OpenRouterDecisionsProvider(model=args.decision_model)
        if "ck_hybrid" in args.arms
        else None
    )

    total_expected_q = _count_expected_beam_questions(pq_paths, limit_convs=args.limit_convs)
    failed_by_arm: dict[str, int] = {arm: 0 for arm in args.arms}
    try:
        for cid, chat, pq_obj in _iter_parquet_conversations(pq_paths, limit_convs=args.limit_convs):
            # Flatten probing questions deterministically
            questions: list[dict[str, Any]] = []
            q_idx = 0
            for cat in sorted(pq_obj.keys()):
                items = pq_obj[cat]
                if not isinstance(items, list):
                    continue
                for it in items:
                    questions.append(
                        {
                            "conversation_id": cid,
                            "question_idx": q_idx,
                            "category": cat,
                            "question": it["question"],
                            "rubric": it.get("rubric") or [],
                        }
                    )
                    q_idx += 1

            # Check if every requested arm already finished all questions for this conv
            need_any = False
            for arm in args.arms:
                done_keys = {
                    (r["conversation_id"], r["question_idx"])
                    for r in state["arms"][arm]["results"]
                }
                if any((cid, q["question_idx"]) not in done_keys for q in questions):
                    need_any = True
                    break
            if not need_any:
                print(f"[BEAM-{args.tier}] conv={cid} already complete across all arms, skipping.", flush=True)
                continue

            runs_data = _extract_beam_runs(chat, tier=args.tier)
            del chat
            gc.collect()

            cache_root = Path(args.db_cache_dir).expanduser().resolve() if args.db_cache_dir else None
            use_chunk = not args.v01_compat
            embed_tag = "uchunk" if use_chunk else "run"
            embed_hash = hashlib.sha256(args.embed_model.encode("utf-8")).hexdigest()[:8]
            if cache_root is not None:
                cache_root.mkdir(parents=True, exist_ok=True)
                db_path = cache_root / f"beam_{args.tier}_c{cid}_{embed_tag}_{embed_hash}.sqlite"
                meta_path = cache_root / f"beam_{args.tier}_c{cid}_{embed_tag}_{embed_hash}.meta.json"
                if db_path.exists() and meta_path.exists():
                    conv_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    del runs_data
                    gc.collect()
                    print(
                        f"[BEAM-{args.tier}] conv={cid} CACHE HIT ({db_path.name}): "
                        f"~{conv_meta['raw_est_tokens']/1e6:.2f}M raw tok | {conv_meta['n_runs']} runs | "
                        f"chunks={conv_meta.get('n_chunks', conv_meta['n_runs'])}",
                        flush=True,
                    )
                else:
                    if db_path.exists():
                        db_path.unlink()
                    print(
                        f"[BEAM-{args.tier}] conv={cid}: ingesting {len(runs_data)} runs into cached KernelStore ({embed_tag})...",
                        flush=True,
                    )
                    conv_meta = ingest_and_embed_conversation(
                        db_path,
                        runs_data,
                        chat_client=chat_client,
                        embed_model=args.embed_model,
                        use_chunk_embeddings=use_chunk,
                    )
                    meta_path.write_text(json.dumps(conv_meta, indent=2), encoding="utf-8")
                    del runs_data
                    gc.collect()
                    print(
                        f"[BEAM-{args.tier}] conv={cid} READY: ~{conv_meta['raw_est_tokens']/1e6:.2f}M raw tok | "
                        f"{conv_meta['n_runs']} runs | {conv_meta['n_events']} turns | "
                        f"chunks={conv_meta.get('n_chunks', conv_meta['n_runs'])} | "
                        f"ingest={conv_meta['ingest_wall_s']}s | embed={conv_meta['embed_wall_s']}s "
                        f"({conv_meta['embed_tokens']:,} tok, ${conv_meta['embed_cost_usd']:.4f})",
                        flush=True,
                    )
                tmp_ctx = None
            else:
                tmp_ctx = tempfile.TemporaryDirectory(prefix=f"beam_{args.tier}_c{cid}_")
                db_path = Path(tmp_ctx.name) / f"conv_{cid}.sqlite"
                print(
                    f"[BEAM-{args.tier}] conv={cid}: ingesting {len(runs_data)} runs into real KernelStore ({embed_tag})...",
                    flush=True,
                )
                conv_meta = ingest_and_embed_conversation(
                    db_path,
                    runs_data,
                    chat_client=chat_client,
                    embed_model=args.embed_model,
                    use_chunk_embeddings=use_chunk,
                )
                del runs_data
                gc.collect()
                print(
                    f"[BEAM-{args.tier}] conv={cid} READY: ~{conv_meta['raw_est_tokens']/1e6:.2f}M raw tok | "
                    f"{conv_meta['n_runs']} runs | {conv_meta['n_events']} turns | "
                    f"chunks={conv_meta.get('n_chunks', conv_meta['n_runs'])} | "
                    f"ingest={conv_meta['ingest_wall_s']}s | embed={conv_meta['embed_wall_s']}s "
                    f"({conv_meta['embed_tokens']:,} tok, ${conv_meta['embed_cost_usd']:.4f})",
                    flush=True,
                )

            try:
                state["conversations"][cid] = conv_meta
                for arm in args.arms:
                    done_keys = {
                        (r["conversation_id"], r["question_idx"])
                        for r in state["arms"][arm]["results"]
                    }
                    pending = [q for q in questions if (cid, q["question_idx"]) not in done_keys]
                    if not pending:
                        continue

                    t_arm = time.perf_counter()
                    arm_new: list[dict[str, Any]] = []
                    with ThreadPoolExecutor(max_workers=args.workers) as ex:
                        futs = {
                            ex.submit(
                                _solve_one_question,
                                db_path=db_path,
                                arm=arm,
                                q_item=q,
                                chat_client=chat_client,
                                decisions_provider=decisions_provider,
                                reader_model=args.reader_model,
                                judge_model=args.judge_model,
                                judge_prompt_template=judge_prompt,
                                embed_model=args.embed_model,
                                top_k_runs=args.top_k_runs,
                                max_adaptive_runs=args.max_adaptive_runs,
                                l1_budget_tokens=args.l1_budget,
                                dense_top_k=args.dense_top_k,
                                fts_top_k=args.fts_top_k,
                                hybrid_search_disk=args.hybrid_search_disk,
                                v01_compat=args.v01_compat,
                                temperature=args.temperature,
                                max_tokens=args.max_tokens,
                                conv_meta=conv_meta,
                                n_questions_in_conv=len(questions),
                            ): q
                            for q in pending
                        }
                        for fut in as_completed(futs):
                            q_meta = futs[fut]
                            try:
                                arm_new.append(fut.result())
                            except Exception as err:  # noqa: BLE001
                                failed_by_arm[arm] = failed_by_arm.get(arm, 0) + 1
                                print(
                                    f"  [ERROR] arm={arm} conv={cid} q={q_meta['question_idx']}: {type(err).__name__}: {err}",
                                    flush=True,
                                )

                    state["arms"][arm]["results"].extend(arm_new)
                    state["arms"][arm]["results"].sort(
                        key=lambda r: (int(r["conversation_id"]), int(r["question_idx"]))
                    )
                    state["arms"][arm]["summary"] = _summarize_arm(
                        state["arms"][arm]["results"],
                        expected_questions=total_expected_q,
                        failed_count=failed_by_arm.get(arm, 0),
                    )
                    out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

                    conv_sc = sum(r["judge_score"] for r in arm_new) / max(1, len(arm_new))
                    s = state["arms"][arm]["summary"]
                    print(
                        f"  [{arm}] conv={cid} ({len(arm_new)}q in {time.perf_counter()-t_arm:.1f}s): "
                        f"conv_score={conv_sc*100:.1f}% | cum={s['overall_pct']:.2f}% (N={s['n_questions']}) | "
                        f"rdr_est={s['avg_reader_est_unique_tokens']:.0f}t | rdr_billed={s['avg_reader_billed_prompt_tokens']:.0f}t | "
                        f"$/q=${s['avg_total_amortized_cost_usd']:.4f}",
                        flush=True,
                    )
            finally:
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()

        # Recompute and persist final summaries for all arms even if trailing convs were skipped on resume
        for arm in args.arms:
            state["arms"][arm]["summary"] = _summarize_arm(
                state["arms"][arm]["results"],
                expected_questions=total_expected_q,
                failed_count=failed_by_arm.get(arm, 0),
            )
        out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

        # Print final paired summary
        print("\n=== FINAL BEAM SUMMARY ===", flush=True)
        for arm in args.arms:
            s = state["arms"][arm]["summary"]
            print(
                f"  {arm:16s} | N={s.get('n_questions', 0):3d} | Score={s.get('overall_pct', 0):6.2f}% | "
                f"Raw={s.get('avg_raw_conv_tokens', 0)/1e6:.2f}M | "
                f"RdrEst={s.get('avg_reader_est_unique_tokens', 0):6.0f}t ({s.get('reader_context_reduction_x', 0):6.0f}x) | "
                f"RdrBilled={s.get('avg_reader_billed_prompt_tokens', 0):6.0f}t | "
                f"MMU={s.get('avg_mmu_input_tokens', 0):6.0f}t | "
                f"$/q=${s.get('avg_total_amortized_cost_usd', 0):.4f} | "
                f"ArmTotal=${s.get('total_arm_cost_usd', 0):.2f} | Judge=${s.get('total_judge_cost_usd', 0):.2f}",
                flush=True,
            )
    finally:
        if decisions_provider is not None and hasattr(decisions_provider, "close"):
            decisions_provider.close()
        chat_client.close()


if __name__ == "__main__":
    main()
