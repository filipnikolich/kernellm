"""Official LoCoMo (Snap Research) 4-Arm Benchmark Runner using locked HEAD KerneLLM.

Dataset: `snap-research/locomo` (`data/locomo/locomo10.json`, 10 multi-session dialogues,
1,540 standard QA across Categories 1-4 + 446 Category-5 adversarial abstention QA = 1,986 total).

Fair 4-arm comparison on identical locked HEAD `MMUConfig` defaults, identical reader prompt,
identical `temperature = 0.0`, and real OpenRouter API `prompt_tokens` billing:
  1. `full_context`   : Full verbatim conversation history (clean tool-free prompt)
  2. `fts5_verbatim`  : SQLite FTS5 Okapi BM25 top-k sessions packed verbatim + agentic recall/search
  3. `dense_verbatim` : Dense embedding (`openai/text-embedding-3-small`) top-k sessions verbatim + agentic recall/search
  4. `ck_head`        : KerneLLM Decision MMU (locked HEAD `MMUConfig` defaults) + agentic recall/search

Evaluated with BOTH:
  - Deterministic Token F1 (lightweight normalized token overlap for Cat 1-4)
  - LLM-as-Judge (`openai/gpt-4.1-mini`, `temperature = 0.0`, binary CORRECT/WRONG equivalence prompt).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import re
import string
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from benchmarks._harness_common import (
        GENERIC_FULLCTX_SYSTEM,
        GENERIC_MEMORY_READER_SYSTEM,
        chat_final_with_empty_retry,
        ensure_clean_git_tree,
        sha256_files,
        sha256_text,
        validate_resume_config,
    )
except ImportError:
    from _harness_common import (  # type: ignore[no-redef]
        GENERIC_FULLCTX_SYSTEM,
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
from kernellm.models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, ScopeKind
from kernellm.store import KernelStore


_CAT_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}

_LOCOMO_READER_SYSTEM = GENERIC_MEMORY_READER_SYSTEM
_LOCOMO_FULLCTX_SYSTEM = GENERIC_FULLCTX_SYSTEM

_MEMORY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "recall_events",
            "description": "Fetch exact VERBATIM turns from Disk for one or more integer event IDs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Integer event IDs (max 12).",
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
            "description": "Search cold Disk for keywords, names, dates, or concepts and return matching verbatim excerpts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]

_LOCOMO_JUDGE_PROMPT = """Your task is to label an answer to a question as 'CORRECT' or 'WRONG'.
You will be given:
(1) a question about a conversation,
(2) a gold (ground truth) answer,
(3) a generated answer to grade.

Be generous with equivalent phrasing, date formatting (e.g. '7 May 2023' vs 'May 7, 2023'), or extra accurate context, as long as the generated answer clearly contains the core factual information of the gold answer without contradicting it.
For abstention/unanswerable questions (where the gold answer indicates the information is not mentioned / unanswerable), mark 'CORRECT' if the generated answer appropriately abstains or states it is not mentioned, and 'WRONG' if it hallucinates an answer.

Question: {question}
Gold Answer: {gold_answer}
Generated Answer: {generated_answer}

Respond with ONLY one word: CORRECT or WRONG."""


def _load_dotenv() -> None:
    if os.environ.get("OPENROUTER_API_KEY"):
        return
    env_p = Path(".env")
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")


def _normalize_text(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gold: str) -> float:
    p_toks = _normalize_text(pred).split()
    g_toks = _normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def _extract_sessions(conv_obj: dict[str, Any]) -> list[tuple[int, str, list[dict[str, Any]]]]:
    """Extract ordered (session_num, date_time_str, turns) from a LoCoMo conversation object."""
    sess_nums: list[int] = []
    for k in conv_obj.keys():
        m = re.fullmatch(r"session_(\d+)", k)
        if m:
            sess_nums.append(int(m.group(1)))
    sess_nums.sort()
    out: list[tuple[int, str, list[dict[str, Any]]]] = []
    for snum in sess_nums:
        turns = conv_obj.get(f"session_{snum}") or []
        dt = str(conv_obj.get(f"session_{snum}_date_time") or f"Session {snum}")
        if turns:
            out.append((snum, dt, turns))
    return out


def _ingest_locomo_conversation(
    db_path: Path,
    conv_obj: dict[str, Any],
    *,
    chat_client: OpenRouterChatClient,
    embed_model: str,
) -> dict[str, Any]:
    """Ingest one LoCoMo conversation into real `KernelStore` + full-session persistent `chunk_embeddings`."""
    t0 = time.perf_counter()
    sessions = _extract_sessions(conv_obj)
    store = KernelStore(db_path)
    raw_chars = 0
    total_events = 0
    chunk_embed_items: list[tuple[int, int, int, str]] = []

    with store.batch():
        for snum, dt, turns in sessions:
            first_txt = str(turns[0].get("text") or "")
            hdr = f"[Session {snum} | Date: {dt}]"
            trigger = f"{hdr} {first_txt[:220]}"
            rec = store.start_run(trigger_prompt=trigger, provider_name="locomo_ingest")
            run_evs = []
            for idx, turn in enumerate(turns):
                speaker = str(turn.get("speaker") or "Speaker")
                dia_id = str(turn.get("dia_id") or "")
                txt = str(turn.get("text") or "")
                caption = str(turn.get("blip_caption") or "").strip()
                body = f"{speaker} ({dia_id}): {txt}"
                if caption:
                    body += f" [Image: {caption}]"
                raw_chars += len(body)
                content = f"{hdr} {body}" if idx == 0 else body
                ev = store.append_event(
                    rec.run_id,
                    EventKind.USER_MESSAGE if idx % 2 == 0 else EventKind.ASSISTANT_TEXT,
                    content,
                )
                store.save_axes(
                    IntrinsicAxes(
                        event_id=ev.id,
                        epistemic_kind=EpistemicKind.FACT,
                        epistemic_probs={EpistemicKind.FACT.value: 0.5},
                        authority=AuthorityKind.USER_EXPLICIT,
                        authority_probs={AuthorityKind.USER_EXPLICIT.value: 1.0},
                        scope=ScopeKind.GLOBAL,
                        scope_probs={ScopeKind.GLOBAL.value: 1.0},
                        reconstructibility=0.0,
                        state_delta=0.5,
                        in_ram=False,
                        last_accessed_run=rec.run_id,
                        access_count=1,
                    )
                )
                run_evs.append(ev)
                total_events += 1
            store.finish_run(rec.run_id)
            for eid, cidx, ctxt in store.build_deterministic_run_chunks(
                run_evs, run_header=hdr, chunk_chars=1800, overlap_chars=200, include_assistant=True
            ):
                chunk_embed_items.append((rec.run_id, eid, cidx, ctxt))

    ingest_s = time.perf_counter() - t0
    t_emb = time.perf_counter()
    emb_cost = 0.0
    emb_toks = 0
    all_rows: list[tuple[int, int, int, list[float]]] = []
    for i in range(0, len(chunk_embed_items), 128):
        batch = chunk_embed_items[i : i + 128]
        vecs, bc, bt = chat_client.embed([txt for _, _, _, txt in batch], model=embed_model)
        emb_cost += bc
        emb_toks += bt
        all_rows.extend(
            (rid, eid, cidx, vec) for (rid, eid, cidx, _), vec in zip(batch, vecs)
        )
    with store.batch():
        store.save_chunk_embeddings_batch(all_rows, model=embed_model)
    emb_s = time.perf_counter() - t_emb
    store.close()
    return {
        "n_sessions": len(sessions),
        "n_events": total_events,
        "n_chunks": len(all_rows),
        "raw_est_tokens": max(1, raw_chars // 4),
        "ingest_wall_s": round(ingest_s, 3),
        "embed_wall_s": round(emb_s, 3),
        "embed_tokens": emb_toks,
        "embed_cost_usd": round(emb_cost, 6),
    }


def _pack_verbatim_l1_from_runs(
    store: KernelStore,
    run_ids: list[int],
    *,
    budget_tokens: int,
) -> tuple[str, int, int, int]:
    evs = store.get_events_for_runs(run_ids)
    header_by_run = {r.run_id: _extract_run_header(r.trigger_prompt) for r in store.list_runs()}
    rank = {rid: i for i, rid in enumerate(run_ids)}
    evs.sort(key=lambda e: (rank.get(e.run_id, 999999), e.id))

    lines: list[str] = ["=== L1 MEMORY CONTEXT (VERBATIM + DETERMINISTIC POINTERS) ==="]
    used_toks = estimate_tokens(lines[0])
    v_cnt = 0
    p_cnt = 0
    for ev in evs:
        r_hdr = header_by_run.get(ev.run_id, "")
        hdr_part = f" {r_hdr}" if r_hdr else ""
        v_line = f"[VERBATIM evt_{ev.id} run_{ev.run_id}{hdr_part}]\n{ev.content}"
        v_tok = estimate_tokens(v_line)
        if used_toks + v_tok <= budget_tokens:
            lines.append(v_line)
            used_toks += v_tok
            v_cnt += 1
        else:
            snippet = ev.content[:120].replace("\n", " ")
            p_line = f"[POINTER evt_{ev.id} run_{ev.run_id}{hdr_part}] {snippet}"
            p_tok = estimate_tokens(p_line)
            if used_toks + p_tok <= budget_tokens:
                lines.append(p_line)
                used_toks += p_tok
                p_cnt += 1
    return "\n\n".join(lines), used_toks, v_cnt, p_cnt


def _run_reader(
    *,
    store: KernelStore,
    chat_client: OpenRouterChatClient,
    reader_model: str,
    question: str,
    l1_text: str,
    full_context: bool,
    temperature: float,
    max_tokens: int,
    embed_fn: Any = None,
    embed_model: str = "openai/text-embedding-3-small",
) -> dict[str, Any]:
    if full_context:
        msg, c_usd, pt, ct, finish_reason, empty_retries = chat_final_with_empty_retry(
            chat_client,
            model=reader_model,
            messages=[
                {"role": "system", "content": _LOCOMO_FULLCTX_SYSTEM},
                {"role": "user", "content": f"{l1_text}\n\n=== QUESTION ===\n{question}"},
            ],
            tools=None,
            temperature=temperature,
            max_tokens=max_tokens,
            max_empty_retries=2,
        )
        return {
            "answer": str(msg.get("content") or "").strip(),
            "finish_reason": finish_reason,
            "empty_retries": empty_retries,
            "reader_cost_usd": c_usd,
            "reader_billed_prompt_tokens": pt,
            "reader_completion_tokens": ct,
            "extra_unique_tokens": 0,
            "used_search_disk": False,
            "used_recall": False,
            "rounds": 1,
        }

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _LOCOMO_READER_SYSTEM},
        {"role": "user", "content": f"{l1_text}\n\n=== QUESTION ===\n{question}"},
    ]
    total_cost = 0.0
    billed_pt = 0
    billed_ct = 0
    extra_toks = 0
    used_search = False
    used_recall = False
    recalled_ids: set[int] = set()
    import math

    header_by_run = {r.run_id: _extract_run_header(r.trigger_prompt) for r in store.list_runs()}
    final_answer = ""
    finish_reason: str | None = None
    empty_retries = 0
    rounds = 0

    for rnd in range(4):
        rounds += 1
        allow_tools = rnd < 3
        req_msgs = messages
        if not allow_tools:
            req_msgs = [
                *messages,
                {
                    "role": "user",
                    "content": "Tool budget reached. Provide your complete, grounded final answer now without calling any more tools.",
                },
            ]
        msg, c_usd, pt, ct = chat_client.chat(
            model=reader_model,
            messages=req_msgs,
            tools=_MEMORY_TOOLS,
            tool_choice="auto" if allow_tools else "none",
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_cost += c_usd
        billed_pt += pt
        billed_ct += ct
        finish_reason = msg.get("_finish_reason")
        tcs = msg.get("tool_calls") or []
        content = str(msg.get("content") or "").strip()
        if not tcs or not allow_tools:
            final_answer = content
            break
        valid_tcs = [tc for tc in tcs if isinstance(tc, dict)]
        if not valid_tcs:
            final_answer = content
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": valid_tcs})
        for tc_idx, tc in enumerate(valid_tcs):
            tc_id = str(tc.get("id") or f"call_{rnd}_{tc_idx}")
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            fname = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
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
                parts = []
                for ev in evs:
                    r_hdr = header_by_run.get(ev.run_id, "")
                    hdr_part = f" {r_hdr}" if r_hdr else ""
                    ch = f"[VERBATIM evt_{ev.id} run_{ev.run_id}{hdr_part}]\n{ev.content}"
                    parts.append(ch)
                    if ev.id not in recalled_ids:
                        recalled_ids.add(ev.id)
                        extra_toks += estimate_tokens(ch)
                tool_out = "\n\n".join(parts) if parts else "No events found."
            elif fname == "search_memory_disk":
                used_search = True
                q = str(args.get("query") or question)
                raw_lim = args.get("limit", 10)
                try:
                    lim = 10 if (isinstance(raw_lim, bool) or (isinstance(raw_lim, float) and not math.isfinite(raw_lim))) else max(1, min(15, int(raw_lim)))
                except (TypeError, ValueError, OverflowError):
                    lim = 10
                if embed_fn is not None:
                    q_vec = embed_fn([q[:1800]])[0]
                    hits = store.search_disk_hybrid(q, query_vector=q_vec, limit=lim, embedding_model=embed_model)
                else:
                    hits = store.search_disk(q, limit=lim, use_fts5=True)
                parts = []
                for ev in hits:
                    r_hdr = header_by_run.get(ev.run_id, "")
                    hdr_part = f" {r_hdr}" if r_hdr else ""
                    ch = f"[DISK_HIT evt_{ev.id} run_{ev.run_id}{hdr_part}]\n{ev.content[:1200]}"
                    parts.append(ch)
                    if ev.id not in recalled_ids:
                        recalled_ids.add(ev.id)
                        extra_toks += estimate_tokens(ch)
                tool_out = "\n\n".join(parts) if parts else "No matching events found."
            else:
                tool_out = f"Unknown tool: {fname}"
            messages.append({"role": "tool", "tool_call_id": tc_id, "name": fname, "content": tool_out})

    if not final_answer:
        gathered = [str(m["content"]) for m in messages[2:] if m.get("role") == "tool" and m.get("content")]
        extra_block = "\n\n=== ADDITIONAL DISK EVIDENCE ===\n" + "\n\n".join(gathered) if gathered else ""
        flat_msgs = [
            {"role": "system", "content": _LOCOMO_READER_SYSTEM},
            {"role": "user", "content": f"{l1_text}{extra_block}\n\n=== QUESTION ===\n{question}\n\nProvide your final answer now."},
        ]
        msg, c_usd, pt, ct, finish_reason, empty_retries = chat_final_with_empty_retry(
            chat_client,
            model=reader_model,
            messages=flat_msgs,
            tools=None,
            temperature=temperature,
            max_tokens=max_tokens,
            max_empty_retries=2,
        )
        total_cost += c_usd
        billed_pt += pt
        billed_ct += ct
        final_answer = str(msg.get("content") or "").strip()

    return {
        "answer": final_answer,
        "finish_reason": finish_reason,
        "empty_retries": empty_retries,
        "reader_cost_usd": total_cost,
        "reader_billed_prompt_tokens": billed_pt,
        "reader_completion_tokens": billed_ct,
        "extra_unique_tokens": extra_toks,
        "used_search_disk": used_search,
        "used_recall": used_recall,
        "rounds": rounds,
    }


def _solve_one_qa(
    *,
    db_path: Path,
    arm: str,
    sample_id: str,
    qa_idx: int,
    qa_item: dict[str, Any],
    chat_client: OpenRouterChatClient,
    decisions_provider: OpenRouterDecisionsProvider | None,
    reader_model: str,
    judge_model: str,
    embed_model: str,
    top_k_runs: int,
    l1_budget_tokens: int,
    temperature: float,
    max_tokens: int,
    conv_meta: dict[str, Any],
    n_qa_in_conv: int,
) -> dict[str, Any]:
    store = KernelStore(db_path)
    question = str(qa_item["question"])
    cat = int(qa_item["category"])
    is_adv = cat == 5
    gold_answer = (
        "Not mentioned in the conversation (unanswerable / false premise)."
        if is_adv
        else str(qa_item.get("answer") or "")
    )

    q_embed_cost = 0.0
    q_embed_toks = 0
    mmu_cost = 0.0
    mmu_input_toks = 0

    def _embed_fn(texts: list[str]) -> list[list[float]]:
        nonlocal q_embed_cost, q_embed_toks
        vecs, c_usd, ptok = chat_client.embed(texts, model=embed_model)
        q_embed_cost += c_usd
        q_embed_toks += ptok
        return vecs

    baseline_run_cap = max(top_k_runs, MMUConfig(l1_budget_tokens=l1_budget_tokens).max_adaptive_runs)
    if arm == "full_context":
        all_evs = store.list_all_events()
        l1_text = "\n".join(ev.content for ev in all_evs)
        l1_toks = estimate_tokens(l1_text)
    elif arm == "ck_head":
        assert decisions_provider is not None
        dec_cost_0 = get_thread_cost_usd()
        dec_tok_0 = get_thread_input_tokens()
        # Locked shipped HEAD MMUConfig defaults!
        mmu = CognitiveMMU(store, decisions_provider, config=MMUConfig(l1_budget_tokens=l1_budget_tokens))
        mmu.page_directory_shortlist(
            question,
            top_k_runs=top_k_runs,
            max_promoted_events=220,
            min_prob=0.12,
            mutate_ram=False,
        )
        l1 = mmu.assemble_l1(question, mutate_ram=False)
        l1_text = l1.render_prompt_block()
        l1_toks = l1.total_tokens
        mmu_cost = get_thread_cost_usd() - dec_cost_0
        mmu_input_toks = get_thread_input_tokens() - dec_tok_0
    elif arm == "dense_verbatim":
        q_vec = _embed_fn([question[:1800]])[0]
        hits = store.search_run_embeddings_cosine(q_vec, limit=baseline_run_cap, model=embed_model)
        l1_text, l1_toks, _, _ = _pack_verbatim_l1_from_runs(
            store, [rid for rid, _ in hits], budget_tokens=l1_budget_tokens
        )
    elif arm == "fts5_verbatim":
        fts_evs = store.search_disk(question, limit=120, use_fts5=True)
        scores: dict[int, float] = {}
        for idx, ev in enumerate(fts_evs):
            scores[ev.run_id] = scores.get(ev.run_id, 0.0) + 1.0 / (idx + 1.0)
        sel = [rid for rid, _ in sorted(scores.items(), key=lambda p: p[1], reverse=True)[:baseline_run_cap]]
        l1_text, l1_toks, _, _ = _pack_verbatim_l1_from_runs(store, sel, budget_tokens=l1_budget_tokens)
    else:
        store.close()
        raise ValueError(f"Unsupported arm: {arm}")

    rdr = _run_reader(
        store=store,
        chat_client=chat_client,
        reader_model=reader_model,
        question=question,
        l1_text=l1_text,
        full_context=(arm == "full_context"),
        temperature=temperature,
        max_tokens=max_tokens,
        embed_fn=_embed_fn if arm == "dense_verbatim" else None,
        embed_model=embed_model,
    )
    store.close()

    empty_error = not bool(rdr["answer"].strip())
    if empty_error:
        j_raw = "EMPTY_ANSWER_ERROR"
        j_cost = 0.0
        j_correct = 0
        f1 = 0.0
    else:
        j_prompt = _LOCOMO_JUDGE_PROMPT.format(
            question=question,
            gold_answer=gold_answer,
            generated_answer=rdr["answer"],
        )
        j_msg, j_cost, _, _ = chat_client.chat(
            model=judge_model,
            messages=[{"role": "user", "content": j_prompt}],
            temperature=0.0,
            max_tokens=16,
        )
        j_raw = str(j_msg.get("content") or "").strip().upper()
        j_correct = 1 if (re.search(r"\bCORRECT\b", j_raw) and not re.search(r"\b(INCORRECT|WRONG)\b", j_raw)) else 0
        f1 = 0.0 if is_adv else _token_f1(rdr["answer"], gold_answer)

    amort_emb_cost = (conv_meta["embed_cost_usd"] / max(1, n_qa_in_conv)) if arm == "dense_verbatim" else 0.0
    tot_cost = mmu_cost + q_embed_cost + amort_emb_cost + rdr["reader_cost_usd"]
    return {
        "sample_id": sample_id,
        "qa_idx": qa_idx,
        "category": cat,
        "category_name": _CAT_NAMES.get(cat, str(cat)),
        "question": question,
        "gold_answer": gold_answer,
        "answer": rdr["answer"],
        "finish_reason": rdr.get("finish_reason"),
        "empty_error": empty_error,
        "empty_retries": rdr.get("empty_retries", 0),
        "judge_correct": j_correct,
        "judge_raw": j_raw[:32],
        "token_f1": round(f1, 4),
        "raw_conv_est_tokens": conv_meta["raw_est_tokens"],
        "l1_tokens": l1_toks,
        "reader_est_unique_tokens": l1_toks + rdr["extra_unique_tokens"],
        "reader_billed_prompt_tokens": rdr["reader_billed_prompt_tokens"],
        "reader_completion_tokens": rdr["reader_completion_tokens"],
        "mmu_input_tokens": mmu_input_toks,
        "used_search_disk": rdr["used_search_disk"],
        "used_recall": rdr["used_recall"],
        "mmu_cost_usd": round(mmu_cost, 6),
        "reader_cost_usd": round(rdr["reader_cost_usd"], 6),
        "total_cost_usd": round(tot_cost, 6),
        "judge_cost_usd": round(j_cost, 6),
    }


def _summarize_arm(rows: list[dict[str, Any]], *, expected_questions: int | None = None, failed_count: int = 0) -> dict[str, Any]:
    if not rows:
        exp = expected_questions if expected_questions is not None else 0
        return {
            "n_total": 0,
            "expected_questions": exp,
            "empty_count": 0,
            "failed_count": failed_count,
            "complete": (failed_count == 0 and exp == 0),
            "n_std_1_4": 0,
            "overall_all_pct": 0.0,
            "std_1_4_judge_pct": 0.0,
            "std_1_4_f1_pct": 0.0,
            "adv_cat5_judge_pct": 0.0,
            "avg_raw_tokens": 0.0,
            "avg_billed_reader_tokens": 0.0,
            "avg_mmu_input_tokens": 0.0,
            "avg_cost_usd": 0.0,
            "total_arm_cost_usd": 0.0,
            "total_judge_cost_usd": 0.0,
            "search_disk_rate": 0.0,
            "recall_rate": 0.0,
            "by_category": {},
        }
    std = [r for r in rows if r["category"] in (1, 2, 3, 4)]
    adv = [r for r in rows if r["category"] == 5]
    empty_count = sum(1 for r in rows if r.get("empty_error") or not str(r.get("answer") or "").strip())
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[_CAT_NAMES[cat]] = {
            "n": len(sub),
            "judge_pct": round(100.0 * sum(r["judge_correct"] for r in sub) / len(sub), 2),
            "f1_pct": round(100.0 * sum(r["token_f1"] for r in sub) / len(sub), 2),
        }
    return {
        "n_total": len(rows),
        "expected_questions": expected_questions if expected_questions is not None else len(rows),
        "empty_count": empty_count,
        "failed_count": failed_count,
        "complete": (failed_count == 0 and (expected_questions is None or len(rows) >= expected_questions)),
        "n_std_1_4": len(std),
        "overall_all_pct": round(100.0 * sum(r["judge_correct"] for r in rows) / len(rows), 2),
        "std_1_4_judge_pct": round(100.0 * sum(r["judge_correct"] for r in std) / max(1, len(std)), 2),
        "std_1_4_f1_pct": round(100.0 * sum(r["token_f1"] for r in std) / max(1, len(std)), 2),
        "adv_cat5_judge_pct": round(100.0 * sum(r["judge_correct"] for r in adv) / max(1, len(adv)), 2) if adv else 0.0,
        "avg_raw_tokens": round(sum(r["raw_conv_est_tokens"] for r in rows) / len(rows), 1),
        "avg_billed_reader_tokens": round(sum(r["reader_billed_prompt_tokens"] for r in rows) / len(rows), 1),
        "avg_mmu_input_tokens": round(sum(r["mmu_input_tokens"] for r in rows) / len(rows), 1),
        "avg_cost_usd": round(sum(r["total_cost_usd"] for r in rows) / len(rows), 6),
        "total_arm_cost_usd": round(sum(r["total_cost_usd"] for r in rows), 4),
        "total_judge_cost_usd": round(sum(r["judge_cost_usd"] for r in rows), 4),
        "search_disk_rate": round(sum(1 for r in rows if r["used_search_disk"]) / len(rows), 4),
        "recall_rate": round(sum(1 for r in rows if r["used_recall"]) / len(rows), 4),
        "by_category": by_cat,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Official LoCoMo 4-Arm Benchmark (locked HEAD MMUConfig)")
    p.add_argument("--dataset", type=Path, default=Path("data/locomo/locomo10.json"))
    p.add_argument("--arms", nargs="+", default=["ck_head", "dense_verbatim", "fts5_verbatim", "full_context"], choices=["ck_head", "dense_verbatim", "fts5_verbatim", "full_context"])
    p.add_argument("--reader-model", default="openai/gpt-5.6-luna")
    p.add_argument("--decision-model", default="google/gemini-decision-2")
    p.add_argument("--embed-model", default="openai/text-embedding-3-small")
    p.add_argument("--judge-model", default="openai/gpt-4.1-mini")
    p.add_argument("--top-k-runs", type=int, default=6)
    p.add_argument("--l1-budget", type=int, default=MMUConfig().l1_budget_tokens)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--include-cat5", action="store_true", help="Also include Category 5 (adversarial abstention) QA")
    p.add_argument("--max-qa-per-conv", type=int, default=0, help="0 = all QA; >0 = deterministic stratified cap per conv")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--allow-dirty", action="store_true", help="Allow running on a dirty git working tree (local dev only)")
    p.add_argument("--output", required=True)
    args = p.parse_args()

    git_sha, git_dirty = ensure_clean_git_tree(allow_dirty=args.allow_dirty)
    _load_dotenv()
    dataset_sha256 = sha256_files([args.dataset])
    data: list[dict[str, Any]] = json.loads(args.dataset.read_text(encoding="utf-8"))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mmu_cfg = MMUConfig(l1_budget_tokens=args.l1_budget)

    state: dict[str, Any] = {
        "benchmark": "LoCoMo",
        "source": "snap-research/locomo (locomo10.json)",
        "config": {
            "git_commit": git_sha,
            "git_dirty": git_dirty,
            "dataset_sha256": dataset_sha256,
            "reader_prompt_sha256": sha256_text(_LOCOMO_READER_SYSTEM),
            "arms": args.arms,
            "reader_model": args.reader_model,
            "decision_model": args.decision_model,
            "embed_model": args.embed_model,
            "judge_model": args.judge_model,
            "top_k_runs": args.top_k_runs,
            "l1_budget_tokens": args.l1_budget,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "include_cat5": args.include_cat5,
            "max_qa_per_conv": args.max_qa_per_conv,
            "mmu_config": dataclasses.asdict(mmu_cfg),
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
                "reader_model",
                "decision_model",
                "embed_model",
                "judge_model",
                "top_k_runs",
                "l1_budget_tokens",
                "temperature",
                "max_tokens",
                "include_cat5",
                "max_qa_per_conv",
                "mmu_config",
            ),
            out_path=out_path,
        )
        state["conversations"] = loaded.get("conversations", {})
        merged = dict(loaded.get("arms") or {})
        for arm in args.arms:
            merged.setdefault(arm, {"results": [], "summary": {}})
        state["arms"] = merged
        state["config"]["arms"] = sorted(merged.keys())

    chat_client = OpenRouterChatClient(timeout_seconds=120.0)
    dec_provider = OpenRouterDecisionsProvider(model=args.decision_model) if "ck_head" in args.arms else None

    selected_convs: list[tuple[dict[str, Any], str, list[tuple[int, dict[str, Any]]]]] = []
    for conv_entry in data:
        sid = str(conv_entry.get("sample_id") or "conv")
        all_qa = [
            (idx, q)
            for idx, q in enumerate(conv_entry["qa"])
            if args.include_cat5 or int(q["category"]) in (1, 2, 3, 4)
        ]
        if args.max_qa_per_conv > 0 and len(all_qa) > args.max_qa_per_conv:
            step = len(all_qa) / args.max_qa_per_conv
            all_qa = [all_qa[int(i * step)] for i in range(args.max_qa_per_conv)]
        selected_convs.append((conv_entry, sid, all_qa))
    total_expected_q = sum(len(all_qa) for _, _, all_qa in selected_convs)
    failed_by_arm: dict[str, int] = {arm: 0 for arm in args.arms}
    try:
        for conv_entry, sid, all_qa in selected_convs:

            need_any = any(
                any((sid, q_idx) not in {(r["sample_id"], r["qa_idx"]) for r in state["arms"][arm]["results"]} for q_idx, _ in all_qa)
                for arm in args.arms
            )
            if not need_any:
                continue

            with tempfile.TemporaryDirectory(prefix=f"locomo_{sid}_") as tmpdir:
                db_path = Path(tmpdir) / f"{sid}.sqlite"
                conv_meta = _ingest_locomo_conversation(
                    db_path,
                    conv_entry["conversation"],
                    chat_client=chat_client,
                    embed_model=args.embed_model,
                )
                state["conversations"][sid] = conv_meta
                for arm in args.arms:
                    done = {(r["sample_id"], r["qa_idx"]) for r in state["arms"][arm]["results"]}
                    pending = [(q_idx, q) for q_idx, q in all_qa if (sid, q_idx) not in done]
                    if not pending:
                        continue
                    t0 = time.perf_counter()
                    arm_new: list[dict[str, Any]] = []
                    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                        futs = {
                            pool.submit(
                                _solve_one_qa,
                                db_path=db_path,
                                arm=arm,
                                sample_id=sid,
                                qa_idx=q_idx,
                                qa_item=q,
                                chat_client=chat_client,
                                decisions_provider=dec_provider,
                                reader_model=args.reader_model,
                                judge_model=args.judge_model,
                                embed_model=args.embed_model,
                                top_k_runs=args.top_k_runs,
                                l1_budget_tokens=args.l1_budget,
                                temperature=args.temperature,
                                max_tokens=args.max_tokens,
                                conv_meta=conv_meta,
                                n_qa_in_conv=len(all_qa),
                            ): q_idx
                            for q_idx, q in pending
                        }
                        for fut in concurrent.futures.as_completed(futs):
                            q_i = futs[fut]
                            try:
                                arm_new.append(fut.result())
                            except Exception as err:  # noqa: BLE001
                                failed_by_arm[arm] = failed_by_arm.get(arm, 0) + 1
                                print(
                                    f"[ERROR] LoCoMo arm={arm} conv={sid} q={q_i}: {type(err).__name__}: {err}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                    state["arms"][arm]["results"].extend(arm_new)
                    state["arms"][arm]["results"].sort(key=lambda r: (r["sample_id"], r["qa_idx"]))
                    state["arms"][arm]["summary"] = _summarize_arm(
                        state["arms"][arm]["results"],
                        expected_questions=total_expected_q,
                        failed_count=failed_by_arm.get(arm, 0),
                    )
                    out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                    s = state["arms"][arm]["summary"]
                    print(
                        f"[LoCoMo {sid} | {arm:14s}] +{len(arm_new)}q in {time.perf_counter()-t0:.1f}s | "
                        f"cum N={s['n_total']} | Cat1-4={s['std_1_4_judge_pct']:.2f}% (F1={s['std_1_4_f1_pct']:.1f}%) | "
                        f"Cat5={s['adv_cat5_judge_pct']:.1f}% | BilledRdr={s['avg_billed_reader_tokens']:.0f}t | $/q=${s['avg_cost_usd']:.5f}",
                        flush=True,
                    )

        for arm in args.arms:
            state["arms"][arm]["summary"] = _summarize_arm(
                state["arms"][arm]["results"],
                expected_questions=total_expected_q,
                failed_count=failed_by_arm.get(arm, 0),
            )
        out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

        print("\n=== FINAL LOCOMO SUMMARY ===", flush=True)
        for arm in args.arms:
            s = state["arms"][arm]["summary"]
            print(
                f"  {arm:15s} | N={s.get('n_total',0):4d} | Cat1-4={s.get('std_1_4_judge_pct',0):5.2f}% "
                f"(F1={s.get('std_1_4_f1_pct',0):5.2f}%) | Cat5={s.get('adv_cat5_judge_pct',0):5.2f}% | "
                f"BilledRdr={s.get('avg_billed_reader_tokens',0):6.0f}t | MMU={s.get('avg_mmu_input_tokens',0):5.0f}t | "
                f"Total=${s.get('total_arm_cost_usd',0):.4f} (${s.get('avg_cost_usd',0):.5f}/q)",
                flush=True,
            )
    finally:
        if dec_provider is not None:
            dec_provider.close()
        chat_client.close()


if __name__ == "__main__":
    main()
