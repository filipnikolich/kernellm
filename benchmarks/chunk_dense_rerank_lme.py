"""Strong IR Control Baseline: Turn/Chunk-Level Dense Embeddings + Local BGE-Reranker-v2-m3 Cross-Encoder.

Addresses the #1 IR baseline request on LongMemEval (S & M):
  - Indexes EVERY individual turn (with its `[Session Date: ...]` header, zero session-level truncation)
    using `openai/text-embedding-3-small` (`$0.02/1M` tokens).
  - Retrieves top-60 candidate turns by cosine similarity.
  - Reranks those 60 turns locally via Apache-2.0 `BAAI/bge-reranker-v2-m3-int8` (`$0.00` rerank cost,
    fastembed ONNX cross-encoder).
  - Packs top reranked turns VERBATIM under the exact same `MMUConfig().l1_budget_tokens` (`10,000`-token default)
    L1 budget (plus deterministic pointers for remaining shortlisted turns) and runs the EXACT SAME
    `_run_agentic_reader` and official `gpt-4o-2024-08-06` judge as `benchmarks/longmemeval_official.py`.

Usage:
    uv run --with fastembed python -m benchmarks.chunk_dense_rerank_lme \
        --dataset data/longmemeval_s_cleaned.json \
        --reader openai/gpt-5.6-luna --temperature 0.0 --limit 102 \
        --out-prefix results/official/control_lme_s_102_chunk_dense_bge_gpt56luna_t0
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from benchmarks._harness_common import (
        ensure_clean_git_tree,
        json_path_for_prefix,
        sha256_files,
        sha256_text,
        strip_json_suffix,
        validate_resume_config,
    )
    from benchmarks.longmemeval_official import (
        _LME_SYSTEM,
        _OFFICIAL_EVAL_SCRIPT,
        OfficialLMEResult,
        _ingest_longmemeval_disk,
        _load_dotenv,
        _load_official_anscheck_prompt_fn,
        _print_official_report,
        _run_agentic_reader,
        _write_outputs,
    )
except ImportError:
    from _harness_common import (  # type: ignore[no-redef]
        ensure_clean_git_tree,
        json_path_for_prefix,
        sha256_files,
        sha256_text,
        strip_json_suffix,
        validate_resume_config,
    )
    from longmemeval_official import (  # type: ignore[no-redef]
        _LME_SYSTEM,
        _OFFICIAL_EVAL_SCRIPT,
        OfficialLMEResult,
        _ingest_longmemeval_disk,
        _load_dotenv,
        _load_official_anscheck_prompt_fn,
        _print_official_report,
        _run_agentic_reader,
        _write_outputs,
    )
from kernellm.decisions.mock import MockDecisionProvider
from kernellm.decisions.openrouter import OpenRouterChatClient
from kernellm.entities import estimate_tokens, render_pointer
from kernellm.mmu import CognitiveMMU, MMUConfig, _extract_run_header
from kernellm.models import EventKind


def _evaluate_one_chunk_rerank(
    item: dict[str, Any],
    *,
    chat_client: OpenRouterChatClient,
    reranker: Any,
    reranker_lock: threading.Lock,
    get_anscheck_prompt: Any,
    reader_model: str,
    embed_model: str,
    dense_top_k_turns: int,
    budget_tokens: int,
    temperature: float,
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
    all_evs = store.list_all_events()
    total_turns = len(all_evs)
    total_sessions = len(item["haystack_sessions"])

    try:
        mmu = CognitiveMMU(store=store, provider=MockDecisionProvider(), config=MMUConfig(l1_budget_tokens=budget_tokens))
        runs_list = store.list_runs()
        trigger_by_run = {r.run_id: r.trigger_prompt for r in runs_list}
        header_by_run = {r.run_id: _extract_run_header(r.trigger_prompt) for r in runs_list}

        t_ret0 = time.perf_counter()
        # 1. Embed query + EVERY individual turn (with its session date header) in batches of 256
        turn_texts: list[str] = []
        for ev in all_evs:
            hdr = header_by_run.get(ev.run_id, "")
            role = "USER" if ev.kind == EventKind.USER_MESSAGE else "ASSISTANT"
            turn_texts.append(f"{hdr} {role}: {ev.content}"[:2000])

        all_in = [prompt_with_date[:2000], *turn_texts]
        vecs: list[list[float]] = []
        emb_cost = 0.0
        emb_toks = 0
        for i in range(0, len(all_in), 256):
            bv, bc, bt = chat_client.embed(all_in[i : i + 256], model=embed_model)
            vecs.extend(bv)
            emb_cost += bc
            emb_toks += bt

        mat = np.asarray(vecs[1:], dtype=np.float32)
        q = np.asarray(vecs[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q)) or 1.0
        norms = np.linalg.norm(mat, axis=1)
        norms = np.where(norms == 0.0, 1.0, norms)
        sims = (mat @ q) / (norms * q_norm)

        k_cand = min(dense_top_k_turns, len(all_evs))
        cand_idxs = np.argpartition(-sims, k_cand - 1)[:k_cand]
        cand_idxs = cand_idxs[np.argsort(-sims[cand_idxs])]
        cand_evs = [all_evs[int(idx)] for idx in cand_idxs]
        cand_docs = [turn_texts[int(idx)] for idx in cand_idxs]
        dir_ms = (time.perf_counter() - t_ret0) * 1000.0

        # 2. Local cross-encoder reranking (`BAAI/bge-reranker-v2-m3-int8`, $0.00 cost)
        t_rr0 = time.perf_counter()
        with reranker_lock:
            rr_scores = list(reranker.rerank(prompt_with_date[:1000], cand_docs))
        reranked = sorted(
            zip(cand_evs, rr_scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        l2_ms = (time.perf_counter() - t_rr0) * 1000.0

        # Measure top-6 unique session recall for DirGold@6 comparability
        top_sessions_seen: list[int] = []
        for ev, _sc in reranked:
            if ev.run_id not in top_sessions_seen:
                top_sessions_seen.append(ev.run_id)
                if len(top_sessions_seen) >= 6:
                    break
        winner_sids = {run_to_sid[rid] for rid in top_sessions_seen if rid in run_to_sid}
        dir_gold_hits = len(gold_sids & winner_sids)

        # 3. Pack top reranked turns VERBATIM under the exact same `budget_tokens` (+ pointers for remainder)
        lines: list[str] = ["=== L1 MEMORY CONTEXT (VERBATIM + DETERMINISTIC POINTERS) ==="]
        used_toks = estimate_tokens(lines[0])
        for ev, _sc in reranked:
            r_hdr = header_by_run.get(ev.run_id, "")
            hdr_part = f" {r_hdr}" if r_hdr else ""
            role = "USER" if ev.kind == EventKind.USER_MESSAGE else "ASSISTANT"
            v_line = f"[VERBATIM {ev.handle} run_{ev.run_id}{hdr_part} {role}]\n{ev.content}"
            v_tok = estimate_tokens(v_line)
            if used_toks + v_tok <= budget_tokens:
                lines.append(v_line)
                used_toks += v_tok
            else:
                p_line = render_pointer(ev, None, run_trigger=trigger_by_run.get(ev.run_id))
                p_tok = estimate_tokens(p_line)
                if used_toks + p_tok <= budget_tokens:
                    lines.append(p_line)
                    used_toks += p_tok
        l1_block = "\n\n".join(lines)
        l1_tokens = used_toks

        # 4. Run EXACT same agentic reader
        reader_diag: dict[str, Any] = {}
        hyp, recs, srchs, extra_toks, reader_cost, reader_ms, reader_billed_pt, reader_billed_ct = _run_agentic_reader(
            chat_client,
            reader_model,
            mmu,
            l1_block,
            prompt_with_date,
            temperature=temperature,
            diag_out=reader_diag,
        )

        # 5. Official unmodified LongMemEval gpt-4o-2024-08-06 judge (never grade empty answers)
        empty_error = not bool(hyp.strip())
        if empty_error:
            j_raw = "EMPTY_ANSWER_ERROR"
            judge_cost = 0.0
            passed = False
        else:
            judge_prompt = get_anscheck_prompt(qtype, question, gt, hyp, abstention=is_abs)
            j_msg, judge_cost, _, _ = chat_client.chat(
                model="openai/gpt-4o-2024-08-06",
                messages=[{"role": "user", "content": judge_prompt}],
                temperature=0.0,
                max_tokens=10,
            )
            j_raw = str(j_msg.get("content") or "").strip()
            passed = "yes" in j_raw.lower()

        tot_ctx = l1_tokens + extra_toks
        return OfficialLMEResult(
            question_id=qid,
            question_type=qtype,
            is_abstention=is_abs,
            question_date=qdate,
            question=question,
            ground_truth=gt,
            hypothesis=hyp,
            official_label=passed,
            official_judge_raw=j_raw,
            raw_haystack_tokens=raw_toks,
            total_sessions=total_sessions,
            total_turns=total_turns,
            gold_sessions_total=len(gold_sids),
            dir_gold_hits=dir_gold_hits,
            l1_tokens=l1_tokens,
            extra_recall_tokens=extra_toks,
            total_context_tokens=tot_ctx,
            compression_ratio=round(raw_toks / max(1, tot_ctx), 2),
            recalls=recs,
            searches=srchs,
            dir_ms=round(dir_ms, 1),
            l2_ms=round(l2_ms, 1),
            reader_ms=round(reader_ms, 1),
            decisions_cost_usd=round(emb_cost, 6),
            reader_cost_usd=round(reader_cost, 6),
            judge_cost_usd=round(judge_cost, 6),
            write_cost_usd=0.0,
            decisions_input_tokens=emb_toks,
            reader_billed_prompt_tokens=reader_billed_pt,
            reader_completion_tokens=reader_billed_ct,
            finish_reason=reader_diag.get("finish_reason"),
            empty_error=empty_error,
            empty_retries=int(reader_diag.get("empty_retries", 0)),
        )
    finally:
        store.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Chunk-Level Dense + Local BGE-Reranker-v2-m3 LongMemEval Control")
    p.add_argument("--dataset", type=Path, default=Path("data/longmemeval_s_cleaned.json"))
    p.add_argument("--reader", default="openai/gpt-5.6-luna")
    p.add_argument("--embed-model", default="openai/text-embedding-3-small")
    p.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3-int8")
    p.add_argument("--dense-top-k-turns", type=int, default=60)
    p.add_argument("--budget", type=int, default=MMUConfig().l1_budget_tokens)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=0, help="0 = full dataset; >0 and <N = stratified sample")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--allow-dirty", action="store_true", help="Allow running on a dirty git working tree (local dev only)")
    p.add_argument("--out-prefix", type=Path, required=True)
    args = p.parse_args()

    git_sha, git_dirty = ensure_clean_git_tree(allow_dirty=args.allow_dirty)
    _load_dotenv()
    dataset_sha256 = sha256_files([args.dataset, _OFFICIAL_EVAL_SCRIPT])
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    print(f"Loading local cross-encoder reranker: {args.reranker_model} ...", flush=True)
    reranker = TextCrossEncoder(model_name=args.reranker_model)
    reranker_lock = threading.Lock()
    get_anscheck_prompt = _load_official_anscheck_prompt_fn()

    offsets_path = args.dataset.with_suffix(".offsets.json")
    use_offsets = offsets_path.exists()
    source_entries: list[dict[str, Any]] = json.loads(
        (offsets_path if use_offsets else args.dataset).read_text(encoding="utf-8")
    )
    if args.limit <= 0 or args.limit >= len(source_entries):
        selected_entries = source_entries
    else:
        rng = random.Random(args.seed)
        by_type: dict[str, list[dict[str, Any]]] = {}
        for x in source_entries:
            by_type.setdefault(x["question_type"], []).append(x)
        selected_entries = []
        per_cat = max(1, args.limit // max(1, len(by_type)))
        for qt in sorted(by_type.keys()):
            selected_entries.extend(rng.sample(by_type[qt], min(per_cat, len(by_type[qt]))))
        selected_entries = selected_entries[: args.limit]
    selected_ids = [x["question_id"] for x in selected_entries]

    def _load_item(entry: dict[str, Any]) -> dict[str, Any]:
        if not use_offsets:
            return entry
        with args.dataset.open("rb") as fh:
            fh.seek(entry["start"])
            return json.loads(fh.read(entry["end"] - entry["start"]).decode("utf-8"))

    out_base = strip_json_suffix(args.out_prefix)
    meta_path = Path(f"{out_base}.meta.json")
    current_meta: dict[str, Any] = {
        "git_commit": git_sha,
        "git_dirty": git_dirty,
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha256,
        "reader_prompt_sha256": sha256_text(_LME_SYSTEM),
        "mode": "chunk_dense_bge_rerank",
        "reader_model": args.reader,
        "embed_model": args.embed_model,
        "reranker_model": args.reranker_model,
        "dense_top_k_turns": args.dense_top_k_turns,
        "budget_tokens": args.budget,
        "temperature": args.temperature,
        "limit": args.limit,
        "seed": args.seed,
        "mmu_config": asdict(MMUConfig(l1_budget_tokens=args.budget)),
        "expected_questions": len(selected_ids),
    }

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
                "embed_model",
                "reranker_model",
                "dense_top_k_turns",
                "budget_tokens",
                "temperature",
                "limit",
                "seed",
                "expected_questions",
                "mmu_config",
            ),
            out_path=json_path,
        )
        for rec in json.loads(json_path.read_text(encoding="utf-8")):
            rec.setdefault("decisions_input_tokens", 0)
            rec.setdefault("reader_billed_prompt_tokens", 0)
            rec.setdefault("reader_completion_tokens", 0)
            completed[rec["question_id"]] = OfficialLMEResult(**rec)

    pending = [e for e in selected_entries if e["question_id"] not in completed]
    chat_client = OpenRouterChatClient(timeout_seconds=120.0)
    save_lock = threading.Lock()
    done_count = len(selected_ids) - len(pending)
    failed_count = 0
    t_start = time.perf_counter()

    def _ordered() -> list[OfficialLMEResult]:
        return [completed[qid] for qid in selected_ids if qid in completed]

    def _save_meta(ordered_now: list[OfficialLMEResult]) -> None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        empty_cnt = sum(1 for r in ordered_now if r.empty_error or not r.hypothesis.strip())
        meta_path.write_text(
            json.dumps(
                {
                    **current_meta,
                    "completed_questions": len(ordered_now),
                    "empty_count": empty_cnt,
                    "failed_count": failed_count,
                    "complete": (failed_count == 0 and len(ordered_now) >= len(selected_ids)),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    _save_meta(_ordered())

    def _run_entry(entry: dict[str, Any]) -> OfficialLMEResult:
        return _evaluate_one_chunk_rerank(
            _load_item(entry),
            chat_client=chat_client,
            reranker=reranker,
            reranker_lock=reranker_lock,
            get_anscheck_prompt=get_anscheck_prompt,
            reader_model=args.reader,
            embed_model=args.embed_model,
            dense_top_k_turns=args.dense_top_k_turns,
            budget_tokens=args.budget,
            temperature=args.temperature,
        )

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
                        print(f"[ERROR] qid={entry['question_id']}: {err}", file=sys.stderr, flush=True)
                        continue
                    with save_lock:
                        completed[res.question_id] = res
                        done_count += 1
                        ordered = _ordered()
                        _write_outputs(args.out_prefix, ordered)
                        _save_meta(ordered)
                        acc = sum(1 for r in ordered if r.official_label) / len(ordered)
                        usd = sum(r.decisions_cost_usd + r.reader_cost_usd for r in ordered)
                        print(
                            f"[BGE-Rerank {done_count:3d}/{len(selected_ids)}] {res.question_type:25s} | "
                            f"{'PASS' if res.official_label else 'FAIL'} | Dir6={res.dir_gold_hits}/{res.gold_sessions_total} | "
                            f"Billed={res.reader_billed_prompt_tokens:5d}t | Acc={acc:5.1%} | Sys$={usd:.3f}",
                            flush=True,
                        )
    finally:
        chat_client.close()

    ordered_final = _ordered()
    _write_outputs(args.out_prefix, ordered_final)
    _save_meta(ordered_final)
    _print_official_report(ordered_final, f"{args.dataset.name} ChunkDense+BGE ({args.reader})")
    print(f"\nElapsed: {time.perf_counter() - t_start:.1f}s | Saved: {json_path}")


if __name__ == "__main__":
    main()
