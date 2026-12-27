"""Hybrid dense+BM25+constraints Page Directory shortlist and cold Disk pointer search."""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from typing import TYPE_CHECKING

from ..entities import render_pointer
from ..models import Event, EventKind
from ..store import KernelStore
from .config import _extract_run_header
from .directory import page_directory_shortlist

if TYPE_CHECKING:
    from . import CognitiveMMU

_FLOAT32_MAX = 3.4028235e38


def _validate_embedding_vectors(
    embed_fn: Callable[[list[str]], list[list[float]]],
    texts: list[str],
    batch_size: int,
) -> list[list[float]] | None:
    """Embed `texts` in bounded batches, returning None if any vector is malformed or non-finite."""
    vecs: list[list[float]] = []
    expected_dim: int | None = None
    step = max(1, batch_size)
    for start in range(0, len(texts), step):
        batch_in = texts[start : start + step]
        batch_vecs = embed_fn(batch_in)
        if batch_vecs is None or len(batch_vecs) != len(batch_in):
            return None
        for vec in batch_vecs:
            if vec is None or len(vec) == 0:
                return None
            if expected_dim is None:
                expected_dim = len(vec)
            elif len(vec) != expected_dim:
                return None
            clean_v: list[float] = []
            for x in vec:
                if isinstance(x, bool) or not isinstance(x, numbers.Real):
                    return None
                try:
                    fx = float(x)
                except OverflowError:
                    return None
                if not math.isfinite(fx) or abs(fx) > _FLOAT32_MAX:
                    return None
                clean_v.append(fx)
            vecs.append(clean_v)
    return vecs if len(vecs) == len(texts) else None


def hybrid_page_directory_shortlist(
    mmu: CognitiveMMU,
    prompt: str,
    *,
    embed_fn: object,
    embedding_model: str = "openai/text-embedding-3-small",
    dense_top_k: int = 40,
    fts_top_k: int = 15,
    recent_k: int | None = None,
    embed_batch_size: int = 128,
    top_k_runs: int = 6,
    max_adaptive_runs: int | None = None,
    adaptive_high_prob: float | None = None,
    max_promoted_events: int = 120,
    min_prob: float = 0.15,
    include_assistant_snippets: bool = True,
    assistant_snippet_chars: int = 220,
    max_chunk_tokens: int = 55_000,
    mutate_ram: bool = False,
) -> list[tuple[int, float]]:
    """Hybrid Shortlist + Rerank: (Dense U FTS5 U Constraints U Recent_K) -> Decision MMU."""
    runs = mmu.store.list_runs()
    if not runs:
        mmu._shortlist_event_ids = []
        mmu._shortlist_run_probs = {}
        mmu._shortlist_truncated_count = 0
        mmu._shortlist_max_prob = 0.0
        return []
    if len(runs) <= dense_top_k:
        return page_directory_shortlist(
            mmu,
            prompt,
            top_k_runs=top_k_runs,
            max_adaptive_runs=max_adaptive_runs,
            adaptive_high_prob=adaptive_high_prob,
            max_promoted_events=max_promoted_events,
            min_prob=min_prob,
            include_assistant_snippets=include_assistant_snippets,
            assistant_snippet_chars=assistant_snippet_chars,
            max_chunk_tokens=max_chunk_tokens,
            mutate_ram=mutate_ram,
        )

    cached_rids = mmu.store.get_embedded_run_ids(model=embedding_model)
    missing_runs = [] if mmu.store.read_only else [r for r in runs if r.run_id not in cached_rids]
    texts_to_embed: list[str] = [prompt[:1800]]
    chunk_meta: list[tuple[int, int, int]] = []

    if missing_runs:
        all_evs_by_run: dict[int, list[Event]] = {}
        for ev in mmu.store.get_events_for_runs([r.run_id for r in missing_runs]):
            all_evs_by_run.setdefault(ev.run_id, []).append(ev)
        for r in missing_runs:
            r_evs = all_evs_by_run.get(r.run_id, [])
            if mmu.config.use_chunk_embeddings and r_evs:
                r_hdr = _extract_run_header(r.trigger_prompt) if mmu.config.propagate_run_headers else ""
                r_chunks = mmu.store.build_deterministic_run_chunks(
                    r_evs,
                    run_header=r_hdr,
                    include_assistant=include_assistant_snippets,
                )
                if r_chunks:
                    for eid, cidx, ctxt in r_chunks:
                        chunk_meta.append((r.run_id, eid, cidx))
                        texts_to_embed.append(ctxt)
                    continue
            parts: list[str] = []
            for ev in r_evs:
                if ev.kind == EventKind.USER_MESSAGE:
                    parts.append(ev.content[:650])
                elif include_assistant_snippets and ev.kind == EventKind.ASSISTANT_TEXT:
                    parts.append(ev.content[:180])
            fallback_eid = r_evs[0].id if r_evs else -1
            chunk_meta.append((r.run_id, fallback_eid, -1))
            texts_to_embed.append(("\n".join(parts) or r.trigger_prompt)[:1800])

    vecs = _validate_embedding_vectors(embed_fn, texts_to_embed, embed_batch_size)  # type: ignore[arg-type]
    if vecs is None:
        return page_directory_shortlist(
            mmu,
            prompt,
            top_k_runs=top_k_runs,
            max_adaptive_runs=max_adaptive_runs,
            adaptive_high_prob=adaptive_high_prob,
            max_promoted_events=max_promoted_events,
            min_prob=min_prob,
            include_assistant_snippets=include_assistant_snippets,
            assistant_snippet_chars=assistant_snippet_chars,
            max_chunk_tokens=max_chunk_tokens,
            mutate_ram=mutate_ram,
        )

    q_vec = vecs[0]
    if not mmu.store.read_only and chunk_meta:
        chunk_batch: list[tuple[int, int, int, list[float]]] = []
        run_fallback: list[tuple[int, list[float]]] = []
        for (rid, eid, cidx), vec in zip(chunk_meta, vecs[1:]):
            if cidx >= 0 and eid > 0:
                chunk_batch.append((rid, eid, cidx, vec))
            else:
                run_fallback.append((rid, vec))
        with mmu.store.batch():
            if chunk_batch:
                mmu.store.save_chunk_embeddings_batch(chunk_batch, model=embedding_model)
            for rid, vec in run_fallback:
                mmu.store.save_run_embedding(rid, vec, model=embedding_model)

    dense_hits = mmu.store.search_run_embeddings_cosine(q_vec, limit=dense_top_k, model=embedding_model)
    cand_rids: set[int] = {rid for rid, _ in dense_hits}

    fts_evs = mmu.store.search_disk(prompt, limit=60, use_fts5=True)
    fts_scores: dict[int, float] = {}
    for idx, hev in enumerate(fts_evs):
        fts_scores[hev.run_id] = fts_scores.get(hev.run_id, 0.0) + 1.0 / (idx + 1.0)
    for rid, _ in sorted(fts_scores.items(), key=lambda p: p[1], reverse=True)[:fts_top_k]:
        cand_rids.add(rid)

    eff_constraint_k = max(0, int(mmu.config.constraint_top_k))
    if eff_constraint_k > 0:
        for rid in mmu.store.search_standing_constraints(prompt, limit=eff_constraint_k):
            cand_rids.add(rid)

    eff_recent_k = mmu.config.recent_k if recent_k is None else max(0, int(recent_k))
    if eff_recent_k > 0:
        for r in runs[-eff_recent_k:]:
            cand_rids.add(r.run_id)

    return page_directory_shortlist(
        mmu,
        prompt,
        top_k_runs=top_k_runs,
        max_adaptive_runs=max_adaptive_runs,
        adaptive_high_prob=adaptive_high_prob,
        max_promoted_events=max_promoted_events,
        min_prob=min_prob,
        include_assistant_snippets=include_assistant_snippets,
        assistant_snippet_chars=assistant_snippet_chars,
        max_chunk_tokens=max_chunk_tokens,
        mutate_ram=mutate_ram,
        allowed_run_ids=cand_rids if cand_rids else None,
    )


def search_disk_pointers(
    store: KernelStore,
    query: str,
    limit: int = 10,
    *,
    embed_fn: object | None = None,
    embedding_model: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    chronological: bool = False,
) -> list[str]:
    """Cold Disk page-fault search returning deterministic POINTER handles."""
    q_vec: list[float] | None = None
    if embed_fn is not None and store.get_embedded_run_ids(model=embedding_model):
        vecs = embed_fn([query[:1800]])  # type: ignore[operator]
        if vecs:
            q_vec = vecs[0]
    hits = store.search_disk_hybrid(
        query,
        query_vector=q_vec,
        limit=limit,
        embedding_model=embedding_model,
        date_from=date_from,
        date_to=date_to,
        chronological=chronological,
    )
    trigger_by_run = {r.run_id: r.trigger_prompt for r in store.list_runs()}
    axes_map = store.get_axes_map([ev.id for ev in hits])
    return [
        render_pointer(ev, axes_map.get(ev.id), run_trigger=trigger_by_run.get(ev.run_id))
        for ev in hits
    ]
