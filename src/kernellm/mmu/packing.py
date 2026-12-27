"""L1 Cache assembly: admission policy, causal graph closure, page-fault fallback, and packing."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ..entities import estimate_tokens, extract_event_refs, render_pointer
from ..models import (
    AuthorityKind,
    EdgeRelation,
    Event,
    EventKind,
    IntrinsicAxes,
    L1Context,
    L1Entry,
    L1Mode,
    ScopeKind,
)
from .config import _extract_run_header
from .scoring import (
    CandidateEntry,
    apply_budget_fill,
    is_demotable_scaffolding,
    rendered_entry_tokens,
    score_ram_for_prompt,
)

if TYPE_CHECKING:
    from . import CognitiveMMU


def assemble_l1(
    mmu: CognitiveMMU,
    prompt: str,
    *,
    budget_tokens: int | None = None,
    explicit_recall_ids: list[int] | None = None,
    mutate_ram: bool = False,
) -> L1Context:
    """Just-in-time construction of the L1 Cache for one Run (strictly VERBATIM or POINTER)."""
    t0 = time.perf_counter()
    cfg = mmu.config
    store = mmu.store
    budget = budget_tokens if budget_tokens is not None else cfg.l1_budget_tokens

    from_shortlist = mmu._shortlist_event_ids is not None
    shortlist_run_probs = dict(mmu._shortlist_run_probs)
    truncated_candidates_count = mmu._shortlist_truncated_count if from_shortlist else 0
    shortlist_max_prob = mmu._shortlist_max_prob if from_shortlist else None

    if mmu._shortlist_event_ids is not None:
        shortlist_ids = mmu._shortlist_event_ids
        mmu._shortlist_event_ids = None
        mmu._shortlist_run_probs = {}
        mmu._shortlist_truncated_count = 0
        mmu._shortlist_max_prob = None
        shortlist_evs = store.get_events(shortlist_ids)
        axes_map = store.get_axes_map([ev.id for ev in shortlist_evs])
        ram_items = [(ev, axes_map[ev.id]) for ev in shortlist_evs if ev.id in axes_map]
    else:
        ram_items = store.get_ram_items()

    superseded_ids = store.get_superseded_ids(cfg.supersede_threshold)
    all_edges = store.get_all_edges()

    superseded_by: dict[int, int] = {}
    for edge in all_edges:
        if edge.relation == EdgeRelation.SUPERSEDES and edge.probability >= cfg.supersede_threshold:
            prev = superseded_by.get(edge.dst_id)
            if prev is None or edge.src_id > prev:
                superseded_by[edge.dst_id] = edge.src_id

    ram_by_id: dict[int, tuple[Event, IntrinsicAxes]] = {ev.id: (ev, ax) for ev, ax in ram_items}
    eval_ram: list[tuple[Event, IntrinsicAxes]] = []
    superseded_skipped = 0
    for ev, ax in ram_items:
        if ev.id in superseded_ids and ev.kind == EventKind.TOOL_UNIT:
            superseded_skipped += 1
            continue
        eval_ram.append((ev, ax))

    forced_ids: set[int] = set(extract_event_refs(prompt))
    if explicit_recall_ids:
        forced_ids.update(explicit_recall_ids)

    runs = store.list_runs()
    trigger_by_run = {r.run_id: r.trigger_prompt for r in runs}
    header_by_run = (
        {rid: _extract_run_header(trig) for rid, trig in trigger_by_run.items()}
        if cfg.propagate_run_headers
        else {}
    )
    relevance_by_id = score_ram_for_prompt(mmu.provider, prompt, eval_ram, header_by_run=header_by_run)

    selected: dict[int, CandidateEntry] = {}
    for fid in sorted(forced_ids):
        ev = ram_by_id[fid][0] if fid in ram_by_id else store.get_event(fid)
        if ev is None:
            continue
        ax = ram_by_id[fid][1] if fid in ram_by_id else store.get_axes(fid)
        selected[fid] = (100.0, "VERBATIM", ["explicit_recall"], ev, ax, relevance_by_id.get(fid))

    max_score = 0.0
    for ev, ax in eval_ram:
        if ev.id in selected:
            continue
        rel = relevance_by_id.get(ev.id)
        if rel is None:
            continue
        if ev.id in superseded_ids:
            sup_by = superseded_by.get(ev.id)
            sup_tag = f"superseded_by:evt_{sup_by}" if sup_by else "superseded"
            best_sup = max(rel.continues_work, rel.constrains_run, rel.directly_referenced)
            if rel.directly_referenced >= cfg.referenced_verbatim_threshold:
                selected[ev.id] = (
                    42.0 + 15.0 * rel.directly_referenced,
                    "VERBATIM",
                    [f"retrospective_ref={rel.directly_referenced:.2f}", sup_tag],
                    ev,
                    ax,
                    rel,
                )
                max_score = max(max_score, rel.directly_referenced)
            elif cfg.supersede_mode == "annotate_pointer" and best_sup >= cfg.pointer_threshold:
                selected[ev.id] = (
                    14.0 + 12.0 * best_sup,
                    "POINTER",
                    [f"demoted_superseded={best_sup:.2f}", sup_tag],
                    ev,
                    ax,
                    rel,
                )
                superseded_skipped += 1
            else:
                superseded_skipped += 1
            continue

        best = max(rel.continues_work, rel.constrains_run, rel.directly_referenced)
        max_score = max(max_score, best)

        reasons: list[str] = []
        mode: L1Mode | None = None
        priority = 0.0

        if rel.constrains_run >= cfg.constrains_verbatim_threshold:
            mode = "VERBATIM"
            reasons.append(f"constrains={rel.constrains_run:.2f}")
            priority = max(priority, 60.0 + 20.0 * rel.constrains_run)
            if ax.authority == AuthorityKind.USER_EXPLICIT:
                priority += 8.0
            if ax.scope == ScopeKind.GLOBAL:
                priority += 5.0

        if rel.directly_referenced >= cfg.referenced_verbatim_threshold:
            mode = "VERBATIM"
            reasons.append(f"referenced={rel.directly_referenced:.2f}")
            priority = max(priority, 50.0 + 20.0 * rel.directly_referenced)

        if rel.continues_work >= cfg.continues_verbatim_threshold:
            if mode is None:
                mode = "VERBATIM"
            reasons.append(f"continues={rel.continues_work:.2f}")
            priority = max(priority, 45.0 + 20.0 * rel.continues_work)

        if (
            mode == "VERBATIM"
            and is_demotable_scaffolding(cfg, ev, ax)
            and rel.directly_referenced < cfg.referenced_verbatim_threshold
            and rel.constrains_run < cfg.constrains_verbatim_threshold
        ):
            mode = "POINTER"
            reasons.append(f"demoted_reconstructible={ax.reconstructibility:.2f}")
            priority -= 15.0

        if mode is None and best >= cfg.pointer_threshold:
            mode = "POINTER"
            reasons.append(f"ptr_rel={best:.2f}")
            priority = 15.0 + 15.0 * best

        if mode is not None:
            selected[ev.id] = (priority, mode, reasons, ev, ax, rel)

    contradiction_pairs: list[tuple[int, int]] = []
    seed_ids = set(selected.keys())
    for edge in all_edges:
        if edge.probability < cfg.edge_threshold:
            continue
        if edge.relation == EdgeRelation.DEPENDS_ON and edge.src_id in seed_ids:
            dst_id = edge.dst_id
            if dst_id not in superseded_ids and dst_id not in selected:
                dst_ev = ram_by_id[dst_id][0] if dst_id in ram_by_id else store.get_event(dst_id)
                if dst_ev is not None:
                    dst_ax = ram_by_id[dst_id][1] if dst_id in ram_by_id else store.get_axes(dst_id)
                    dst_mode: L1Mode = (
                        "VERBATIM"
                        if dst_ev.token_count <= cfg.dependency_verbatim_max_tokens
                        and (dst_ax is None or dst_ax.reconstructibility < cfg.reconstructible_demote_threshold)
                        else "POINTER"
                    )
                    selected[dst_id] = (
                        38.0,
                        dst_mode,
                        [f"graph:DEPENDS_ON(evt_{edge.src_id})"],
                        dst_ev,
                        dst_ax,
                        relevance_by_id.get(dst_id),
                    )
        elif edge.relation == EdgeRelation.CONTRADICTS:
            a, b = edge.src_id, edge.dst_id
            if a in superseded_ids or b in superseded_ids:
                continue
            if a in seed_ids or b in seed_ids:
                pair = (min(a, b), max(a, b))
                if pair not in contradiction_pairs:
                    contradiction_pairs.append(pair)
                for cid, other in ((a, b), (b, a)):
                    cev = ram_by_id[cid][0] if cid in ram_by_id else store.get_event(cid)
                    if cev is None:
                        continue
                    cax = ram_by_id[cid][1] if cid in ram_by_id else store.get_axes(cid)
                    reason = f"graph:CONTRADICTS(evt_{other})"
                    if cid in selected:
                        prio, _, rs, ev_, ax_, rel_ = selected[cid]
                        if reason not in rs:
                            rs.append(reason)
                        selected[cid] = (max(prio, 90.0), "VERBATIM", rs, ev_, ax_, rel_)
                    else:
                        selected[cid] = (90.0, "VERBATIM", [reason], cev, cax, relevance_by_id.get(cid))

    has_disk_history = bool(eval_ram) or (from_shortlist and bool(runs))
    low_dir_conf = (
        from_shortlist
        and shortlist_max_prob is not None
        and shortlist_max_prob < cfg.low_dir_confidence_threshold
    )
    low_confidence = (
        has_disk_history
        and ((not eval_ram) or (max_score < cfg.low_confidence_threshold) or low_dir_conf)
        and not forced_ids
    )
    if low_confidence:
        cold_hits = [
            ev
            for ev in store.search_disk(prompt, limit=cfg.disk_page_fault_limit)
            if ev.id not in selected and ev.id not in superseded_ids
        ]
        cold_axes = store.get_axes_map([ev.id for ev in cold_hits])
        for cold_ev in cold_hits:
            selected[cold_ev.id] = (
                12.0,
                "POINTER",
                ["disk_page_fault"],
                cold_ev,
                cold_axes.get(cold_ev.id),
                None,
            )

    ranked = sorted(selected.values(), key=lambda item: (item[0], item[3].id), reverse=True)
    packed: list[L1Entry] = []
    used_tokens = 0
    for _prio, mode, reasons, ev, ax, rel in ranked:
        r_hdr = header_by_run.get(ev.run_id, "")
        v_toks = rendered_entry_tokens("VERBATIM", ev.id, ev.run_id, r_hdr, ev.content)
        if mode == "VERBATIM" and used_tokens + v_toks <= budget:
            packed.append(
                L1Entry(
                    event_id=ev.id,
                    run_id=ev.run_id,
                    mode="VERBATIM",
                    rendered=ev.content,
                    token_count=v_toks,
                    run_header=r_hdr,
                    reasons=reasons,
                    relevance=rel,
                )
            )
            used_tokens += v_toks
            continue
        ptr_reasons = [*reasons, "budget_downgraded_to_pointer"] if mode == "VERBATIM" else reasons
        ptr_text = render_pointer(
            ev, ax, superseded_by=superseded_by.get(ev.id), run_trigger=trigger_by_run.get(ev.run_id)
        )
        ptr_toks = rendered_entry_tokens("POINTER", ev.id, ev.run_id, r_hdr, ptr_text)
        if used_tokens + ptr_toks <= budget:
            packed.append(
                L1Entry(
                    event_id=ev.id,
                    run_id=ev.run_id,
                    mode="POINTER",
                    rendered=ptr_text,
                    token_count=ptr_toks,
                    run_header=r_hdr,
                    reasons=ptr_reasons,
                    relevance=rel,
                )
            )
            used_tokens += ptr_toks

    if cfg.packing_mode == "budget_fill":
        used_tokens = apply_budget_fill(
            cfg,
            packed,
            used_tokens,
            budget,
            ranked,
            eval_ram,
            ram_by_id,
            superseded_ids,
            superseded_by,
            relevance_by_id,
            header_by_run,
            trigger_by_run,
            from_shortlist,
            shortlist_run_probs,
        )

    packed.sort(key=lambda entry: entry.event_id)
    if mutate_ram and not store.read_only:
        next_run_num = store.latest_run_id() + 1
        touched_ids = [e.event_id for e in packed if e.mode == "VERBATIM"]
        if touched_ids:
            store.touch_access(touched_ids, run_id=next_run_num)

    return L1Context(
        prompt=prompt,
        entries=packed,
        total_tokens=used_tokens,
        budget_tokens=budget,
        ram_candidates_evaluated=len(eval_ram),
        superseded_skipped=superseded_skipped,
        contradiction_pairs=contradiction_pairs,
        low_confidence_warning=low_confidence,
        truncated_candidates_count=truncated_candidates_count,
        max_relevance_score=round(max_score, 4),
        mmu_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )
