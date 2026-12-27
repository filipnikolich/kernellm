"""Candidate fetching, directive publishing, atomic polling, and dry-run steering simulation."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from ..entities import estimate_tokens
from ..models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, ScopeKind
from ..store import KernelStore
from .gate import SelectiveRelevanceGate
from .models import (
    HUMAN_STEER_SOURCES,
    MAX_INJECT_ITEMS_PER_STEP,
    ActiveRunProfile,
    SteeringCandidate,
    SteeringVerdict,
    extract_focus_symbols,
    format_steering_content,
    parse_steering_metadata,
)
from .registry import (
    append_steering_verdicts,
    get_active_run_profile,
    list_active_runs,
    locked_registry,
)


def fetch_steering_candidates(
    store: KernelStore,
    *,
    since_event_id: int,
    pending_ids: list[int] | None = None,
    limit: int = 24,
    high_priority_only: bool = False,
) -> tuple[list[SteeringCandidate], set[int], int]:
    """Fetch new candidate steering/coherence events strictly after `since_event_id` (plus `pending_ids`)."""
    pend = sorted({int(x) for x in (pending_ids or []) if int(x) > 0})
    head_row = store.conn.execute("SELECT COALESCE(MAX(id), 0) AS max_id FROM events").fetchone()
    head_id = int(head_row["max_id"]) if head_row else 0
    if head_id <= since_event_id and not pend:
        return [], set(), head_id

    sup_rows = store.conn.execute(
        "SELECT DISTINCT dst_id FROM event_edges WHERE relation = 'SUPERSEDES' AND probability >= 0.65"
    ).fetchall()
    superseded_ids = {int(r["dst_id"]) for r in sup_rows}

    hp_clause = (
        "AND ((e.tool_name = 'steer' AND (e.content LIKE '%priority=high%' OR e.content LIKE '%priority=critical%')) "
        "OR e.id IN (SELECT src_id FROM event_edges WHERE relation = 'SUPERSEDES' AND probability >= 0.65))"
        if high_priority_only
        else ""
    )
    if pend:
        p_ph = ",".join("?" for _ in pend)
        rows = store.conn.execute(
            f"""
            SELECT e.id, e.run_id, e.kind, e.tool_name, e.content, e.entities_json, e.token_count, e.created_at,
                   a.epistemic_kind, a.authority, a.scope
            FROM events e
            JOIN event_axes a ON a.event_id = e.id
            WHERE (e.id > ? OR e.id IN ({p_ph}))
              AND a.epistemic_kind IN ('DECISION', 'CORRECTION', 'REJECTION', 'MUTATION')
              {hp_clause}
            ORDER BY e.id ASC
            LIMIT ?
            """,
            (since_event_id, *pend, limit),
        ).fetchall()
    else:
        rows = store.conn.execute(
            f"""
            SELECT e.id, e.run_id, e.kind, e.tool_name, e.content, e.entities_json, e.token_count, e.created_at,
                   a.epistemic_kind, a.authority, a.scope
            FROM events e
            JOIN event_axes a ON a.event_id = e.id
            WHERE e.id > ?
              AND a.epistemic_kind IN ('DECISION', 'CORRECTION', 'REJECTION', 'MUTATION')
              {hp_clause}
            ORDER BY e.id ASC
            LIMIT ?
            """,
            (since_event_id, limit),
        ).fetchall()
    if not rows:
        return [], superseded_ids, head_id

    cand_ids = [int(r["id"]) for r in rows]
    ph = ",".join("?" for _ in cand_ids)
    edge_rows = store.conn.execute(
        f"""
        SELECT src_id, dst_id, relation, probability
        FROM event_edges
        WHERE (src_id IN ({ph}) OR dst_id IN ({ph})) AND probability >= 0.55
        """,
        [*cand_ids, *cand_ids],
    ).fetchall()
    sup_by_src: dict[int, list[int]] = {}
    contra_by_node: dict[int, list[int]] = {}
    rel_by_node: dict[int, list[int]] = {}
    for er in edge_rows:
        s_id, d_id = int(er["src_id"]), int(er["dst_id"])
        rel = str(er["relation"])
        if rel == "SUPERSEDES":
            sup_by_src.setdefault(s_id, []).append(d_id)
        elif rel == "CONTRADICTS":
            contra_by_node.setdefault(s_id, []).append(d_id)
            contra_by_node.setdefault(d_id, []).append(s_id)
        else:
            rel_by_node.setdefault(s_id, []).append(d_id)
            rel_by_node.setdefault(d_id, []).append(s_id)

    candidates: list[SteeringCandidate] = []
    for r in rows:
        eid = int(r["id"])
        content = str(r["content"])
        tool_name = str(r["tool_name"] or "")
        meta = (
            parse_steering_metadata(content)
            if tool_name == "steer"
            else {
                "source_core": "",
                "target_core": None,
                "target_run_id": None,
                "workstream": None,
                "priority": "normal",
                "force_broadcast": False,
            }
        )
        try:
            ents = json.loads(r["entities_json"] or "[]")
            if not isinstance(ents, list):
                ents = []
        except Exception:  # noqa: BLE001
            ents = []
        candidates.append(
            SteeringCandidate(
                event_id=eid,
                source_run_id=int(r["run_id"]),
                content=content,
                epistemic_kind=str(r["epistemic_kind"]),
                scope=str(r["scope"]),
                authority=str(r["authority"]),
                source_core=str(meta["source_core"] or ""),
                target_core=meta["target_core"],
                target_run_id=meta["target_run_id"],
                workstream=meta["workstream"],
                priority=str(meta["priority"] or "normal"),
                force_broadcast=bool(meta["force_broadcast"]),
                entities=[str(x) for x in ents],
                token_count=int(r["token_count"] or estimate_tokens(content)),
                created_at=float(r["created_at"]),
                supersedes_ids=sup_by_src.get(eid, []),
                contradicts_ids=contra_by_node.get(eid, []),
                related_edge_ids=rel_by_node.get(eid, []),
                event_kind=str(r["kind"] or ""),
                tool_name=tool_name,
            )
        )
    return candidates, superseded_ids, head_id


def publish_steering_directive(
    store: KernelStore,
    statement: str,
    *,
    source: str = "user",
    target_core: str | None = None,
    target_run_id: int | None = None,
    priority: str = "high",
    scope: str = "global",
    workstream: str | None = None,
    force_broadcast: bool = False,
    kind: str = "CORRECTION",
    authority: AuthorityKind | None = None,
) -> tuple[int, int, str]:
    """Persist a verbatim steering directive onto SQLite WAL Disk ($0 LLM cost)."""
    clean_stmt = statement.strip()
    if not clean_stmt:
        raise ValueError("Steering statement must be non-empty.")

    ep_map = {
        "DECISION": EpistemicKind.DECISION,
        "CORRECTION": EpistemicKind.CORRECTION,
        "REJECTION": EpistemicKind.REJECTION,
    }
    sc_map = {
        "global": ScopeKind.GLOBAL,
        "subsystem": ScopeKind.SUBSYSTEM,
        "local": ScopeKind.LOCAL,
    }
    formatted = format_steering_content(
        clean_stmt,
        source=source,
        target_core=target_core,
        target_run_id=target_run_id,
        priority=priority,
        workstream=workstream,
        force_broadcast=force_broadcast,
    )
    resolved_auth = authority or (
        AuthorityKind.USER_EXPLICIT
        if source.lower() in HUMAN_STEER_SOURCES
        else AuthorityKind.WORLD_VERIFIED
    )
    rec = store.start_run(
        trigger_prompt=f"[steer:{source}] {clean_stmt[:140]}",
        provider_name=f"steer:{source}",
    )
    try:
        with store.batch():
            ev = store.append_event(rec.run_id, EventKind.ASSISTANT_TEXT, formatted, tool_name="steer")
            store.save_axes(
                IntrinsicAxes(
                    event_id=ev.id,
                    epistemic_kind=ep_map.get(kind.upper(), EpistemicKind.CORRECTION),
                    authority=resolved_auth,
                    scope=sc_map.get(scope.lower(), ScopeKind.GLOBAL),
                    reconstructibility=0.02,
                    state_delta=0.98,
                    in_ram=True,
                    last_accessed_run=rec.run_id,
                    access_count=1,
                )
            )
    finally:
        store.finish_run(rec.run_id)
    return ev.id, rec.run_id, formatted


def _apply_verdict_filter(
    verdict: SteeringVerdict,
    verdict_filter: Callable[[SteeringVerdict], bool] | None,
) -> SteeringVerdict:
    if verdict.decision == "INJECT" and verdict_filter is not None and not verdict_filter(verdict):
        return replace(verdict, decision="FILTER", filter_reason="hidden_path_or_untrusted_provenance")
    return verdict


def poll_and_gate_for_run(
    store: KernelStore,
    db_path: str | Path,
    run_id: int,
    *,
    gate: SelectiveRelevanceGate | None = None,
    delivery_channel: str = "pre_invocation_hook",
    high_priority_only: bool = False,
    commit_delivery: bool = True,
    verdict_filter: Callable[[SteeringVerdict], bool] | None = None,
) -> tuple[list[SteeringVerdict], list[SteeringVerdict]]:
    """Evaluate all unseen WAL brain events for `run_id`, atomically committing delivered IDs."""
    active_gate = gate or SelectiveRelevanceGate()
    prof = get_active_run_profile(db_path, run_id)
    if prof is None:
        return [], []

    since_id = max([prof.cursor_event_id, *prof.evaluated_event_ids, *prof.delivered_event_ids])
    candidates, superseded_ids, _head_id = fetch_steering_candidates(
        store,
        since_event_id=since_id,
        pending_ids=prof.pending_event_ids,
        high_priority_only=high_priority_only,
    )
    if not candidates:
        return [], []

    skipped_normal_ids: list[int] = []
    if high_priority_only and commit_delivery:
        max_hp_id = max(c.event_id for c in candidates)
        cand_id_set = {c.event_id for c in candidates}
        if max_hp_id > since_id + 1:
            skipped_rows = store.conn.execute(
                """
                SELECT e.id
                FROM events e
                JOIN event_axes a ON a.event_id = e.id
                WHERE e.id > ? AND e.id < ?
                  AND a.epistemic_kind IN ('DECISION', 'CORRECTION', 'REJECTION', 'MUTATION')
                ORDER BY e.id ASC
                LIMIT 100
                """,
                (since_id, max_hp_id),
            ).fetchall()
            skipped_normal_ids = [
                int(r["id"]) for r in skipped_rows if int(r["id"]) not in cand_id_set
            ]

    injected: list[SteeringVerdict] = []
    filtered: list[SteeringVerdict] = []

    if commit_delivery:
        with locked_registry(db_path) as state:
            raw_rec = state["active_runs"].get(str(run_id))
            if not isinstance(raw_rec, dict):
                return [], []
            cur_prof = ActiveRunProfile.from_dict(raw_rec)
            pending_set = set(cur_prof.pending_event_ids)
            for sid in skipped_normal_ids:
                if sid not in cur_prof.delivered_event_ids and sid not in cur_prof.evaluated_event_ids:
                    pending_set.add(sid)
            for cand in candidates:
                if cand.event_id in cur_prof.delivered_event_ids or cand.event_id in cur_prof.evaluated_event_ids:
                    pending_set.discard(cand.event_id)
                    continue
                if high_priority_only and cand.priority not in {"high", "critical"} and not (
                    set(cand.supersedes_ids) & set(cur_prof.loaded_l1_event_ids)
                ):
                    pending_set.add(cand.event_id)
                    continue
                v = _apply_verdict_filter(
                    active_gate.evaluate(
                        cur_prof, cand, superseded_ids=superseded_ids, delivery_channel=delivery_channel
                    ),
                    verdict_filter,
                )
                if v.decision == "INJECT" and len(injected) < MAX_INJECT_ITEMS_PER_STEP:
                    injected.append(v)
                    cur_prof.delivered_event_ids.append(cand.event_id)
                    cur_prof.evaluated_event_ids.append(cand.event_id)
                    pending_set.discard(cand.event_id)
                    cur_prof.injected_tokens += v.token_count
                    cur_prof.steering_count += 1
                elif v.decision == "INJECT":
                    pending_set.add(cand.event_id)
                else:
                    filtered.append(v)
                    cur_prof.evaluated_event_ids.append(cand.event_id)
                    pending_set.discard(cand.event_id)
                    if v.filter_reason not in {"self_originated", "already_delivered"}:
                        cur_prof.filtered_count += 1
            cur_prof.pending_event_ids = sorted(pending_set)[-100:]
            cur_prof.evaluated_event_ids = cur_prof.evaluated_event_ids[-200:]
            cur_prof.delivered_event_ids = cur_prof.delivered_event_ids[-200:]
            cur_prof.updated_at = time.time()
            state["active_runs"][str(run_id)] = cur_prof.to_dict()

        meaningful = [
            *injected,
            *[v for v in filtered if v.filter_reason not in {"self_originated", "already_delivered"}],
        ]
        append_steering_verdicts(db_path, meaningful)
    else:
        for cand in candidates:
            if high_priority_only and cand.priority not in {"high", "critical"} and not (
                set(cand.supersedes_ids) & set(prof.loaded_l1_event_ids)
            ):
                continue
            v = _apply_verdict_filter(
                active_gate.evaluate(
                    prof, cand, superseded_ids=superseded_ids, delivery_channel=delivery_channel
                ),
                verdict_filter,
            )
            if v.decision == "INJECT" and len(injected) < MAX_INJECT_ITEMS_PER_STEP:
                injected.append(v)
            elif v.decision != "INJECT":
                filtered.append(v)

    return injected, filtered


def simulate_steering_against_active(
    _store: KernelStore | None,
    db_path: str | Path,
    statement: str,
    *,
    target_core: str | None = None,
    target_run_id: int | None = None,
    priority: str = "high",
    scope: str = "global",
    workstream: str | None = None,
    force_broadcast: bool = False,
    kind: str = "CORRECTION",
    profiles: list[ActiveRunProfile] | None = None,
    gate: SelectiveRelevanceGate | None = None,
) -> list[SteeringVerdict]:
    """Dry-run the Selective Relevance Gate against all active cores (or supplied profiles)."""
    active_gate = gate or SelectiveRelevanceGate()
    target_profiles = profiles if profiles is not None else list_active_runs(db_path, running_only=True)
    formatted = format_steering_content(
        statement,
        source="user",
        target_core=target_core,
        target_run_id=target_run_id,
        priority=priority,
        workstream=workstream,
        force_broadcast=force_broadcast,
    )
    cand = SteeringCandidate(
        event_id=0,
        source_run_id=0,
        content=formatted,
        epistemic_kind=kind.upper(),
        scope=scope.lower(),
        authority="USER_EXPLICIT",
        source_core="user",
        target_core=target_core if target_core and target_core.lower() not in {"", "auto", "all"} else None,
        target_run_id=target_run_id,
        workstream=(workstream or "").strip().lstrip("#").lower() or None,
        priority=priority.lower(),
        force_broadcast=force_broadcast,
        entities=extract_focus_symbols(statement),
        token_count=estimate_tokens(formatted),
        tool_name="steer",
    )
    return [active_gate.evaluate(prof, cand, delivery_channel="simulation") for prof in target_profiles]
