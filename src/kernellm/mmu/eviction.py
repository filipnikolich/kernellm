"""RAM eviction policy for the Cognitive MMU (never deletes from Disk)."""

from __future__ import annotations

from ..models import (
    AuthorityKind,
    EdgeRelation,
    EpistemicKind,
    Event,
    EventKind,
    IntrinsicAxes,
    ScopeKind,
)
from ..store import KernelStore
from .config import MMUConfig


def evict_ram_if_needed(
    store: KernelStore,
    config: MMUConfig,
    current_run_id: int,
) -> list[int]:
    """Evict stale scaffolding and lowest-retention items from RAM to Disk-only."""
    ram_items = store.get_ram_items()
    evicted_ids: list[int] = []

    stale_tools = [
        ev.id
        for ev, ax in ram_items
        if ev.kind == EventKind.TOOL_UNIT and ax.last_accessed_run < current_run_id
    ]
    current_tools = [
        ev.id
        for ev, ax in ram_items
        if ev.kind == EventKind.TOOL_UNIT and ax.last_accessed_run >= current_run_id
    ]
    if len(current_tools) > config.max_recent_tool_units_in_ram:
        stale_tools.extend(current_tools[: -config.max_recent_tool_units_in_ram])
    if stale_tools:
        store.set_ram_residency(stale_tools, in_ram=False)
        evicted_ids.extend(stale_tools)
        stale_set = set(stale_tools)
        ram_items = [(ev, ax) for ev, ax in ram_items if ev.id not in stale_set]

    overflow = len(ram_items) - config.max_ram_items
    if overflow <= 0:
        return evicted_ids

    superseded = store.get_superseded_ids(config.supersede_threshold)
    resolved = store.get_resolved_ids(config.edge_threshold)
    dead_ends = {
        e.dst_id
        for e in store.get_all_edges()
        if e.relation == EdgeRelation.DEAD_END_OF and e.probability >= config.edge_threshold
    }

    def _retention_score(ev: Event, ax: IntrinsicAxes) -> float:
        score = 0.0
        if ev.id in superseded:
            score -= 50.0
        if ev.id in dead_ends:
            score -= 35.0
        if ax.epistemic_kind in {
            EpistemicKind.DECISION,
            EpistemicKind.REJECTION,
            EpistemicKind.CORRECTION,
        }:
            score += 40.0
        elif ax.epistemic_kind == EpistemicKind.OPEN_THREAD and ev.id not in resolved:
            score += 35.0
        elif ax.epistemic_kind == EpistemicKind.SCAFFOLDING:
            score -= 20.0
        if ax.authority == AuthorityKind.USER_EXPLICIT:
            score += 15.0
        if ax.scope == ScopeKind.GLOBAL:
            score += 20.0
        elif ax.scope == ScopeKind.SUBSYSTEM:
            score += 8.0
        score -= 15.0 * ax.reconstructibility
        score += 10.0 * ax.state_delta
        age = max(0, current_run_id - ax.last_accessed_run)
        score -= min(30.0, age * 0.5)
        score += min(10.0, ax.access_count * 1.5)
        return score

    ranked = sorted(ram_items, key=lambda pair: _retention_score(pair[0], pair[1]))
    cap_evict_ids = [ev.id for ev, _ in ranked[:overflow]]
    store.set_ram_residency(cap_evict_ids, in_ram=False)
    evicted_ids.extend(cap_evict_ids)
    return evicted_ids
