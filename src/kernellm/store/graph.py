from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING

from ..models import (
    AuthorityKind,
    EdgeRelation,
    EpistemicKind,
    Event,
    GraphEdge,
    IntrinsicAxes,
    ScopeKind,
)

if TYPE_CHECKING:
    from . import KernelStore

_MAX_I64 = (1 << 63) - 1


def row_to_axes(row: sqlite3.Row, *, id_col: str = "event_id") -> IntrinsicAxes:
    return IntrinsicAxes(
        event_id=int(row[id_col]),
        epistemic_kind=EpistemicKind(row["epistemic_kind"]),
        epistemic_probs=json.loads(row["epistemic_probs_json"]),
        authority=AuthorityKind(row["authority"]),
        authority_probs=json.loads(row["authority_probs_json"]),
        scope=ScopeKind(row["scope"]),
        scope_probs=json.loads(row["scope_probs_json"]),
        reconstructibility=float(row["reconstructibility"]),
        state_delta=float(row["state_delta"]),
        in_ram=bool(row["in_ram"]),
        last_accessed_run=int(row["last_accessed_run"]),
        access_count=int(row["access_count"]),
    )


def row_to_edge(row: sqlite3.Row) -> GraphEdge:
    return GraphEdge(
        src_id=int(row["src_id"]),
        dst_id=int(row["dst_id"]),
        relation=EdgeRelation(row["relation"]),
        probability=float(row["probability"]),
        confidence=float(row["confidence"]),
        created_at=float(row["created_at"]),
    )


def save_axes(store: KernelStore, axes: IntrinsicAxes) -> None:
    store.conn.execute(
        """
        INSERT INTO event_axes (
            event_id, epistemic_kind, epistemic_probs_json,
            authority, authority_probs_json,
            scope, scope_probs_json,
            reconstructibility, state_delta,
            in_ram, last_accessed_run, access_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(event_id) DO UPDATE SET
            epistemic_kind = excluded.epistemic_kind,
            epistemic_probs_json = excluded.epistemic_probs_json,
            authority = excluded.authority,
            authority_probs_json = excluded.authority_probs_json,
            scope = excluded.scope,
            scope_probs_json = excluded.scope_probs_json,
            reconstructibility = excluded.reconstructibility,
            state_delta = excluded.state_delta,
            in_ram = excluded.in_ram,
            last_accessed_run = excluded.last_accessed_run,
            access_count = excluded.access_count
        """,
        (
            axes.event_id, axes.epistemic_kind.value, json.dumps(axes.epistemic_probs),
            axes.authority.value, json.dumps(axes.authority_probs),
            axes.scope.value, json.dumps(axes.scope_probs),
            axes.reconstructibility, axes.state_delta,
            1 if axes.in_ram else 0, axes.last_accessed_run, axes.access_count,
        ),
    )
    store._maybe_commit()


def get_axes_map(store: KernelStore, event_ids: list[int]) -> dict[int, IntrinsicAxes]:
    uniq = sorted({eid for eid in event_ids if isinstance(eid, int) and not isinstance(eid, bool) and 1 <= eid <= _MAX_I64})
    if not uniq:
        return {}
    out: dict[int, IntrinsicAxes] = {}
    for i in range(0, len(uniq), 400):
        chunk = uniq[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        rows = store.conn.execute(f"SELECT * FROM event_axes WHERE event_id IN ({ph})", chunk).fetchall()
        for r in rows:
            ax = row_to_axes(r)
            out[ax.event_id] = ax
    return out


def get_ram_items(store: KernelStore) -> list[tuple[Event, IntrinsicAxes]]:
    rows = store.conn.execute(
        """
        SELECT e.*, a.epistemic_kind, a.epistemic_probs_json,
               a.authority, a.authority_probs_json,
               a.scope, a.scope_probs_json,
               a.reconstructibility, a.state_delta,
               a.in_ram, a.last_accessed_run, a.access_count
        FROM events e
        JOIN event_axes a ON a.event_id = e.id
        WHERE a.in_ram = 1
        ORDER BY e.id ASC
        """
    ).fetchall()
    return [(store._row_to_event(r), row_to_axes(r, id_col="id")) for r in rows]


def get_edges_for_events(store: KernelStore, event_ids: list[int]) -> list[GraphEdge]:
    if not event_ids:
        return []
    uniq = sorted(set(event_ids))
    seen: dict[tuple[int, int, str], GraphEdge] = {}
    for i in range(0, len(uniq), 400):
        chunk = uniq[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        rows = store.conn.execute(
            f"SELECT * FROM event_edges WHERE src_id IN ({ph}) OR dst_id IN ({ph}) ORDER BY src_id ASC, dst_id ASC",
            [*chunk, *chunk],
        ).fetchall()
        for r in rows:
            edge = row_to_edge(r)
            seen[(edge.src_id, edge.dst_id, edge.relation.value)] = edge
    return sorted(seen.values(), key=lambda e: (e.src_id, e.dst_id, e.relation.value))


def get_neighbors(
    store: KernelStore,
    event_ids: list[int],
    *,
    min_probability: float = 0.65,
    limit_per_event: int = 8,
) -> dict[int, list[tuple[str, int, float]]]:
    clean_ids = sorted({eid for eid in event_ids if isinstance(eid, int) and not isinstance(eid, bool) and 1 <= eid <= _MAX_I64})
    if not clean_ids:
        return {}
    seen_edges: dict[tuple[int, int, str], float] = {}
    for i in range(0, len(clean_ids), 400):
        chunk = clean_ids[i : i + 400]
        ph = ",".join("?" for _ in chunk)
        rows = store.conn.execute(
            f"""
            SELECT src_id, dst_id, relation, probability
            FROM event_edges
            WHERE probability >= ?
              AND (src_id IN ({ph}) OR dst_id IN ({ph}))
            ORDER BY probability DESC, src_id DESC, dst_id DESC
            """,
            [float(min_probability), *chunk, *chunk],
        ).fetchall()
        for row in rows:
            key = (int(row["src_id"]), int(row["dst_id"]), str(row["relation"]))
            seen_edges[key] = max(seen_edges.get(key, 0.0), float(row["probability"]))
    ordered = sorted(
        ((prob, src, dst, rel) for (src, dst, rel), prob in seen_edges.items()),
        key=lambda t: (t[0], t[1], t[2], t[3]),
        reverse=True,
    )
    id_set = set(clean_ids)
    out: dict[int, list[tuple[str, int, float]]] = {eid: [] for eid in clean_ids}
    for prob, src_id, dst_id, rel in ordered:
        if src_id in id_set and len(out[src_id]) < limit_per_event:
            out[src_id].append((f"{rel}->", dst_id, prob))
        if dst_id in id_set and dst_id != src_id and len(out[dst_id]) < limit_per_event:
            out[dst_id].append((f"<-{rel}", src_id, prob))
    return out


def health_check(store: KernelStore) -> dict[str, object]:
    warnings: list[str] = []
    try:
        qc_row = store.conn.execute("PRAGMA quick_check(1)").fetchone()
        integrity = str(qc_row[0]) if qc_row else "unknown"
        if integrity.lower() != "ok":
            warnings.append(f"sqlite_quick_check:{integrity}")
    except sqlite3.DatabaseError as exc:
        integrity = f"error:{type(exc).__name__}"
        warnings.append(integrity)

    try:
        jm_row = store.conn.execute("PRAGMA journal_mode").fetchone()
        journal_mode = str(jm_row[0]).lower() if jm_row else "unknown"
    except sqlite3.DatabaseError:
        journal_mode = "unknown"

    def _safe_count(table_name: str, warn_tag: str | None) -> int:
        try:
            return int(store.conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])
        except sqlite3.DatabaseError:
            if warn_tag:
                warnings.append(warn_tag)
            return -1

    runs_cnt = _safe_count("runs", "runs_unavailable")
    events_cnt = _safe_count("events", "events_unavailable")
    fts_cnt = _safe_count("events_fts_docsize", "fts5_unavailable")
    if fts_cnt >= 0 and events_cnt >= 0 and fts_cnt != events_cnt:
        warnings.append(f"fts_parity_drift:events={events_cnt},fts={fts_cnt}")

    emb_cnt = _safe_count("run_embeddings", "run_embeddings_unavailable")
    chunk_emb_cnt = _safe_count("chunk_embeddings", None)
    edge_cnt = _safe_count("event_edges", "event_edges_unavailable")
    return {
        "ok": len(warnings) == 0,
        "integrity": integrity,
        "journal_mode": journal_mode,
        "runs": runs_cnt,
        "events": events_cnt,
        "fts_docs": fts_cnt,
        "embeddings": emb_cnt,
        "chunk_embeddings": max(0, chunk_emb_cnt),
        "edges": edge_cnt,
        "warnings": warnings,
    }
