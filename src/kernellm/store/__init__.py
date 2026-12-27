from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path

from ..entities import estimate_tokens, extract_entities
from ..models import EdgeRelation, Event, EventKind, GraphEdge, IntrinsicAxes, RunRecord
from . import embeddings as _emb
from . import graph as _graph
from . import leases as _leases
from . import search as _search
from .schema import (
    REQUIRED_TABLES,
    SCHEMA_SQL,
    FileLease,
    FileLeaseResult,
    is_pid_alive,
    normalize_lease_path,
    sanitize_utf8,
)

__all__ = [
    "FileLease",
    "FileLeaseResult",
    "KernelStore",
    "normalize_lease_path",
]

_is_pid_alive = is_pid_alive
_sanitize_utf8 = sanitize_utf8
_MAX_I64 = (1 << 63) - 1


class KernelStore:
    """SQLite WAL store for append-only Disk events, RAM axes, embeddings, and causal edges."""

    def __init__(self, db_path: str | Path = ":memory:", *, read_only: bool = False) -> None:
        self.db_path = str(db_path)
        self.read_only = read_only
        self._batch_depth = 0
        if read_only and self.db_path != ":memory:":
            p = Path(self.db_path)
            if not p.is_file():
                raise FileNotFoundError(f"SQLite database not found: {self.db_path}")
            # Use immutable=1 when no live -wal exists so read-only inspection never creates -shm/-wal files.
            base_uri = p.resolve().as_uri()
            wal_path = Path(str(p.resolve()) + "-wal")
            has_live_wal = wal_path.exists() and wal_path.stat().st_size > 0
            if not has_live_wal:
                self.conn = sqlite3.connect(f"{base_uri}?mode=ro&immutable=1", uri=True, timeout=10.0)
            else:
                try:
                    self.conn = sqlite3.connect(f"{base_uri}?mode=ro", uri=True, timeout=10.0)
                    self.conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                except sqlite3.OperationalError:
                    try:
                        self.conn.close()
                    except Exception:
                        pass
                    self.conn = sqlite3.connect(f"{base_uri}?mode=ro&immutable=1", uri=True, timeout=10.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA busy_timeout = 10000")
            return

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout = 10000")
        self.conn.execute("PRAGMA foreign_keys = ON")
        existing = {
            r[0]
            for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if not REQUIRED_TABLES.issubset(existing):
            self.conn.executescript(SCHEMA_SQL)
            ev_cnt = self.conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            if ev_cnt > 0:
                doc_cnt = self.conn.execute("SELECT COUNT(*) FROM events_fts_docsize").fetchone()[0]
                if doc_cnt < ev_cnt:
                    self.conn.execute("INSERT INTO events_fts(events_fts) VALUES('rebuild')")
            self.conn.commit()

    def _maybe_commit(self) -> None:
        if self._batch_depth == 0:
            self.conn.commit()

    @contextlib.contextmanager
    def batch(self) -> Iterator[None]:
        self._batch_depth += 1
        try:
            yield
        except BaseException:
            if self._batch_depth == 1:
                self.conn.rollback()
            raise
        else:
            if self._batch_depth == 1:
                self.conn.commit()
        finally:
            self._batch_depth -= 1

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> KernelStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def start_run(
        self,
        trigger_prompt: str,
        *,
        l1_tokens: int = 0,
        l1_verbatim_count: int = 0,
        l1_pointer_count: int = 0,
        ram_size_at_start: int = 0,
        mmu_latency_ms: float = 0.0,
        provider_name: str = "",
        started_at: float | None = None,
    ) -> RunRecord:
        now = started_at if started_at is not None else time.time()
        safe_trigger = sanitize_utf8(trigger_prompt)
        safe_provider = sanitize_utf8(provider_name)
        cur = self.conn.execute(
            """
            INSERT INTO runs (
                trigger_prompt, started_at, l1_tokens, l1_verbatim_count,
                l1_pointer_count, ram_size_at_start, mmu_latency_ms, provider_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                safe_trigger, now, l1_tokens, l1_verbatim_count,
                l1_pointer_count, ram_size_at_start, mmu_latency_ms, safe_provider,
            ),
        )
        self._maybe_commit()
        return RunRecord(
            run_id=int(cur.lastrowid),
            trigger_prompt=safe_trigger,
            started_at=now,
            l1_tokens=l1_tokens,
            l1_verbatim_count=l1_verbatim_count,
            l1_pointer_count=l1_pointer_count,
            ram_size_at_start=ram_size_at_start,
            mmu_latency_ms=mmu_latency_ms,
            provider_name=safe_provider,
        )

    def finish_run(self, run_id: int, finished_at: float | None = None) -> None:
        now = finished_at if finished_at is not None else time.time()
        self.conn.execute("UPDATE runs SET finished_at = ? WHERE run_id = ?", (now, run_id))
        self._maybe_commit()

    def latest_run_id(self) -> int:
        row = self.conn.execute("SELECT MAX(run_id) AS m FROM runs").fetchone()
        return int(row["m"]) if row and row["m"] is not None else 0

    def list_runs(self) -> list[RunRecord]:
        rows = self.conn.execute("SELECT * FROM runs ORDER BY run_id ASC").fetchall()
        return [RunRecord(**dict(r)) for r in rows]

    @staticmethod
    def build_deterministic_run_chunks(
        events: list[Event],
        *,
        run_header: str = "",
        chunk_chars: int = 1600,
        overlap_chars: int = 200,
        include_assistant: bool = True,
        assistant_lead_chars: int = 240,
        max_assistant_turns: int | None = 3,
    ) -> list[tuple[int, int, str]]:
        return _emb.build_deterministic_run_chunks(
            events,
            run_header=run_header,
            chunk_chars=chunk_chars,
            overlap_chars=overlap_chars,
            include_assistant=include_assistant,
            assistant_lead_chars=assistant_lead_chars,
            max_assistant_turns=max_assistant_turns,
        )

    def save_run_embedding(
        self,
        run_id: int,
        vector: list[float],
        *,
        model: str = "openai/text-embedding-3-small",
    ) -> None:
        _emb.save_run_embedding(self.conn, run_id, vector, model=model)
        self._maybe_commit()

    def save_chunk_embedding(
        self,
        run_id: int,
        event_id: int,
        chunk_idx: int,
        vector: list[float],
        *,
        model: str,
    ) -> None:
        _emb.save_chunk_embedding(self.conn, run_id, event_id, chunk_idx, vector, model=model)
        self._maybe_commit()

    def save_chunk_embeddings_batch(
        self,
        items: list[tuple[int, int, int, list[float]]],
        *,
        model: str,
    ) -> None:
        _emb.save_chunk_embeddings_batch(self.conn, items, model=model)
        self._maybe_commit()

    def get_embedded_run_ids(self, *, model: str | None = None) -> set[int]:
        return _emb.get_embedded_run_ids(self.conn, model=model)

    def search_chunk_embeddings_cosine(
        self,
        query_vector: list[float],
        *,
        limit: int = 60,
        model: str | None = None,
        allowed_run_ids: set[int] | None = None,
    ) -> list[tuple[int, int, float]]:
        return _emb.search_chunk_embeddings_cosine(
            self.conn, query_vector, limit=limit, model=model, allowed_run_ids=allowed_run_ids
        )

    def search_run_embeddings_cosine(
        self,
        query_vector: list[float],
        *,
        limit: int = 40,
        model: str | None = None,
        allowed_run_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        return _emb.search_run_embeddings_cosine(
            self.conn, query_vector, limit=limit, model=model, allowed_run_ids=allowed_run_ids
        )

    def append_event(
        self,
        run_id: int,
        kind: EventKind,
        content: str,
        *,
        tool_name: str | None = None,
        entities: list[str] | None = None,
        created_at: float | None = None,
    ) -> Event:
        now = created_at if created_at is not None else time.time()
        safe_content = sanitize_utf8(content)
        safe_tool = sanitize_utf8(tool_name) if tool_name is not None else None
        ents = entities if entities is not None else extract_entities(safe_content, tool_name=safe_tool)
        toks = estimate_tokens(safe_content)
        cur = self.conn.execute(
            """
            INSERT INTO events (run_id, kind, content, tool_name, entities_json, token_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, kind.value, safe_content, safe_tool, json.dumps(ents), toks, now),
        )
        self._maybe_commit()
        return Event(
            id=int(cur.lastrowid),
            run_id=run_id,
            kind=kind,
            content=safe_content,
            tool_name=safe_tool,
            entities=ents,
            token_count=toks,
            created_at=now,
        )

    def get_event(self, event_id: int) -> Event | None:
        if isinstance(event_id, bool) or not isinstance(event_id, int) or not (1 <= event_id <= _MAX_I64):
            return None
        row = self.conn.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return self._row_to_event(row) if row else None

    def get_events(self, event_ids: list[int]) -> list[Event]:
        if not event_ids:
            return []
        uniq = sorted({eid for eid in event_ids if isinstance(eid, int) and not isinstance(eid, bool) and 1 <= eid <= _MAX_I64})
        if not uniq:
            return []
        out: list[Event] = []
        for i in range(0, len(uniq), 400):
            chunk = uniq[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            rows = self.conn.execute(f"SELECT * FROM events WHERE id IN ({ph}) ORDER BY id ASC", chunk).fetchall()
            out.extend(self._row_to_event(r) for r in rows)
        return out

    def list_all_events(self) -> list[Event]:
        rows = self.conn.execute("SELECT * FROM events ORDER BY id ASC").fetchall()
        return [self._row_to_event(r) for r in rows]

    def get_events_for_runs(self, run_ids: list[int] | set[int]) -> list[Event]:
        rids = sorted(set(run_ids))
        if not rids:
            return []
        out: list[Event] = []
        for i in range(0, len(rids), 400):
            chunk = rids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            rows = self.conn.execute(f"SELECT * FROM events WHERE run_id IN ({ph}) ORDER BY id ASC", chunk).fetchall()
            out.extend(self._row_to_event(r) for r in rows)
        return out

    def get_run_ids_in_date_range(self, *, date_from: str | None = None, date_to: str | None = None) -> list[int]:
        return _search.get_run_ids_in_date_range(self, date_from=date_from, date_to=date_to)

    def search_disk(
        self,
        query: str,
        limit: int = 15,
        *,
        use_fts5: bool = True,
        date_from: str | None = None,
        date_to: str | None = None,
        chronological: bool = False,
    ) -> list[Event]:
        return _search.search_disk(
            self, query, limit=limit, use_fts5=use_fts5,
            date_from=date_from, date_to=date_to, chronological=chronological,
        )

    def search_disk_hybrid(
        self,
        query: str,
        *,
        query_vector: list[float] | None = None,
        limit: int = 15,
        embedding_model: str | None = None,
        dense_runs: int = 8,
        date_from: str | None = None,
        date_to: str | None = None,
        chronological: bool = False,
    ) -> list[Event]:
        return _search.search_disk_hybrid(
            self, query, query_vector=query_vector, limit=limit,
            embedding_model=embedding_model, dense_runs=dense_runs,
            date_from=date_from, date_to=date_to, chronological=chronological,
        )

    def search_standing_constraints(self, query: str = "", *, limit: int = 8) -> list[int]:
        return _search.search_standing_constraints(self, query, limit=limit)

    def save_axes(self, axes: IntrinsicAxes) -> None:
        _graph.save_axes(self, axes)

    def get_axes(self, event_id: int) -> IntrinsicAxes | None:
        row = self.conn.execute("SELECT * FROM event_axes WHERE event_id = ?", (event_id,)).fetchone()
        return _graph.row_to_axes(row) if row else None

    def get_axes_map(self, event_ids: list[int]) -> dict[int, IntrinsicAxes]:
        return _graph.get_axes_map(self, event_ids)

    def get_ram_items(self) -> list[tuple[Event, IntrinsicAxes]]:
        return _graph.get_ram_items(self)

    def set_ram_residency(self, event_ids: list[int], in_ram: bool) -> None:
        if not event_ids:
            return
        flag = 1 if in_ram else 0
        for i in range(0, len(event_ids), 400):
            chunk = event_ids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            self.conn.execute(f"UPDATE event_axes SET in_ram = ? WHERE event_id IN ({ph})", [flag, *chunk])
        self._maybe_commit()

    def touch_access(self, event_ids: list[int], run_id: int) -> None:
        if not event_ids:
            return
        for i in range(0, len(event_ids), 400):
            chunk = event_ids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            self.conn.execute(
                f"UPDATE event_axes SET last_accessed_run = ?, access_count = access_count + 1, in_ram = 1 WHERE event_id IN ({ph})",
                [run_id, *chunk],
            )
        self._maybe_commit()

    def add_edge(self, edge: GraphEdge) -> None:
        self.conn.execute(
            """
            INSERT INTO event_edges (src_id, dst_id, relation, probability, confidence, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(src_id, dst_id, relation) DO UPDATE SET
                probability = excluded.probability,
                confidence = excluded.confidence,
                created_at = excluded.created_at
            """,
            (edge.src_id, edge.dst_id, edge.relation.value, edge.probability, edge.confidence, edge.created_at),
        )
        self._maybe_commit()

    def get_all_edges(self) -> list[GraphEdge]:
        rows = self.conn.execute("SELECT * FROM event_edges ORDER BY src_id ASC, dst_id ASC").fetchall()
        return [_graph.row_to_edge(r) for r in rows]

    def get_edges_for_events(self, event_ids: list[int]) -> list[GraphEdge]:
        return _graph.get_edges_for_events(self, event_ids)

    def get_superseded_ids(self, min_prob: float = 0.65) -> set[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT dst_id FROM event_edges WHERE relation = ? AND probability >= ?",
            (EdgeRelation.SUPERSEDES.value, min_prob),
        ).fetchall()
        return {int(r["dst_id"]) for r in rows}

    def get_resolved_ids(self, min_prob: float = 0.65) -> set[int]:
        rows = self.conn.execute(
            "SELECT DISTINCT dst_id FROM event_edges WHERE relation = ? AND probability >= ?",
            (EdgeRelation.RESOLVES.value, min_prob),
        ).fetchall()
        return {int(r["dst_id"]) for r in rows}

    def acquire_file_lease(self, path: str, **kwargs: object) -> FileLeaseResult:
        return _leases.acquire_file_lease(self, path, **kwargs)  # type: ignore[arg-type]

    def renew_file_lease(self, path: str, **kwargs: object) -> bool:
        return _leases.renew_file_lease(self, path, **kwargs)  # type: ignore[arg-type]

    def release_file_lease(self, path: str, **kwargs: object) -> bool:
        return _leases.release_file_lease(self, path, **kwargs)  # type: ignore[arg-type]

    def release_holder_leases(self, **kwargs: object) -> int:
        return _leases.release_holder_leases(self, **kwargs)  # type: ignore[arg-type]

    def list_file_leases(self, *, prune_stale: bool = True, now: float | None = None) -> list[FileLease]:
        return _leases.list_file_leases(self, prune_stale=prune_stale, now=now)

    def health_check(self) -> dict[str, object]:
        return _graph.health_check(self)

    def health_status_line(self) -> str:
        h = self.health_check()
        status = "OK" if h["ok"] else f"DEGRADED({','.join(h['warnings'])})"  # type: ignore[arg-type]
        return (
            f"[MEMORY HEALTH: {status} | runs={h['runs']} events={h['events']} "
            f"fts={h['fts_docs']} emb={h['embeddings']} chunks={h['chunk_embeddings']} "
            f"edges={h['edges']} journal={h['journal_mode']}]"
        )

    def get_neighbors(
        self,
        event_ids: list[int],
        *,
        min_probability: float = 0.65,
        limit_per_event: int = 8,
    ) -> dict[int, list[tuple[str, int, float]]]:
        return _graph.get_neighbors(self, event_ids, min_probability=min_probability, limit_per_event=limit_per_event)

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        return Event(
            id=int(row["id"]),
            run_id=int(row["run_id"]),
            kind=EventKind(row["kind"]),
            content=str(row["content"]),
            tool_name=row["tool_name"],
            entities=json.loads(row["entities_json"]),
            token_count=int(row["token_count"]),
            created_at=float(row["created_at"]),
        )
