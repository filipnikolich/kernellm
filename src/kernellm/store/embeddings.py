from __future__ import annotations

import math
import numbers
import sqlite3
import struct
import time
from typing import Any

from ..models import Event, EventKind

_FLOAT32_MAX = 3.4028235e38


def pack_float32_vector(vector: list[float]) -> bytes:
    if vector is None or len(vector) == 0:
        raise ValueError("Embedding vector must be non-empty.")
    clean: list[float] = []
    for x in vector:
        if isinstance(x, bool) or not isinstance(x, numbers.Real):
            raise ValueError(f"Embedding vector contains non-numeric entry: {type(x).__name__}")
        try:
            fv = float(x)
        except OverflowError as exc:
            raise ValueError("Embedding vector value overflows float.") from exc
        if not math.isfinite(fv) or abs(fv) > _FLOAT32_MAX:
            raise ValueError("Embedding vector contains non-finite or out-of-float32-range value.")
        clean.append(fv)
    return struct.pack(f"<{len(clean)}f", *clean)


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
    """Partition a run's verbatim turns into user-focused text chunks.

    Covers 100% of USER_MESSAGE text and up to `max_assistant_turns` compact assistant leads
    (each capped at `assistant_lead_chars`) so verbose assistant essays do not dilute dense recall.
    """
    prefix = f"{run_header}\n" if run_header else ""
    eff_max = max(400, int(chunk_chars))
    eff_ov = max(0, min(eff_max // 3, int(overlap_chars)))
    chunks: list[tuple[int, int, str]] = []
    buf_parts: list[str] = []
    buf_len = len(prefix)
    buf_eid: int | None = None
    chunk_idx = 0
    assistant_count = 0

    def _flush() -> None:
        nonlocal buf_parts, buf_len, buf_eid, chunk_idx
        if buf_parts and buf_eid is not None:
            chunks.append((buf_eid, chunk_idx, prefix + "\n".join(buf_parts)))
            chunk_idx += 1
        buf_parts = []
        buf_len = len(prefix)
        buf_eid = None

    for ev in events:
        if ev.kind == EventKind.TOOL_UNIT:
            continue
        if ev.kind == EventKind.ASSISTANT_TEXT:
            if not include_assistant or assistant_lead_chars <= 0:
                continue
            if max_assistant_turns is not None and assistant_count >= max_assistant_turns:
                continue
            assistant_count += 1
            text = f"A: {ev.content[:assistant_lead_chars]}"
        else:
            text = f"U: {ev.content}"

        if len(text) + len(prefix) <= eff_max:
            if buf_parts and buf_len + len(text) + 1 > eff_max:
                _flush()
            if buf_eid is None:
                buf_eid = ev.id
            buf_parts.append(text)
            buf_len += len(text) + 1
        else:
            _flush()
            step = max(200, eff_max - len(prefix) - eff_ov)
            pos = 0
            while pos < len(text):
                piece = text[pos : pos + max(200, eff_max - len(prefix))]
                chunks.append((ev.id, chunk_idx, prefix + piece))
                chunk_idx += 1
                if pos + len(piece) >= len(text):
                    break
                pos += step
    _flush()
    return chunks


def _compute_cosine_scores(
    rows: list[sqlite3.Row],
    query_vector: list[float],
    key_fn: Any,
) -> tuple[list[Any], list[float]]:
    q_dim = len(query_vector)
    if q_dim == 0 or not rows:
        return [], []
    expected_bytes = q_dim * 4

    try:
        import numpy as np  # type: ignore[import-not-found]

        keys: list[Any] = []
        blobs: list[bytes] = []
        for r in rows:
            if int(r["dim"]) != q_dim:
                continue
            blob = bytes(r["vector_blob"])
            if len(blob) != expected_bytes:
                continue
            keys.append(key_fn(r))
            blobs.append(blob)
        if not keys:
            return [], []
        mat = np.frombuffer(b"".join(blobs), dtype="<f4").reshape(len(keys), q_dim).astype(np.float64)
        q = np.asarray(query_vector, dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0 or not math.isfinite(q_norm):
            return [], []
        norms = np.linalg.norm(mat, axis=1)
        valid_mask = (norms > 0.0) & np.isfinite(norms)
        sims = np.zeros(len(keys), dtype=np.float64)
        if np.any(valid_mask):
            raw_sims = (mat[valid_mask] @ q) / (norms[valid_mask] * q_norm)
            sims[valid_mask] = np.where(np.isfinite(raw_sims), raw_sims, 0.0)
        return keys, sims.tolist()
    except ImportError:
        pass

    q_norm = math.sqrt(sum(x * x for x in query_vector))
    if q_norm == 0.0 or not math.isfinite(q_norm):
        return [], []
    keys_py: list[Any] = []
    sims_py: list[float] = []
    for r in rows:
        if int(r["dim"]) != q_dim:
            continue
        blob = bytes(r["vector_blob"])
        if len(blob) != expected_bytes:
            continue
        vec = struct.unpack(f"<{q_dim}f", blob)
        v_norm = math.sqrt(sum(b * b for b in vec))
        if v_norm > 0.0 and math.isfinite(v_norm):
            raw_sim = sum(a * b for a, b in zip(query_vector, vec)) / (q_norm * v_norm)
            sim = raw_sim if math.isfinite(raw_sim) else 0.0
        else:
            sim = 0.0
        keys_py.append(key_fn(r))
        sims_py.append(sim)
    return keys_py, sims_py


def save_run_embedding(
    conn: sqlite3.Connection,
    run_id: int,
    vector: list[float],
    *,
    model: str,
) -> None:
    blob = pack_float32_vector(vector)
    conn.execute(
        """
        INSERT INTO run_embeddings (run_id, model, dim, vector_blob, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(run_id, model) DO UPDATE SET
            dim = excluded.dim,
            vector_blob = excluded.vector_blob,
            updated_at = excluded.updated_at
        """,
        (run_id, model, len(vector), blob, time.time()),
    )


def save_chunk_embedding(
    conn: sqlite3.Connection,
    run_id: int,
    event_id: int,
    chunk_idx: int,
    vector: list[float],
    *,
    model: str,
) -> None:
    blob = pack_float32_vector(vector)
    conn.execute(
        """
        INSERT INTO chunk_embeddings (run_id, event_id, chunk_idx, model, dim, vector_blob, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(event_id, chunk_idx, model) DO UPDATE SET
            run_id = excluded.run_id,
            dim = excluded.dim,
            vector_blob = excluded.vector_blob,
            updated_at = excluded.updated_at
        """,
        (run_id, event_id, chunk_idx, model, len(vector), blob, time.time()),
    )


def save_chunk_embeddings_batch(
    conn: sqlite3.Connection,
    items: list[tuple[int, int, int, list[float]]],
    *,
    model: str,
) -> None:
    if not items:
        return
    now = time.time()
    rows = [
        (rid, eid, cidx, model, len(vec), pack_float32_vector(vec), now)
        for rid, eid, cidx, vec in items
    ]
    conn.executemany(
        """
        INSERT INTO chunk_embeddings (run_id, event_id, chunk_idx, model, dim, vector_blob, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(event_id, chunk_idx, model) DO UPDATE SET
            run_id = excluded.run_id,
            dim = excluded.dim,
            vector_blob = excluded.vector_blob,
            updated_at = excluded.updated_at
        """,
        rows,
    )


def get_embedded_run_ids(conn: sqlite3.Connection, *, model: str | None = None) -> set[int]:
    rids: set[int] = set()
    for table in ("run_embeddings", "chunk_embeddings"):
        try:
            if model:
                rows = conn.execute(f"SELECT DISTINCT run_id FROM {table} WHERE model = ?", (model,)).fetchall()
            else:
                rows = conn.execute(f"SELECT DISTINCT run_id FROM {table}").fetchall()
            rids.update(int(r["run_id"]) for r in rows)
        except sqlite3.OperationalError:
            continue
    return rids


def search_chunk_embeddings_cosine(
    conn: sqlite3.Connection,
    query_vector: list[float],
    *,
    limit: int = 60,
    model: str | None = None,
    allowed_run_ids: set[int] | None = None,
) -> list[tuple[int, int, float]]:
    if limit <= 0 or not query_vector:
        return []
    if allowed_run_ids is not None and not allowed_run_ids:
        return []
    try:
        if model:
            rows = conn.execute(
                "SELECT run_id, event_id, dim, vector_blob FROM chunk_embeddings WHERE model = ?",
                (model,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT run_id, event_id, dim, vector_blob FROM chunk_embeddings").fetchall()
    except sqlite3.OperationalError:
        return []
    if allowed_run_ids is not None:
        rows = [r for r in rows if int(r["run_id"]) in allowed_run_ids]
    keys, sims = _compute_cosine_scores(rows, query_vector, lambda r: (int(r["run_id"]), int(r["event_id"])))
    if not keys:
        return []
    scored = [(rid, eid, sim) for (rid, eid), sim in zip(keys, sims)]
    scored.sort(key=lambda t: t[2], reverse=True)
    return scored[:limit]


def search_run_embeddings_cosine(
    conn: sqlite3.Connection,
    query_vector: list[float],
    *,
    limit: int = 40,
    model: str | None = None,
    allowed_run_ids: set[int] | None = None,
) -> list[tuple[int, float]]:
    """Rank all cached runs by exact max-cosine similarity across both chunk and run embeddings."""
    if limit <= 0 or not query_vector:
        return []
    if allowed_run_ids is not None and not allowed_run_ids:
        return []
    best_by_run: dict[int, float] = {}

    for table in ("chunk_embeddings", "run_embeddings"):
        try:
            if model:
                rows = conn.execute(
                    f"SELECT run_id, dim, vector_blob FROM {table} WHERE model = ?",
                    (model,),
                ).fetchall()
            else:
                rows = conn.execute(f"SELECT run_id, dim, vector_blob FROM {table}").fetchall()
        except sqlite3.OperationalError:
            continue
        if allowed_run_ids is not None:
            rows = [r for r in rows if int(r["run_id"]) in allowed_run_ids]
        keys, sims = _compute_cosine_scores(rows, query_vector, lambda r: int(r["run_id"]))
        for rid, sim in zip(keys, sims):
            prev = best_by_run.get(rid)
            if prev is None or sim > prev:
                best_by_run[rid] = sim

    if not best_by_run:
        return []
    ranked = sorted(best_by_run.items(), key=lambda p: p[1], reverse=True)
    return ranked[:limit]
