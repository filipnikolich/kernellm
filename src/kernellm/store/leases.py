from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .schema import FileLease, FileLeaseResult, is_pid_alive, normalize_lease_path

if TYPE_CHECKING:
    from . import KernelStore


def row_to_lease(row: sqlite3.Row) -> FileLease:
    return FileLease(
        path=str(row["path"]),
        holder_core=str(row["holder_core"]),
        holder_pid=int(row["holder_pid"]),
        holder_run_id=int(row["holder_run_id"]) if row["holder_run_id"] is not None else None,
        wave_id=str(row["wave_id"] or ""),
        acquired_at=float(row["acquired_at"]),
        expires_at=float(row["expires_at"]),
        reason=str(row["reason"] or ""),
    )


def acquire_file_lease(
    store: KernelStore,
    path: str,
    *,
    holder_core: str,
    holder_pid: int | None = None,
    holder_run_id: int | None = None,
    wave_id: str = "",
    ttl_seconds: float = 180.0,
    reason: str = "",
    repo_root: Path | None = None,
    now: float | None = None,
) -> FileLeaseResult:
    if store._batch_depth > 0:
        raise RuntimeError("acquire_file_lease cannot be called inside an active store.batch() transaction.")
    norm = normalize_lease_path(path, repo_root=repo_root)
    if not norm:
        raise ValueError("Lease path cannot be empty")
    pid = int(holder_pid if holder_pid is not None else os.getpid())
    core = (holder_core or "central").strip() or "central"
    ttl = max(1.0, float(ttl_seconds))
    ts = float(now if now is not None else time.time())
    exp = ts + ttl

    store.conn.commit()
    store.conn.execute("BEGIN IMMEDIATE")
    try:
        row = store.conn.execute("SELECT * FROM file_leases WHERE path = ?", (norm,)).fetchone()
        reclaimed = False
        if row is not None:
            existing = row_to_lease(row)
            same_owner = existing.holder_core == core and existing.holder_pid == pid
            is_stale = existing.expires_at <= ts or not is_pid_alive(existing.holder_pid)
            if same_owner:
                store.conn.execute(
                    "UPDATE file_leases SET expires_at = ?, holder_run_id = COALESCE(?, holder_run_id), "
                    "wave_id = CASE WHEN ? != '' THEN ? ELSE wave_id END, "
                    "reason = CASE WHEN ? != '' THEN ? ELSE reason END WHERE path = ?",
                    (exp, holder_run_id, wave_id, wave_id, reason, reason, norm),
                )
                updated = row_to_lease(
                    store.conn.execute("SELECT * FROM file_leases WHERE path = ?", (norm,)).fetchone()
                )
                store.conn.commit()
                return FileLeaseResult(acquired=True, path=norm, lease=updated, renewed=True)
            if not is_stale:
                store.conn.commit()
                return FileLeaseResult(acquired=False, path=norm, conflict=existing)
            store.conn.execute("DELETE FROM file_leases WHERE path = ?", (norm,))
            reclaimed = True

        store.conn.execute(
            "INSERT INTO file_leases(path, holder_core, holder_pid, holder_run_id, wave_id, acquired_at, expires_at, reason) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (norm, core, pid, holder_run_id, wave_id or "", ts, exp, reason or ""),
        )
        lease = FileLease(norm, core, pid, holder_run_id, wave_id or "", ts, exp, reason or "")
        store.conn.commit()
        return FileLeaseResult(acquired=True, path=norm, lease=lease, reclaimed_stale=reclaimed)
    except Exception:
        store.conn.rollback()
        raise


def renew_file_lease(
    store: KernelStore,
    path: str,
    *,
    holder_core: str,
    holder_pid: int | None = None,
    ttl_seconds: float = 180.0,
    repo_root: Path | None = None,
    now: float | None = None,
) -> bool:
    norm = normalize_lease_path(path, repo_root=repo_root)
    pid = int(holder_pid if holder_pid is not None else os.getpid())
    ts = float(now if now is not None else time.time())
    exp = ts + max(1.0, float(ttl_seconds))
    cur = store.conn.execute(
        "UPDATE file_leases SET expires_at = ? WHERE path = ? AND holder_core = ? AND holder_pid = ? AND expires_at > ?",
        (exp, norm, holder_core, pid, ts),
    )
    store._maybe_commit()
    return cur.rowcount > 0


def release_file_lease(
    store: KernelStore,
    path: str,
    *,
    holder_core: str | None = None,
    holder_pid: int | None = None,
    force: bool = False,
    repo_root: Path | None = None,
) -> bool:
    norm = normalize_lease_path(path, repo_root=repo_root)
    if not norm:
        return False
    if force:
        cur = store.conn.execute("DELETE FROM file_leases WHERE path = ?", (norm,))
    else:
        if holder_core is None and holder_pid is None:
            return False
        clauses = ["path = ?"]
        params: list[object] = [norm]
        if holder_core is not None:
            clauses.append("holder_core = ?")
            params.append(holder_core)
        if holder_pid is not None:
            clauses.append("holder_pid = ?")
            params.append(int(holder_pid))
        cur = store.conn.execute(f"DELETE FROM file_leases WHERE {' AND '.join(clauses)}", params)
    store._maybe_commit()
    return cur.rowcount > 0


def release_holder_leases(
    store: KernelStore,
    *,
    holder_core: str | None = None,
    holder_pid: int | None = None,
    holder_run_id: int | None = None,
) -> int:
    clauses: list[str] = []
    params: list[object] = []
    if holder_core is not None:
        clauses.append("holder_core = ?")
        params.append(holder_core)
    if holder_pid is not None:
        clauses.append("holder_pid = ?")
        params.append(int(holder_pid))
    if holder_run_id is not None:
        clauses.append("holder_run_id = ?")
        params.append(int(holder_run_id))
    if not clauses:
        return 0
    cur = store.conn.execute(f"DELETE FROM file_leases WHERE {' AND '.join(clauses)}", params)
    store._maybe_commit()
    return int(cur.rowcount)


def list_file_leases(
    store: KernelStore,
    *,
    prune_stale: bool = True,
    now: float | None = None,
) -> list[FileLease]:
    ts = float(now if now is not None else time.time())
    try:
        rows = store.conn.execute("SELECT * FROM file_leases ORDER BY acquired_at ASC, path ASC").fetchall()
    except sqlite3.OperationalError:
        return []
    active: list[FileLease] = []
    stale_rows: list[tuple[str, int, float]] = []
    for r in rows:
        lease = row_to_lease(r)
        if lease.expires_at <= ts or not is_pid_alive(lease.holder_pid):
            stale_rows.append((lease.path, lease.holder_pid, lease.expires_at))
        else:
            active.append(lease)
    if prune_stale and stale_rows and not store.read_only:
        store.conn.executemany(
            "DELETE FROM file_leases WHERE path = ? AND holder_pid = ? AND expires_at = ?",
            stale_rows,
        )
        store._maybe_commit()
    return active
