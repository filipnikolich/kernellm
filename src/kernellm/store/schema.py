from __future__ import annotations

import os
import posixpath
from dataclasses import asdict, dataclass
from pathlib import Path

REQUIRED_TABLES = frozenset(
    {
        "runs",
        "events",
        "event_axes",
        "event_edges",
        "run_embeddings",
        "chunk_embeddings",
        "events_fts",
        "file_leases",
    }
)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger_prompt TEXT NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    l1_tokens INTEGER NOT NULL DEFAULT 0,
    l1_verbatim_count INTEGER NOT NULL DEFAULT 0,
    l1_pointer_count INTEGER NOT NULL DEFAULT 0,
    ram_size_at_start INTEGER NOT NULL DEFAULT 0,
    mmu_latency_ms REAL NOT NULL DEFAULT 0.0,
    provider_name TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    tool_name TEXT,
    entities_json TEXT NOT NULL DEFAULT '[]',
    token_count INTEGER NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);

CREATE TABLE IF NOT EXISTS event_axes (
    event_id INTEGER PRIMARY KEY REFERENCES events(id),
    epistemic_kind TEXT NOT NULL,
    epistemic_probs_json TEXT NOT NULL DEFAULT '{}',
    authority TEXT NOT NULL,
    authority_probs_json TEXT NOT NULL DEFAULT '{}',
    scope TEXT NOT NULL,
    scope_probs_json TEXT NOT NULL DEFAULT '{}',
    reconstructibility REAL NOT NULL,
    state_delta REAL NOT NULL,
    in_ram INTEGER NOT NULL DEFAULT 1,
    last_accessed_run INTEGER NOT NULL DEFAULT 0,
    access_count INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_axes_in_ram ON event_axes(in_ram, last_accessed_run);

CREATE TABLE IF NOT EXISTS event_edges (
    src_id INTEGER NOT NULL REFERENCES events(id),
    dst_id INTEGER NOT NULL REFERENCES events(id),
    relation TEXT NOT NULL,
    probability REAL NOT NULL,
    confidence REAL NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (src_id, dst_id, relation)
);

CREATE INDEX IF NOT EXISTS idx_edges_src ON event_edges(src_id);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON event_edges(dst_id);
CREATE INDEX IF NOT EXISTS idx_edges_rel ON event_edges(relation);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content,
    entities_json,
    content='events',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS events_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts(rowid, content, entities_json)
    VALUES (new.id, new.content, new.entities_json);
END;

CREATE TABLE IF NOT EXISTS run_embeddings (
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (run_id, model)
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    event_id INTEGER NOT NULL REFERENCES events(id),
    chunk_idx INTEGER NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (event_id, chunk_idx, model)
);

CREATE INDEX IF NOT EXISTS idx_chunk_emb_model_run ON chunk_embeddings(model, run_id);

CREATE TABLE IF NOT EXISTS file_leases (
    path TEXT PRIMARY KEY,
    holder_core TEXT NOT NULL,
    holder_pid INTEGER NOT NULL,
    holder_run_id INTEGER,
    wave_id TEXT NOT NULL DEFAULT '',
    acquired_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    reason TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_file_leases_expires ON file_leases(expires_at);
CREATE INDEX IF NOT EXISTS idx_file_leases_pid ON file_leases(holder_pid);
"""


def is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def normalize_lease_path(raw: str, repo_root: Path | None = None) -> str:
    cleaned = (raw or "").strip().strip("`'\"(),;:").replace("\\", "/")
    if not cleaned:
        return ""
    if repo_root is not None:
        try:
            p = Path(cleaned)
            if p.is_absolute():
                cleaned = str(p.resolve().relative_to(repo_root.resolve())).replace("\\", "/")
        except Exception:
            pass
    normed = posixpath.normpath(cleaned)
    if normed in (".", ""):
        return ""
    while normed.startswith("./"):
        normed = normed[2:]
    return normed


def sanitize_utf8(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")


@dataclass
class FileLease:
    path: str
    holder_core: str
    holder_pid: int
    holder_run_id: int | None
    wave_id: str
    acquired_at: float
    expires_at: float
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class FileLeaseResult:
    acquired: bool
    path: str
    lease: FileLease | None = None
    conflict: FileLease | None = None
    renewed: bool = False
    reclaimed_stale: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "acquired": self.acquired,
            "path": self.path,
            "lease": self.lease.to_dict() if self.lease else None,
            "conflict": self.conflict.to_dict() if self.conflict else None,
            "renewed": self.renewed,
            "reclaimed_stale": self.reclaimed_stale,
        }
