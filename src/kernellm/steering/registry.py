"""Cross-process file-locked active-run registry and JSONL steering audit log."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..store.schema import is_pid_alive
from .models import (
    ActiveRunProfile,
    SteeringVerdict,
    extract_domain_keywords,
    extract_file_paths,
    extract_focus_symbols,
    normalize_path,
)

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

_INMEM_LOCK = threading.Lock()
_INMEM_STATE: dict[str, dict[str, Any]] = {}
_INMEM_LOGS: dict[str, list[dict[str, Any]]] = {}


def steering_registry_path(db_path: str | Path) -> Path | None:
    if not db_path or str(db_path) == ":memory:":
        return None
    p = Path(db_path).expanduser().resolve()
    return p.with_name(p.name + ".steering.json")


def steering_log_path(db_path: str | Path) -> Path | None:
    if not db_path or str(db_path) == ":memory:":
        return None
    p = Path(db_path).expanduser().resolve()
    return p.with_name(p.name + ".steering_log.jsonl")


def _lock_path_for(reg_path: Path) -> Path:
    return reg_path.with_name(reg_path.name + ".lock")


@contextmanager
def locked_registry(db_path: str | Path) -> Iterator[dict[str, Any]]:
    """Atomically read-modify-write the cross-process steering registry (or in-memory fallback)."""
    reg_path = steering_registry_path(db_path)
    if reg_path is None:
        key = str(db_path)
        with _INMEM_LOCK:
            state = _INMEM_STATE.setdefault(key, {"active_runs": {}, "updated_at": time.time()})
            yield state
            state["updated_at"] = time.time()
        return

    reg_path.parent.mkdir(parents=True, exist_ok=True)
    lk_path = _lock_path_for(reg_path)
    with lk_path.open("a+", encoding="utf-8") as lk_fh:
        if fcntl is not None:
            fcntl.flock(lk_fh.fileno(), fcntl.LOCK_EX)
        try:
            state: dict[str, Any] = {"active_runs": {}, "updated_at": time.time()}
            if reg_path.is_file():
                try:
                    loaded = json.loads(reg_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        state = loaded
                        if not isinstance(state.get("active_runs"), dict):
                            state["active_runs"] = {}
                except Exception:  # noqa: BLE001
                    pass
            yield state
            state["updated_at"] = time.time()
            now = time.time()
            active_runs = state.get("active_runs", {})
            for k in list(active_runs.keys()):
                rec = active_runs[k]
                if not isinstance(rec, dict):
                    active_runs.pop(k, None)
                    continue
                st = str(rec.get("status") or "")
                upd = float(rec.get("updated_at") or 0.0)
                if st != "RUNNING" and (now - upd) > 7200:
                    active_runs.pop(k, None)
                elif st == "RUNNING":
                    pid_v = int(rec.get("pid") or 0)
                    if (pid_v > 0 and not is_pid_alive(pid_v)) or (now - upd) > 21600:
                        active_runs.pop(k, None)
            tmp_path = reg_path.with_name(f"{reg_path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            tmp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_path, reg_path)
        finally:
            if fcntl is not None:
                fcntl.flock(lk_fh.fileno(), fcntl.LOCK_UN)


def register_active_run(db_path: str | Path, profile: ActiveRunProfile) -> ActiveRunProfile:
    """Register an active running core/run in the shared steering registry."""
    profile.status = "RUNNING"
    profile.updated_at = time.time()
    with locked_registry(db_path) as state:
        state["active_runs"][str(profile.run_id)] = profile.to_dict()
    return profile


def unregister_active_run(db_path: str | Path, run_id: int, *, status: str = "FINISHED") -> None:
    """Mark a run finished in the steering registry."""
    with locked_registry(db_path) as state:
        rec = state["active_runs"].get(str(run_id))
        if isinstance(rec, dict):
            rec["status"] = status
            rec["updated_at"] = time.time()


def update_active_run_focus(
    db_path: str | Path,
    run_id: int,
    *,
    touched_text: str = "",
    file_paths: list[str] | None = None,
    entities: list[str] | None = None,
    loaded_l1_event_ids: list[int] | None = None,
) -> ActiveRunProfile | None:
    """Dynamically expand a running core's focus profile as it reads/edits files mid-run."""
    with locked_registry(db_path) as state:
        rec = state["active_runs"].get(str(run_id))
        if not isinstance(rec, dict):
            return None
        prof = ActiveRunProfile.from_dict(rec)
        new_paths = list(file_paths or []) + (extract_file_paths(touched_text) if touched_text else [])
        new_ents = list(entities or []) + (extract_focus_symbols(touched_text) if touched_text else [])
        new_kws = extract_domain_keywords(touched_text) if touched_text else []

        for p in new_paths:
            norm = normalize_path(p)
            if norm and norm not in prof.file_paths:
                prof.file_paths.append(norm)
        prof.file_paths = prof.file_paths[-40:]

        for e in new_ents:
            if e and e not in prof.entities:
                prof.entities.append(e)
        prof.entities = prof.entities[-48:]

        for kw in new_kws:
            if kw and kw not in prof.keywords:
                prof.keywords.append(kw)
        prof.keywords = prof.keywords[-64:]

        if loaded_l1_event_ids:
            prof.loaded_l1_event_ids = sorted(set(prof.loaded_l1_event_ids) | set(loaded_l1_event_ids))[-200:]

        prof.updated_at = time.time()
        state["active_runs"][str(run_id)] = prof.to_dict()
        return prof


def _read_registry_snapshot(db_path: str | Path) -> dict[str, Any]:
    reg_path = steering_registry_path(db_path)
    if reg_path is None:
        with _INMEM_LOCK:
            raw = _INMEM_STATE.get(str(db_path))
            return json.loads(json.dumps(raw)) if isinstance(raw, dict) else {"active_runs": {}}
    if not reg_path.is_file():
        return {"active_runs": {}}
    lk_path = _lock_path_for(reg_path)
    try:
        with lk_path.open("a+", encoding="utf-8") as lk_fh:
            if fcntl is not None:
                fcntl.flock(lk_fh.fileno(), fcntl.LOCK_SH)
            try:
                loaded = json.loads(reg_path.read_text(encoding="utf-8"))
                return loaded if isinstance(loaded, dict) else {"active_runs": {}}
            finally:
                if fcntl is not None:
                    fcntl.flock(lk_fh.fileno(), fcntl.LOCK_UN)
    except Exception:  # noqa: BLE001
        return {"active_runs": {}}


def get_active_run_profile(db_path: str | Path, run_id: int) -> ActiveRunProfile | None:
    state = _read_registry_snapshot(db_path)
    rec = state.get("active_runs", {}).get(str(run_id))
    return ActiveRunProfile.from_dict(rec) if isinstance(rec, dict) else None


def list_active_runs(db_path: str | Path, *, running_only: bool = True) -> list[ActiveRunProfile]:
    state = _read_registry_snapshot(db_path)
    out: list[ActiveRunProfile] = []
    now = time.time()
    for rec in state.get("active_runs", {}).values():
        if not isinstance(rec, dict):
            continue
        prof = ActiveRunProfile.from_dict(rec)
        if running_only:
            if prof.status != "RUNNING":
                continue
            if prof.pid > 0 and not is_pid_alive(prof.pid):
                continue
            if (now - prof.updated_at) > 21600:
                continue
        out.append(prof)
    out.sort(key=lambda p: p.run_id, reverse=True)
    return out


def read_steering_log_since(db_path: str | Path, byte_offset: int) -> tuple[list[dict[str, Any]], int]:
    """Read complete newline-terminated JSONL steering verdicts after `byte_offset`."""
    lp = steering_log_path(db_path)
    if lp is None:
        with _INMEM_LOCK:
            buf = _INMEM_LOGS.get(str(db_path), [])
            idx = max(0, min(byte_offset, len(buf)))
            return list(buf[idx:]), len(buf)
    if not lp.is_file():
        return [], 0
    try:
        size = lp.stat().st_size
        off = 0 if size < byte_offset else byte_offset
        if size == off:
            return [], off
        with lp.open("rb") as fh:
            fh.seek(off)
            raw = fh.read(size - off)
        last_nl = raw.rfind(b"\n")
        if last_nl == -1:
            return [], off
        complete = raw[: last_nl + 1]
        out: list[dict[str, Any]] = []
        for line in complete.decode("utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                continue
        return out, off + len(complete)
    except Exception:  # noqa: BLE001
        return [], byte_offset


def get_steering_log_totals(db_path: str | Path) -> tuple[int, int]:
    """Return authoritative `(total_injected, total_filtered)` across the entire steering log."""
    lp = steering_log_path(db_path)
    inj = 0
    flt = 0
    if lp is None:
        with _INMEM_LOCK:
            for item in _INMEM_LOGS.get(str(db_path), []):
                dec = item.get("decision")
                if dec == "INJECT":
                    inj += 1
                elif dec == "FILTER":
                    flt += 1
        return inj, flt
    if not lp.is_file():
        return 0, 0
    try:
        with lp.open("r", encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                if '"decision": "INJECT"' in raw or '"decision":"INJECT"' in raw:
                    inj += 1
                elif '"decision": "FILTER"' in raw or '"decision":"FILTER"' in raw:
                    flt += 1
    except Exception:  # noqa: BLE001
        return 0, 0
    return inj, flt


def append_steering_verdicts(db_path: str | Path, verdicts: list[SteeringVerdict]) -> None:
    """Append auditable INJECT/FILTER verdicts to the sidecar JSONL log (or in-memory list)."""
    if not verdicts:
        return
    lp = steering_log_path(db_path)
    if lp is None:
        with _INMEM_LOCK:
            buf = _INMEM_LOGS.setdefault(str(db_path), [])
            for v in verdicts:
                buf.append(v.to_dict(include_content=False))
        return
    try:
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("a", encoding="utf-8") as fh:
            for v in verdicts:
                fh.write(json.dumps(v.to_dict(include_content=False), ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001
        pass


def load_steering_log(
    db_path: str | Path,
    *,
    limit: int = 80,
    run_id: int | None = None,
) -> list[dict[str, Any]]:
    """Read recent auditable steering verdicts (newest first)."""
    lp = steering_log_path(db_path)
    items: list[dict[str, Any]] = []
    if lp is None:
        with _INMEM_LOCK:
            items = list(_INMEM_LOGS.get(str(db_path), []))
    elif lp.is_file():
        try:
            with lp.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    s = raw.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict):
                            items.append(obj)
                    except json.JSONDecodeError:
                        continue
        except Exception:  # noqa: BLE001
            return []

    if run_id is not None:
        items = [x for x in items if int(x.get("target_run_id") or 0) == run_id]
    items.reverse()
    return items[: max(1, min(500, limit))]
