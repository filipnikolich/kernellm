"""Agent Memory Leaderboard (AML) compliant synchronous HTTP adapter for KerneLLM.

Exposes:
  - `GET /health` and `HEAD /health` -> 200 OK
  - `POST /add` (alias `/v1/memory/add`) -> synchronous commit per `user_id` isolated SQLite WAL DB
  - `POST /search` (alias `/v1/memory/search`) -> locked v0.3 CognitiveMMU verbatim retrieval

Zero LLM-generated memory summaries ($0.00 write-time LLM cost). Pure stdlib `ThreadingHTTPServer`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import __version__
from .decisions.base import DecisionProvider
from .mmu import CognitiveMMU, MMUConfig
from .mmu.hybrid import _validate_embedding_vectors
from .models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, ScopeKind
from .store import KernelStore

_MAX_BODY_BYTES = 50_000_000
_MAX_USER_LOCK_ENTRIES = 1024


def _safe_user_db_path(data_dir: Path, user_id: str) -> Path:
    digest = hashlib.sha256((user_id or "default").encode("utf-8")).hexdigest()[:32]
    return data_dir / f"aml_{digest}.sqlite"


def _parse_timestamp_seconds(raw: Any) -> float | None:
    """Parse epoch seconds, epoch milliseconds, or ISO-8601 strings to UTC epoch seconds."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val):
            return None
        return val / 1000.0 if abs(val) > 1e11 else val
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            num = float(s)
            if math.isfinite(num):
                return num / 1000.0 if abs(num) > 1e11 else num
        except ValueError:
            pass
        try:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _format_ts_header(ts_raw: Any, session_id: str) -> str:
    parts: list[str] = []
    if session_id:
        parts.append(f"Session: {session_id[:48]}")
    sec = _parse_timestamp_seconds(ts_raw)
    if sec is not None:
        try:
            dt = datetime.fromtimestamp(sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            parts.append(f"Date: {dt}")
        except (ValueError, OSError, OverflowError):
            pass
    return f"[{' | '.join(parts)}]" if parts else ""


class AMLMemoryEngine:
    """Thread-safe per-`user_id` KerneLLM memory backend for the AML REST API contract."""

    def __init__(
        self,
        data_dir: str | Path,
        *,
        provider: DecisionProvider,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        embedding_model: str = "openai/text-embedding-3-small",
        mmu_config: MMUConfig | None = None,
    ) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.provider = provider
        self.embed_fn = embed_fn
        self.embedding_model = embedding_model
        self.mmu_config = mmu_config or MMUConfig()
        self._locks_guard = threading.Lock()
        self._user_locks: OrderedDict[str, threading.Lock] = OrderedDict()

    def _lock_for(self, user_id: str) -> threading.Lock:
        with self._locks_guard:
            lk = self._user_locks.get(user_id)
            if lk is not None:
                self._user_locks.move_to_end(user_id)
                return lk
            lk = threading.Lock()
            self._user_locks[user_id] = lk
            if len(self._user_locks) > _MAX_USER_LOCK_ENTRIES:
                for old_uid in list(self._user_locks.keys()):
                    if old_uid == user_id:
                        continue
                    old_lk = self._user_locks[old_uid]
                    if not old_lk.locked():
                        self._user_locks.pop(old_uid, None)
                        if len(self._user_locks) <= _MAX_USER_LOCK_ENTRIES:
                            break
            return lk

    def add(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_id = str(payload.get("request_id") or "")
        user_id = str(payload.get("user_id") or "").strip()
        session_id = str(payload.get("session_id") or "").strip()
        raw_messages = payload.get("messages")
        if not user_id:
            raise ValueError("Missing required field 'user_id'.")
        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("Field 'messages' must be a non-empty list.")

        valid_msgs = [
            m for m in raw_messages if isinstance(m, dict) and str(m.get("content") or "").strip()
        ]
        if not valid_msgs:
            raise ValueError("Field 'messages' must contain at least one non-empty message.")

        first_ts = next((m.get("timestamp") for m in valid_msgs if m.get("timestamp") is not None), None)
        first_user_txt = next(
            (str(m.get("content") or "").strip() for m in valid_msgs if str(m.get("role", "")).lower() == "user"),
            "",
        )
        hdr = _format_ts_header(first_ts, session_id)
        trigger = f"{hdr} {first_user_txt[:220]}".strip() or f"{hdr} aml_add".strip()

        db_path = _safe_user_db_path(self.data_dir, user_id)
        chunks_to_embed: list[tuple[int, int, str]] = []
        run_id = 0

        with self._lock_for(user_id):
            with KernelStore(db_path) as store:
                with store.batch():
                    rec = store.start_run(trigger_prompt=trigger, provider_name="aml_ingest")
                    run_id = rec.run_id
                    created_evs = []
                    for idx, m in enumerate(valid_msgs):
                        raw_txt = str(m.get("content") or "").strip()
                        role = str(m.get("role") or "user").lower()
                        is_user = role == "user"
                        ts_val = m.get("timestamp")
                        ev_hdr = _format_ts_header(ts_val, session_id) if (idx == 0 or ts_val != first_ts) else ""
                        content = f"{ev_hdr} {raw_txt}".strip() if ev_hdr else raw_txt
                        parsed_ts = _parse_timestamp_seconds(ts_val)
                        created_at = parsed_ts if parsed_ts is not None else time.time()
                        ev = store.append_event(
                            run_id,
                            EventKind.USER_MESSAGE if is_user else EventKind.ASSISTANT_TEXT,
                            content,
                            created_at=created_at,
                        )
                        auth = AuthorityKind.USER_EXPLICIT if is_user else AuthorityKind.AGENT_UNCONFIRMED
                        store.save_axes(
                            IntrinsicAxes(
                                event_id=ev.id,
                                epistemic_kind=EpistemicKind.FACT,
                                epistemic_probs={EpistemicKind.FACT.value: 0.5},
                                authority=auth,
                                authority_probs={auth.value: 1.0},
                                scope=ScopeKind.GLOBAL,
                                scope_probs={ScopeKind.GLOBAL.value: 1.0},
                                reconstructibility=0.0,
                                state_delta=0.5,
                                in_ram=False,
                                last_accessed_run=run_id,
                                access_count=1,
                            )
                        )
                        created_evs.append(ev)
                    store.finish_run(run_id)
                if self.embed_fn is not None and created_evs:
                    chunks_to_embed = store.build_deterministic_run_chunks(created_evs, run_header=hdr)

        if self.embed_fn is not None and chunks_to_embed and run_id > 0:
            try:
                vecs = _validate_embedding_vectors(
                    self.embed_fn, [c[2] for c in chunks_to_embed], batch_size=128
                )
                if vecs is not None:
                    with self._lock_for(user_id):
                        with KernelStore(db_path) as store:
                            store.save_chunk_embeddings_batch(
                                [(run_id, eid, cidx, vec) for (eid, cidx, _), vec in zip(chunks_to_embed, vecs)],
                                model=self.embedding_model,
                            )
            except Exception:  # noqa: BLE001
                pass

        return {
            "success": True,
            "request_id": request_id,
            "user_id": user_id,
            "session_id": session_id,
        }

    def search(self, payload: dict[str, Any]) -> dict[str, Any]:
        user_id = str(payload.get("user_id") or "").strip()
        query = str(payload.get("query") or "").strip()
        if not user_id:
            raise ValueError("Missing required field 'user_id'.")
        if not query:
            raise ValueError("Missing required field 'query'.")
        raw_top_k = payload.get("top_k", 12)
        try:
            top_k = max(1, min(100, int(raw_top_k)))
        except (TypeError, ValueError):
            top_k = 12
        options = payload.get("options")
        eff_query = query
        if isinstance(options, list) and options:
            eff_query = query + "\nOptions:\n" + "\n".join(str(o) for o in options[:12])

        db_path = _safe_user_db_path(self.data_dir, user_id)
        if not db_path.exists():
            return {"success": True, "results": [], "memories": []}

        with self._lock_for(user_id):
            with KernelStore(db_path, read_only=True) as store:
                mmu = CognitiveMMU(store, self.provider, config=self.mmu_config)
                top_runs = min(max(6, top_k), 12)
                shortlisted = False
                if self.embed_fn is not None:
                    try:
                        mmu.hybrid_page_directory_shortlist(
                            eff_query,
                            embed_fn=self.embed_fn,
                            embedding_model=self.embedding_model,
                            top_k_runs=top_runs,
                            mutate_ram=False,
                        )
                        shortlisted = True
                    except Exception:  # noqa: BLE001
                        shortlisted = False
                if not shortlisted:
                    mmu.page_directory_shortlist(
                        eff_query,
                        top_k_runs=top_runs,
                        mutate_ram=False,
                    )
                l1 = mmu.assemble_l1(eff_query, mutate_ram=False)

                results: list[dict[str, Any]] = []
                ev_map = {e.id: e for e in store.get_events([en.event_id for en in l1.entries])}
                for entry in l1.entries:
                    ev = ev_map.get(entry.event_id)
                    rel = entry.relevance
                    score = (
                        max(rel.continues_work, rel.constrains_run, rel.directly_referenced)
                        if rel is not None
                        else (0.5 if entry.mode == "VERBATIM" else 0.25)
                    )
                    text = f"{entry.run_header}\n{entry.rendered}".strip() if entry.run_header else entry.rendered
                    results.append(
                        {
                            "content": text,
                            "text": text,
                            "score": round(float(score), 4),
                            "metadata": {
                                "event_id": entry.event_id,
                                "run_id": entry.run_id,
                                "mode": entry.mode,
                                "role": "user" if (ev and ev.kind == EventKind.USER_MESSAGE) else "assistant",
                                "timestamp": int(ev.created_at * 1000) if ev else None,
                            },
                        }
                    )
                results.sort(key=lambda r: (r["metadata"]["mode"] == "VERBATIM", r["score"]), reverse=True)
                trimmed = results[:top_k]
                return {"success": True, "results": trimmed, "memories": trimmed}


def create_aml_http_server(
    engine: AMLMemoryEngine,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    api_key: str | None = None,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to `host:port` serving the AML REST contract."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization") or ""
            x_key = self.headers.get("X-Api-Key") or ""
            cand = ""
            if auth.lower().startswith("bearer "):
                cand = auth[7:].strip()
            elif auth.lower().startswith("token "):
                cand = auth[6:].strip()
            elif x_key:
                cand = x_key.strip()
            return bool(cand) and hmac.compare_digest(cand, api_key)

        def do_HEAD(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in {"", "/health", "/v1/health"}:
                self.send_response(200)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in {"", "/health", "/v1/health"}:
                self._send_json(200, {"status": "ok", "service": "kernellm-aml", "version": __version__})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            if path not in {"/add", "/v1/memory/add", "/search", "/v1/memory/search"}:
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"success": False, "error": "Invalid Content-Length header."})
                return
            if length < 0:
                self._send_json(400, {"success": False, "error": "Invalid Content-Length header."})
                return
            if length > _MAX_BODY_BYTES:
                self._send_json(413, {"success": False, "error": "payload_too_large"})
                return
            try:
                raw = self.rfile.read(length) if length > 0 else b""
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(payload, dict):
                    raise ValueError("JSON body must be an object.")
                resp = engine.add(payload) if path.endswith("/add") else engine.search(payload)
                self._send_json(200, resp)
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(400, {"success": False, "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"success": False, "error": f"{type(exc).__name__}: {exc}"})

    return ThreadingHTTPServer((host, port), _Handler)
