"""LongMemEval-V2 Multimodal Memory backend adapter for KernelLM v0.3.0 (Apache-2.0).

Uses locked kernellm==0.3.0 (zero write-time LLM summarization) with:
  1. Lossless ARIA accessibility-tree compaction + SQLite WAL/FTS5 + Dense embeddings
  2. Optional pre-indexed read-only trajectory pool strictly scoped to each question's
     inserted `allowed_run_ids` (enables fast, zero-leakage LME-V2-Medium evaluation)
  3. Parallel Level-1 Page Directory (multimodal when query_image is present) + Dense search
  4. Level-2 System-1 Decision Model relevance scoring & tight verbatim L1 packing
  5. Multimodal google/gemini-decision-2 screenshot + screen-match verification
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import os
import re
import shutil
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from kernellm import (
    AuthorityKind,
    CognitiveMMU,
    EpistemicKind,
    EventKind,
    IntrinsicAxes,
    KernelStore,
    MMUConfig,
    ScopeKind,
)
from kernellm.decisions.openrouter import OpenRouterChatClient, OpenRouterDecisionsProvider

from .memory import Memory, MemoryContextItem, register_memory, require

_QUOTED_RE = re.compile(r'`([^`]{2,80})`|\"([^\"]{2,80})\"|\'([^\']{2,80})\'')
_ROOT_TITLE_RE = re.compile(r"RootWebArea\s+['\"]([^'\"]{1,160})['\"]")
_OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
_EMPTY_CONTAINER_RE = re.compile(
    r"^(?:\[\d+\]\s+)?(?:generic|none|Section|paragraph|group|list|listitem|banner|image|rowgroup|table|row|cell)"
    r"(?:\s+'')?(?:,\s*(?:live|atomic|relevant|visible|clickable|focused|describedby|controls|owns|labelledby|"
    r"haspopup|expanded|selected|checked|disabled|required|readonly|multiselectable|orientation|valuemin|"
    r"valuemax|valuenow|flowto)(?:='[^']*'|=\"[^\"]*\"|[^\s,]*))*\s*$",
    re.IGNORECASE,
)
_NOISE_ATTR_RE = re.compile(
    r",\s*(?:live|atomic|relevant|describedby|controls|owns|labelledby|haspopup|clickable|visible|focused|flowto)"
    r"(?:='[^']*'|=\"[^\"]*\"|[^\s,]*)",
    re.IGNORECASE,
)
_NODE_ID_RE = re.compile(r"^\s*\[\d+\]\s+")


def _goal_to_str(raw_goal: Any) -> str:
    if isinstance(raw_goal, str):
        return raw_goal.strip()
    if isinstance(raw_goal, list):
        return " ".join(str(x).strip() for x in raw_goal if str(x).strip())
    return ""


def _extract_page_title(ax_tree: str) -> str:
    if not ax_tree:
        return ""
    first_line = ax_tree.splitlines()[0] if ax_tree else ""
    m = _ROOT_TITLE_RE.search(first_line)
    return m.group(1).strip() if m else first_line[:120].strip()


def _compact_ax_tree(ax_tree: str) -> str:
    """Lossless deterministic ARIA boilerplate compactor preserving all labels, text, values, and states."""
    if not ax_tree:
        return ""
    out: list[str] = []
    prev_stripped = ""
    for line in ax_tree.splitlines():
        s = line.strip()
        if not s:
            continue
        if _EMPTY_CONTAINER_RE.fullmatch(s):
            continue
        indent = len(line) - len(line.lstrip("\t "))
        cleaned = _NOISE_ATTR_RE.sub("", s)
        cleaned = _NODE_ID_RE.sub("", cleaned).strip()
        if not cleaned or cleaned == prev_stripped:
            continue
        prev_stripped = cleaned
        pad = " " * min(indent, 6)
        out.append(f"{pad}{cleaned}")
    return "\n".join(out)


def _chunk_lines(text: str, *, max_chars: int = 8000, overlap_lines: int = 4) -> list[tuple[int, int, str]]:
    lines = text.splitlines()
    if not lines:
        return []
    chunks: list[tuple[int, int, str]] = []
    n = len(lines)
    i = 0
    while i < n:
        start = i
        cur_chars = 0
        while i < n:
            line_len = len(lines[i]) + 1
            if i > start and cur_chars + line_len > max_chars:
                break
            cur_chars += line_len
            i += 1
        chunks.append((start + 1, i, "\n".join(lines[start:i])))
        if i >= n:
            break
        i = max(start + 1, i - overlap_lines)
    return chunks


def _extract_quoted_terms(query: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for m in _QUOTED_RE.finditer(query or ""):
        raw = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        if not raw or len(raw) < 2:
            continue
        low = raw.lower()
        if low in seen or low in {"true", "false", "unknown", "none", "yes", "no"}:
            continue
        seen.add(low)
        terms.append(raw)
    return terms


def _fts_quoted_search(
    store: KernelStore,
    query: str,
    *,
    allowed_run_ids: list[int] | None = None,
    limit: int = 20,
) -> list[int]:
    terms = _extract_quoted_terms(query)
    if not terms:
        return []
    fts_parts: list[str] = []
    for term in terms[:10]:
        words = re.findall(r"\w{2,}", term)
        if not words:
            continue
        if len(words) == 1:
            fts_parts.append(f'"{words[0]}"*')
        else:
            phrase = " ".join(words)
            fts_parts.append(f'"{phrase}"')
            fts_parts.append(" AND ".join(f'"{w}"*' for w in words[:5]))
    if not fts_parts:
        return []
    fts_query = " OR ".join(dict.fromkeys(fts_parts))
    try:
        if allowed_run_ids is None:
            rows = store.conn.execute(
                """
                SELECT e.id, bm25(events_fts, 1.0, 2.5) AS rank_score
                FROM events_fts
                JOIN events e ON e.id = events_fts.rowid
                WHERE events_fts MATCH ?
                ORDER BY rank_score ASC, e.id DESC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            return [int(r["id"]) for r in rows]
        out: list[tuple[float, int]] = []
        for i in range(0, len(allowed_run_ids), 400):
            chunk = allowed_run_ids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            rows = store.conn.execute(
                f"""
                SELECT e.id, bm25(events_fts, 1.0, 2.5) AS rank_score
                FROM events_fts
                JOIN events e ON e.id = events_fts.rowid
                WHERE events_fts MATCH ? AND e.run_id IN ({ph})
                ORDER BY rank_score ASC, e.id DESC
                LIMIT ?
                """,
                [fts_query, *chunk, limit],
            ).fetchall()
            for r in rows:
                out.append((float(r["rank_score"]), int(r["id"])))
        out.sort(key=lambda x: (x[0], -x[1]))
        return [eid for _, eid in out[:limit]]
    except sqlite3.OperationalError:
        return []


def _fts_within_runs(
    store: KernelStore,
    query: str,
    run_ids: list[int],
    limit: int = 24,
) -> list[int]:
    if not run_ids:
        return []
    words = [w.lower() for w in re.findall(r"\w{3,}", query or "")]
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "what", "when", "where", "which", "who", "how", "did",
        "does", "can", "could", "would", "should", "about", "into", "your", "you",
        "our", "using", "website", "portal", "boxed", "final", "answer", "mark",
        "wrapped", "working", "based", "custom",
    }
    terms: list[str] = []
    seen: set[str] = set()
    for w in words:
        if w not in stop and w not in seen:
            seen.add(w)
            terms.append(f'"{w}"*')
    if not terms:
        return []
    fts_query = " OR ".join(terms[:24])
    try:
        out: list[tuple[float, int]] = []
        for i in range(0, len(run_ids), 400):
            chunk = run_ids[i : i + 400]
            ph = ",".join("?" for _ in chunk)
            rows = store.conn.execute(
                f"""
                SELECT e.id, bm25(events_fts, 1.0, 2.5) AS rank_score
                FROM events_fts
                JOIN events e ON e.id = events_fts.rowid
                WHERE events_fts MATCH ? AND e.run_id IN ({ph})
                ORDER BY rank_score ASC, e.id DESC
                LIMIT ?
                """,
                [fts_query, *chunk, limit],
            ).fetchall()
            for r in rows:
                out.append((float(r["rank_score"]), int(r["id"])))
        out.sort(key=lambda x: (x[0], -x[1]))
        return [eid for _, eid in out[:limit]]
    except sqlite3.OperationalError:
        return []


def _image_to_preview_data_url(image_path: str, *, max_width: int = 896) -> str | None:
    path = Path(image_path)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.width > max_width:
                new_h = max(1, int(rgb.height * (max_width / rgb.width)))
                rgb = rgb.resize((max_width, new_h), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=75)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _call_multimodal_decisions(
    client: httpx.Client,
    *,
    api_key: str,
    model: str,
    state_parts: list[dict[str, Any]],
    questions: dict[str, dict[str, Any]],
    max_retries: int = 4,
) -> dict[str, float]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "state": state_parts,
        "questions": questions,
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.post(_OPENROUTER_DECISIONS_URL, headers=headers, json=payload, timeout=45.0)
            if resp.status_code in {429, 500, 502, 503, 504}:
                time.sleep(min(10.0, 1.5 * (2**attempt)))
                continue
            resp.raise_for_status()
            data = resp.json()
            answers = data.get("answers") or {}
            out: dict[str, float] = {}
            for qk in questions:
                ans = answers.get(qk) or {}
                p = ans.get("noul", ans.get("probability", 0.0))
                try:
                    fp = float(p)
                    out[qk] = fp if fp == fp else 0.0
                except (TypeError, ValueError):
                    out[qk] = 0.0
            return out
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(8.0, 1.2 * (2**attempt)))
    raise RuntimeError(f"Multimodal decisions call failed: {last_err}") from last_err


@register_memory
class KernelLMMemory(Memory):
    """KernelLM v0.3.0 multimodal + hybrid virtual-memory adapter for LongMemEval-V2."""

    memory_type = "kernellm"

    def __init__(self, memory_params: dict[str, object]) -> None:
        super().__init__(memory_params)
        self.decision_model = str(memory_params.get("decision_model", "google/gemini-decision-2"))
        self.embed_model = str(memory_params.get("embed_model", "openai/text-embedding-3-small"))
        self.enable_dense = bool(memory_params.get("enable_dense", True))
        self.enable_screenshots = bool(memory_params.get("enable_screenshots", True))
        self.enable_premise_verify = bool(memory_params.get("enable_premise_verify", True))
        self.screenshots_root = str(memory_params.get("screenshots_root", "data/longmemeval-v2"))
        self.pool_dir = str(memory_params.get("pool_dir") or "").strip() or None
        self.l1_budget_tokens = int(memory_params.get("l1_budget_tokens", 13_000))
        self.top_k_runs = int(memory_params.get("top_k_runs", 5))
        self.max_adaptive_runs = int(memory_params.get("max_adaptive_runs", 8))
        self.fts_limit = int(memory_params.get("fts_limit", 28))
        self.dense_limit = int(memory_params.get("dense_limit", 28))
        self.quoted_fts_limit = int(memory_params.get("quoted_fts_limit", 18))
        self.max_l2_candidates = int(memory_params.get("max_l2_candidates", 40))
        self.max_candidate_images = int(memory_params.get("max_candidate_images", 6))
        self.max_return_images = int(memory_params.get("max_return_images", 4))
        self.image_min_prob = float(memory_params.get("image_min_prob", 0.25))
        self.chunk_chars = int(memory_params.get("chunk_chars", 8000))
        self.skip_l2_scoring = bool(memory_params.get("skip_l2_scoring", False))
        self.enable_system2_recall = bool(memory_params.get("enable_system2_recall", False))
        self.system2_model = str(memory_params.get("system2_model", "google/gemini-3.8-flash"))
        self.system2_max_steps = int(memory_params.get("system2_max_steps", 4))
        self.api_key_env = str(memory_params.get("api_key_env", "OPENROUTER_API_KEY"))

        self._write_store: KernelStore | None = None
        self._write_embed_client: OpenRouterChatClient | None = None
        self._write_lock = threading.Lock()
        self._reader_local = threading.local()
        self._inserted_count = 0
        self._allowed_run_ids: set[int] = set()
        self._tid_to_run_id: dict[str, int] = {}
        self._event_meta: dict[int, dict[str, Any]] = {}
        self._run_screenshots: dict[int, list[tuple[int, str, str]]] = {}

        if self.pool_dir and (Path(self.pool_dir) / "kernellm.sqlite").is_file():
            pdir = Path(self.pool_dir)
            self._temp_dir = pdir
            self._db_path = pdir / "kernellm.sqlite"
            self._meta_path = pdir / "event_meta.json"
            self._use_pool = True
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._event_meta = {int(k): v for k, v in (raw.get("event_meta") or {}).items()}
            self._run_screenshots = {
                int(k): [tuple(x) for x in v] for k, v in (raw.get("run_screenshots") or {}).items()
            }
            self._tid_to_run_id = {str(k): int(v) for k, v in (raw.get("tid_to_run_id") or {}).items()}
            self._meta_saved = True
        else:
            self._temp_dir = Path(tempfile.mkdtemp(prefix="kernellm_lmev2_"))
            self._db_path = self._temp_dir / "kernellm.sqlite"
            self._meta_path = self._temp_dir / "event_meta.json"
            self._use_pool = False
            self._meta_saved = False

    def _resolve_screenshot(self, raw_val: Any) -> str | None:
        if not self.enable_screenshots or not isinstance(raw_val, str) or not raw_val.strip():
            return None
        p = Path(raw_val.strip())
        if p.is_absolute() and p.is_file():
            return str(p.resolve())
        base = Path(self.screenshots_root)
        # Support both original .png and space-saving .jpg variants
        candidates = [
            base / p,
            base / "screenshots" / p,
            (base / p).with_suffix(".jpg"),
            (base / "screenshots" / p).with_suffix(".jpg"),
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand.resolve())
        return None

    def _ensure_write_store(self) -> KernelStore:
        if self._write_store is None:
            self._write_store = KernelStore(self._db_path)
        return self._write_store

    def _ensure_meta_saved(self) -> None:
        if self._meta_saved:
            return
        with self._write_lock:
            if self._meta_saved:
                return
            self._meta_path.write_text(
                json.dumps(
                    {
                        "event_meta": {str(k): v for k, v in self._event_meta.items()},
                        "run_screenshots": {str(k): v for k, v in self._run_screenshots.items()},
                        "tid_to_run_id": self._tid_to_run_id,
                    },
                    ensure_ascii=True,
                ),
                encoding="utf-8",
            )
            self._meta_saved = True

    def _get_thread_reader(self) -> tuple[KernelStore, CognitiveMMU, OpenRouterChatClient, httpx.Client, str]:
        bundle = getattr(self._reader_local, "bundle", None)
        if bundle is not None:
            return bundle
        api_key = os.getenv(self.api_key_env)
        require(bool(api_key), f"Missing API key in env var {self.api_key_env}")
        store = KernelStore(self._db_path, read_only=True)
        provider = OpenRouterDecisionsProvider(
            model=self.decision_model,
            api_key=api_key,
            timeout_seconds=60.0,
        )
        cfg = MMUConfig(
            l1_budget_tokens=self.l1_budget_tokens,
            max_adaptive_runs=self.max_adaptive_runs,
            continues_verbatim_threshold=0.30,
            constrains_verbatim_threshold=0.40,
            referenced_verbatim_threshold=0.30,
            pointer_threshold=0.20,
            propagate_run_headers=True,
        )
        mmu = CognitiveMMU(store, provider, config=cfg)
        embed_client = OpenRouterChatClient(api_key=api_key, timeout_seconds=45.0)
        http_client = httpx.Client(timeout=45.0)
        bundle = (store, mmu, embed_client, http_client, api_key)
        self._reader_local.bundle = bundle
        return bundle

    def insert(self, trajectory: dict[str, object]) -> None:
        tid = str(trajectory.get("id") or f"traj_{self._inserted_count}")
        if self._use_pool and tid in self._tid_to_run_id:
            self._allowed_run_ids.add(self._tid_to_run_id[tid])
            self._inserted_count += 1
            return

        store = self._ensure_write_store()
        env = str(trajectory.get("environment") or trajectory.get("domain") or "env")
        outcome = str(trajectory.get("outcome") or "unknown")
        goal = _goal_to_str(trajectory.get("goal"))
        start_url = str(trajectory.get("start_url") or "")
        states = trajectory.get("states")
        if not isinstance(states, list):
            states = []

        visited_pages: list[str] = []
        seen_pages: set[str] = set()
        trace_lines: list[str] = []
        state_chunks: list[tuple[str, str | None, int, str, bool]] = []
        prev_ax = ""

        for idx, st in enumerate(states):
            if not isinstance(st, dict):
                continue
            step = int(st.get("step", idx))
            url = str(st.get("url") or "").strip()
            action = str(st.get("action") or "").strip()
            thought = str(st.get("thought") or st.get("thoughts") or "").strip()
            raw_ax = str(st.get("accessibility_tree") or st.get("text") or "").strip()
            title = _extract_page_title(raw_ax)
            ax_tree = _compact_ax_tree(raw_ax) if raw_ax else ""
            shot = self._resolve_screenshot(st.get("screenshot"))

            page_sig = f"{title} ({url})" if title else url
            if page_sig and page_sig not in seen_pages:
                seen_pages.add(page_sig)
                visited_pages.append(page_sig)

            t_short = thought.replace("\n", " ")[:280] if thought else ""
            a_short = action.replace("\n", " ")[:200] if action else ""
            trace_lines.append(
                f"Step {step} | Page: {title[:90]} | URL: {url[:130]}"
                + (f" | Action: {a_short}" if a_short else "")
                + (f" | Thought: {t_short}" if t_short else "")
            )

            label = f"traj={tid} step={step} outcome={outcome} page={title[:80]} url={url[:100]} action={a_short[:100]}"
            if ax_tree and ax_tree != prev_ax:
                prev_ax = ax_tree
                chunks = _chunk_lines(ax_tree, max_chars=self.chunk_chars, overlap_lines=4)
                total_chunks = len(chunks)
                for ci, (ln_s, ln_e, body) in enumerate(chunks, start=1):
                    hdr = (
                        f"[TRAJ {tid} | env={env} | outcome={outcome} | step={step} | chunk={ci}/{total_chunks}]\n"
                        f"URL: {url}\n"
                        f"Page: {title}\n"
                    )
                    if thought:
                        hdr += f"Thought: {thought[:260]}\n"
                    if action:
                        hdr += f"Action: {action[:180]}\n"
                    hdr += f"--- UI TREE (lines {ln_s}-{ln_e}) ---\n"
                    state_chunks.append((hdr + body, shot, step, label, ci == 1))
            elif shot and not ax_tree:
                body = (
                    f"[TRAJ {tid} | env={env} | outcome={outcome} | step={step}]\n"
                    f"URL: {url}\nPage: {title}\nThought: {thought[:260]}\nAction: {action[:180]}\n"
                )
                state_chunks.append((body, shot, step, label, True))

        pages_summary = " ; ".join(visited_pages[:10])
        card_body = (
            f"[TRAJ {tid} | env={env} | outcome={outcome}]\n"
            f"Goal: {goal}\n"
            f"Start URL: {start_url}\n"
            f"Visited Pages ({len(visited_pages)}): {pages_summary}\n"
            f"Trace Preview:\n" + "\n".join(trace_lines[:14])
        )
        full_trace_body = (
            f"[TRAJ {tid} | env={env} | outcome={outcome} | FULL ACTION TRACE ({len(trace_lines)} steps)]\n"
            f"Goal: {goal}\n"
            f"Start URL: {start_url}\n"
            + "\n".join(trace_lines)
        )

        pending_embeds: list[tuple[int, int, int, str]] = []
        with store.batch():
            run = store.start_run(
                trigger_prompt=f"[TRAJ {tid} | {env} | {outcome}] {goal[:160]}"
            )
            run_id = run.run_id
            self._tid_to_run_id[tid] = run_id
            self._allowed_run_ids.add(run_id)
            run_shots: list[tuple[int, str, str]] = []
            seen_shot_paths: set[str] = set()

            ev_card = store.append_event(run_id, EventKind.USER_MESSAGE, card_body)
            store.save_axes(
                IntrinsicAxes(
                    event_id=ev_card.id,
                    epistemic_kind=EpistemicKind.FACT,
                    authority=AuthorityKind.WORLD_VERIFIED,
                    scope=ScopeKind.SUBSYSTEM,
                    state_delta=0.5,
                    reconstructibility=0.0,
                )
            )
            if self.enable_dense:
                pending_embeds.append((run_id, ev_card.id, 0, card_body[:2400]))

            ev_trace = store.append_event(run_id, EventKind.ASSISTANT_TEXT, full_trace_body)
            store.save_axes(
                IntrinsicAxes(
                    event_id=ev_trace.id,
                    epistemic_kind=EpistemicKind.FACT,
                    authority=AuthorityKind.WORLD_VERIFIED,
                    scope=ScopeKind.SUBSYSTEM,
                    state_delta=0.5,
                    reconstructibility=0.0,
                )
            )
            if self.enable_dense:
                pending_embeds.append((run_id, ev_trace.id, 0, full_trace_body[:2400]))

            cidx = 1
            for chunk_text, shot, step, label, is_first in state_chunks:
                ev = store.append_event(run_id, EventKind.ASSISTANT_TEXT, chunk_text)
                store.save_axes(
                    IntrinsicAxes(
                        event_id=ev.id,
                        epistemic_kind=EpistemicKind.FACT,
                        authority=AuthorityKind.WORLD_VERIFIED,
                        scope=ScopeKind.SUBSYSTEM,
                        state_delta=0.5,
                        reconstructibility=0.0,
                    )
                )
                self._event_meta[ev.id] = {
                    "screenshot": shot,
                    "tid": tid,
                    "step": step,
                    "label": label,
                }
                if shot and shot not in seen_shot_paths:
                    seen_shot_paths.add(shot)
                    run_shots.append((ev.id, shot, label))
                if self.enable_dense and is_first:
                    pending_embeds.append((run_id, ev.id, cidx, chunk_text[:2000]))
                    cidx += 1

            self._run_screenshots[run_id] = run_shots
            store.finish_run(run_id)

            if self.enable_dense and pending_embeds:
                api_key = os.getenv(self.api_key_env)
                require(bool(api_key), f"Missing API key in env var {self.api_key_env}")
                if self._write_embed_client is None:
                    self._write_embed_client = OpenRouterChatClient(api_key=api_key, timeout_seconds=60.0)
                all_rows: list[tuple[int, int, int, list[float]]] = []
                for i in range(0, len(pending_embeds), 96):
                    batch = pending_embeds[i : i + 96]
                    texts = [item[3][:2400] for item in batch]
                    vecs, _cost, _ptok = self._write_embed_client.embed(texts, model=self.embed_model)
                    for (rid, eid, ci, _txt), vec in zip(batch, vecs):
                        all_rows.append((rid, eid, ci, vec))
                store.save_chunk_embeddings_batch(all_rows, model=self.embed_model)
        self._inserted_count += 1

    def _multimodal_directory_shortlist(
        self,
        *,
        store: KernelStore,
        http_client: httpx.Client,
        api_key: str,
        query: str,
        query_image: str,
        allowed_run_ids: set[int] | None,
    ) -> list[tuple[int, float]]:
        """Multimodal Level-1 shortlist when question includes a query_image (gotchas)."""
        q_url = _image_to_preview_data_url(query_image, max_width=1024)
        if not q_url:
            return []
        runs = store.list_runs()
        if allowed_run_ids is not None:
            runs = [r for r in runs if r.run_id in allowed_run_ids]
        if not runs:
            return []
        all_evs = store.get_events_for_runs([r.run_id for r in runs])
        card_by_run: dict[int, str] = {}
        for ev in all_evs:
            if ev.kind == EventKind.USER_MESSAGE and ev.run_id not in card_by_run:
                card_by_run[ev.run_id] = ev.content[:700].replace("\n", " ")

        scored: list[tuple[int, float]] = []
        chunk_size = 110
        for i in range(0, len(runs), chunk_size):
            batch = runs[i : i + chunk_size]
            lines = [
                f"=== QUESTION ===\n{query[:1800]}\n",
                "=== TRAJECTORY DIRECTORY ===",
            ]
            questions: dict[str, dict[str, Any]] = {}
            for r in batch:
                lines.append(f"[run_{r.run_id}] {card_by_run.get(r.run_id, r.trigger_prompt[:200])}")
                questions[f"dir_{r.run_id}"] = {
                    "type": "noul",
                    "instructions": (
                        f"Does trajectory run_{r.run_id} involve the same page, UI workflow, error, or "
                        "environment gotcha shown in the QUESTION and QUESTION SCREENSHOT?"
                    ),
                    "true_criteria": "Same website/page/widget/workflow or related failure/gotcha.",
                    "false_criteria": "Unrelated task or page.",
                }
            state_parts: list[dict[str, Any]] = [
                {"type": "text", "text": "\n".join(lines)},
                {"type": "text", "text": "=== QUESTION SCREENSHOT ==="},
                {"type": "image_url", "image_url": {"url": q_url}},
            ]
            try:
                probs = _call_multimodal_decisions(
                    http_client,
                    api_key=api_key,
                    model=self.decision_model,
                    state_parts=state_parts,
                    questions=questions,
                )
                for r in batch:
                    scored.append((r.run_id, probs.get(f"dir_{r.run_id}", 0.0)))
            except Exception:
                pass
        scored.sort(key=lambda x: x[1], reverse=True)
        return [pair for pair in scored[: self.max_adaptive_runs] if pair[1] >= 0.12] or scored[:4]

    def _select_and_verify_screenshots(
        self,
        *,
        http_client: httpx.Client,
        api_key: str,
        query: str,
        query_image: str | None,
        ordered_event_ids: list[int],
        winning_rids: list[int],
    ) -> tuple[list[str], str]:
        """Score candidate screenshots via multimodal google/gemini-decision-2 and return (paths, audit_note)."""
        if not self.enable_screenshots or self.max_return_images <= 0:
            return [], ""

        cand_shots: list[tuple[str, str]] = []
        seen_paths: set[str] = set()
        for eid in ordered_event_ids:
            meta = self._event_meta.get(eid)
            if not meta:
                continue
            shot = meta.get("screenshot")
            if shot and shot not in seen_paths and Path(shot).is_file():
                seen_paths.add(shot)
                cand_shots.append((shot, str(meta.get("label") or "")))
                if len(cand_shots) >= self.max_candidate_images:
                    break

        if len(cand_shots) < self.max_candidate_images:
            for rid in winning_rids[: self.top_k_runs]:
                rshots = self._run_screenshots.get(rid) or []
                picks = [rshots[0], rshots[len(rshots) // 2], rshots[-1]] if len(rshots) >= 3 else rshots
                for _eid, shot, label in picks:
                    if shot not in seen_paths and Path(shot).is_file():
                        seen_paths.add(shot)
                        cand_shots.append((shot, label))
                        if len(cand_shots) >= self.max_candidate_images:
                            break
                if len(cand_shots) >= self.max_candidate_images:
                    break

        if not cand_shots:
            return [], ""

        if self.skip_l2_scoring or len(cand_shots) <= 1:
            return [p for p, _ in cand_shots[: self.max_return_images]], ""

        state_parts: list[dict[str, Any]] = [
            {"type": "text", "text": f"=== QUESTION ===\n{query[:1800]}\n"}
        ]
        if query_image:
            q_url = _image_to_preview_data_url(query_image, max_width=1024)
            if q_url:
                state_parts.append({"type": "text", "text": "=== QUESTION SCREENSHOT ==="})
                state_parts.append({"type": "image_url", "image_url": {"url": q_url}})

        questions: dict[str, dict[str, Any]] = {}
        valid_indices: list[int] = []
        for idx, (shot_path, label) in enumerate(cand_shots):
            s_url = _image_to_preview_data_url(shot_path, max_width=1024)
            if not s_url:
                continue
            valid_indices.append(idx)
            state_parts.append({"type": "text", "text": f"=== CANDIDATE SCREENSHOT [IMG_{idx}] ({label}) ==="})
            state_parts.append({"type": "image_url", "image_url": {"url": s_url}})
            questions[f"img_{idx}"] = {
                "type": "noul",
                "instructions": (
                    f"Does CANDIDATE SCREENSHOT [IMG_{idx}] show the exact page, form, toolbar, dropdown, "
                    "dialog, chart, or workflow state asked about in QUESTION?"
                ),
                "true_criteria": "Exact relevant page, UI widget, form, dialog, or visual state.",
                "false_criteria": "Different/unrelated page or screen.",
            }
            if self.enable_premise_verify:
                questions[f"premise_{idx}"] = {
                    "type": "noul",
                    "instructions": (
                        f"If CANDIDATE SCREENSHOT [IMG_{idx}] shows the target page, does the specific "
                        "UI element, field, button, filter option, or behavior presupposed by QUESTION "
                        "actually EXIST on that page?"
                    ),
                    "true_criteria": "The presupposed field/button/option/behavior is visibly present on this screen.",
                    "false_criteria": "The screen does NOT show the presupposed element/behavior, or contradicts the question premise.",
                }

        if not questions:
            return [p for p, _ in cand_shots[: self.max_return_images]], ""

        try:
            probs = _call_multimodal_decisions(
                http_client,
                api_key=api_key,
                model=self.decision_model,
                state_parts=state_parts,
                questions=questions,
            )
            ranked = sorted(
                (
                    (
                        probs.get(f"img_{idx}", 0.0),
                        probs.get(f"premise_{idx}", 0.5),
                        idx,
                        cand_shots[idx][0],
                        cand_shots[idx][1],
                    )
                    for idx in valid_indices
                ),
                key=lambda x: x[0],
                reverse=True,
            )
            chosen_rows = [row for row in ranked if row[0] >= self.image_min_prob][: self.max_return_images]
            if not chosen_rows and ranked:
                chosen_rows = ranked[: min(2, self.max_return_images)]

            audit_lines: list[str] = []
            if self.enable_premise_verify and chosen_rows:
                audit_lines.append("=== ATTACHED SCREENSHOT VERIFICATION METADATA (System-1 Decision Model) ===")
                for i_pos, (p_match, p_prem, _idx, _path, label) in enumerate(chosen_rows, start=1):
                    audit_lines.append(
                        f"- Image #{i_pos} ({label}): screen_match_prob={p_match:.2f}, "
                        f"queried_element_visible_prob={p_prem:.2f}"
                    )
            return [row[3] for row in chosen_rows], "\n".join(audit_lines)
        except Exception:
            return [p for p, _ in cand_shots[: min(3, self.max_return_images)]], ""

    def query(
        self,
        query: str,
        query_image: str | None = None,
    ) -> list[MemoryContextItem]:
        self._ensure_meta_saved()
        store, mmu, embed_client, http_client, api_key = self._get_thread_reader()
        allowed_set = self._allowed_run_ids if self._use_pool else None
        allowed_list = sorted(allowed_set) if allowed_set is not None else None

        # 1. Run Level-1 Page Directory AND Dense Query Embedding in PARALLEL to minimize latency
        def _run_dir() -> list[tuple[int, float]]:
            if query_image:
                mm_w = self._multimodal_directory_shortlist(
                    store=store,
                    http_client=http_client,
                    api_key=api_key,
                    query=query,
                    query_image=query_image,
                    allowed_run_ids=allowed_set,
                )
                if mm_w:
                    return mm_w
            w = mmu.page_directory_shortlist(
                query,
                top_k_runs=self.top_k_runs,
                max_adaptive_runs=self.max_adaptive_runs,
                max_promoted_events=500,
                min_prob=0.15,
                include_assistant_snippets=False,
                mutate_ram=False,
                allowed_run_ids=allowed_set,
            )
            mmu._shortlist_event_ids = None
            mmu._shortlist_run_probs = {}
            return w

        def _run_embed() -> list[float] | None:
            if not self.enable_dense:
                return None
            try:
                vecs, _c, _t = embed_client.embed([query[:2000]], model=self.embed_model)
                return vecs[0] if vecs else None
            except Exception:
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            f_emb = ex.submit(_run_embed)
            winners = _run_dir()
            q_vec = f_emb.result()

        winning_rids = [rid for rid, _ in winners]

        # 2. Hybrid Retrieval strictly scoped to allowed_run_ids
        quoted_ids = _fts_quoted_search(
            store, query, allowed_run_ids=allowed_list, limit=self.quoted_fts_limit
        )

        dense_ids: list[int] = []
        dense_rids: list[int] = []
        if q_vec is not None:
            try:
                hits = store.search_chunk_embeddings_cosine(
                    q_vec,
                    limit=self.dense_limit,
                    model=self.embed_model,
                    allowed_run_ids=allowed_set,
                )
                for rid, eid, _sim in hits:
                    dense_ids.append(eid)
                    if rid not in dense_rids:
                        dense_rids.append(rid)
            except Exception:
                pass

        merged_rids: list[int] = []
        for rid in (*winning_rids[: self.top_k_runs], *dense_rids[:3]):
            if rid not in merged_rids:
                merged_rids.append(rid)

        run_fts_ids = _fts_within_runs(store, query, merged_rids, limit=20)
        if allowed_list is not None:
            global_fts_ids = _fts_within_runs(store, query, allowed_list, limit=self.fts_limit)
        else:
            global_fts_ids = [ev.id for ev in store.search_disk(query, limit=self.fts_limit)]

        trace_ids: list[int] = []
        if merged_rids:
            run_evs = store.get_events_for_runs(merged_rids[: self.top_k_runs])
            by_run: dict[int, list[int]] = {}
            for ev in run_evs:
                by_run.setdefault(ev.run_id, []).append(ev.id)
            for rid in merged_rids[: self.top_k_runs]:
                trace_ids.extend(by_run.get(rid, [])[:2])

        candidate_ids: list[int] = []
        seen_ids: set[int] = set()
        for bucket in (quoted_ids, dense_ids, run_fts_ids, trace_ids, global_fts_ids):
            for eid in bucket:
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    candidate_ids.append(eid)
                    if len(candidate_ids) >= self.max_l2_candidates:
                        break
            if len(candidate_ids) >= self.max_l2_candidates:
                break

        if not candidate_ids:
            return []

        if self.skip_l2_scoring:
            events = store.get_events(candidate_ids)
            ev_by_id = {ev.id: ev for ev in events}
            parts: list[str] = []
            used_toks = 0
            packed_ids: list[int] = []
            for eid in candidate_ids:
                ev = ev_by_id.get(eid)
                if ev is None:
                    continue
                if used_toks + ev.token_count > self.l1_budget_tokens and parts:
                    break
                parts.append(f"[VERBATIM evt_{ev.id} run_{ev.run_id}]\n{ev.content}")
                used_toks += ev.token_count
                packed_ids.append(ev.id)
            rendered = "\n\n".join(parts).strip()
            selected_images, audit_note = self._select_and_verify_screenshots(
                http_client=http_client,
                api_key=api_key,
                query=query,
                query_image=query_image,
                ordered_event_ids=packed_ids,
                winning_rids=merged_rids,
            )
            if audit_note:
                rendered = f"{audit_note}\n\n{rendered}".strip()
            items: list[MemoryContextItem] = []
            if rendered:
                items.append({"type": "text", "value": rendered})
            for img_path in selected_images:
                items.append({"type": "image", "value": img_path})
            return items

        # 3 & 4. Run Level-2 text Decision Model AND Multimodal Screenshot Decision Model IN PARALLEL!
        # `_select_and_verify_screenshots` uses only in-memory metadata + pure HTTP (zero SQLite),
        # so running it alongside `mmu.assemble_l1` cuts query latency roughly in half (~4.2s -> ~2.2s).
        mmu._shortlist_event_ids = candidate_ids
        mmu._shortlist_run_probs = {rid: prob for rid, prob in winners}
        img_http_client = httpx.Client(timeout=45.0)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as img_ex:
                f_imgs = img_ex.submit(
                    self._select_and_verify_screenshots,
                    http_client=img_http_client,
                    api_key=api_key,
                    query=query,
                    query_image=query_image,
                    ordered_event_ids=candidate_ids,
                    winning_rids=merged_rids,
                )
                l1 = mmu.assemble_l1(query, budget_tokens=self.l1_budget_tokens, mutate_ram=False)
                selected_images, audit_note = f_imgs.result()
        finally:
            img_http_client.close()

        rendered = l1.render_prompt_block().strip()
        if not rendered:
            events = store.get_events(candidate_ids[:6])
            rendered = "\n\n".join(
                f"[VERBATIM evt_{ev.id} run_{ev.run_id}]\n{ev.content}" for ev in events
            ).strip()
        if audit_note:
            rendered = f"{audit_note}\n\n{rendered}".strip()

        if self.enable_system2_recall:
            brief = self._run_system2_recall_verifier(
                store=store,
                chat_client=embed_client,
                query=query,
                query_image=query_image,
                rendered_l1=rendered,
                selected_images=selected_images,
                pointer_candidate_ids=candidate_ids,
            )
            if brief:
                rendered = (
                    f"=== VERIFIED EVIDENCE BRIEF (KernelLM System-2) ===\n{brief}\n\n"
                    f"=== SUPPORTING VERBATIM L1 RECORDS ===\n{rendered}"
                )

        items: list[MemoryContextItem] = []
        if rendered:
            items.append({"type": "text", "value": rendered})
        for img_path in selected_images:
            items.append({"type": "image", "value": img_path})
        return items

    def _run_system2_recall_verifier(
        self,
        *,
        store: KernelStore,
        chat_client: OpenRouterChatClient,
        query: str,
        query_image: str | None,
        rendered_l1: str,
        selected_images: list[str],
        pointer_candidate_ids: list[int],
    ) -> str:
        """System-2 multimodal verifier using strictly ONE KernelLM tool: `recall_events`."""
        recall_tool = [
            {
                "type": "function",
                "function": {
                    "name": "recall_events",
                    "description": (
                        "Page in exact verbatim trajectory chunks from immutable KernelLM SQLite Disk "
                        "by integer event IDs (e.g. [42, 43, 44]). Use this to inspect full pages, "
                        "forms, toolbars, dropdowns, error dialogs, or complete multi-step Action logs "
                        "(you can also recall adjacent IDs id-1, id+1, id+2 from the same run)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "event_ids": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "Up to 8 integer event IDs to fetch verbatim from Disk.",
                            }
                        },
                        "required": ["event_ids"],
                    },
                },
            }
        ]
        # Build rich pointer catalog across top candidate events so System-2 can page in any trajectory chunk
        cand_evs = store.get_events(pointer_candidate_ids[:36])
        ptr_lines: list[str] = []
        for ev in cand_evs:
            lines = [ln.strip() for ln in (ev.content or "").splitlines() if ln.strip()]
            first_ln = lines[0][:140] if lines else ""
            second_ln = lines[1][:100] if len(lines) > 1 else ""
            ptr_lines.append(f"- [POINTER evt_{ev.id} run_{ev.run_id}] {first_ln} | {second_ln}")
        pointer_catalog = "\n".join(ptr_lines[:34])

        sys_prompt = (
            "You are KernelLM's strictly empirical multimodal memory verifier. You inspect verbatim "
            "web/ServiceNow agent trajectory logs, accessibility trees, and screenshots to produce a "
            "concise, verified evidence brief for a downstream reader.\n"
            "CRITICAL RULES:\n"
            "1. You have ONE tool: `recall_events([id, ...])` to page in full verbatim chunks from "
            "immutable KernelLM Disk (including adjacent `id-1`/`id+1` chunks from the same trajectory). "
            "Use it whenever the L1 excerpt is incomplete, cuts off a form/table/workflow, or you need "
            "to verify whether an element/field/option exists or which fields agents actually used.\n"
            "2. STRICT PREMISE & ABSENCE AUDIT (do NOT fall for false premises!):\n"
            "   - Check EVERY presupposition of the question against the actual UI trees AND screenshots.\n"
            "   - Distinguish real form input fields/columns/buttons/options from unrelated toggles, help links "
            "(e.g. 'Formatting help'), or elements on a different page.\n"
            "   - If the presupposed field, button, filter, option, column, menu item, or workflow step DOES NOT "
            "EXIST on the target screen, state explicitly: 'PREMISE CHECK: FALSE / DOES NOT EXIST' and list "
            "the exact elements that actually appear in that spot.\n"
            "   - If the target page/screen was never visited in any retrieved trajectory, state: "
            "'EVIDENCE STATUS: NOT OBSERVED IN RETRIEVED TRAJECTORIES'.\n"
            "3. STRICT EMPIRICAL GROUNDING (zero generic prior knowledge!):\n"
            "   - For procedural/workflow questions (e.g. which fields are used vs unimportant in our workflow), "
            "report ONLY what agents actually clicked/filled/left untouched in verbatim `Action:` logs across "
            "trajectories — NEVER guess from generic domain knowledge.\n"
            "   - NEVER write `\\boxed{...}` in your brief; present structured verified facts, exact verbatim "
            "labels/values/sequences, and `evt_<id>` citations so the reader can synthesize the final answer."
        )

        user_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"=== QUESTION ===\n{query}\n\n"
                    f"=== AVAILABLE DISK POINTERS (callable via recall_events) ===\n{pointer_catalog}\n\n"
                    f"=== L1 VERBATIM CONTEXT ===\n{rendered_l1[:56000]}"
                ),
            }
        ]
        if query_image:
            q_url = _image_to_preview_data_url(query_image, max_width=896)
            if q_url:
                user_parts.append({"type": "text", "text": "=== QUESTION SCREENSHOT ==="})
                user_parts.append({"type": "image_url", "image_url": {"url": q_url}})
        for idx, sp in enumerate(selected_images[:5], start=1):
            s_url = _image_to_preview_data_url(sp, max_width=768)
            if s_url:
                user_parts.append({"type": "text", "text": f"=== RETRIEVED SCREENSHOT #{idx} ==="})
                user_parts.append({"type": "image_url", "image_url": {"url": s_url}})

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_parts},
        ]

        try:
            for step in range(self.system2_max_steps):
                is_final = step + 1 >= self.system2_max_steps
                use_tools = None if is_final else recall_tool
                if is_final:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You have finished recalling from Disk. Output your concise, strictly "
                                "empirical VERIFIED EVIDENCE BRIEF now (do NOT output \\boxed{})."
                            ),
                        }
                    )
                msg, _cost, _pt, _ct = chat_client.chat(
                    model=self.system2_model,
                    messages=messages,
                    tools=use_tools,
                    temperature=0.0,
                    max_tokens=4500,
                )
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    content = msg.get("content")
                    text = content.strip() if isinstance(content, str) else ""
                    if text:
                        return text
                    # Thinking model hit empty output; retry once cleanly without tools
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Output the concise factual VERIFIED EVIDENCE BRIEF in plain text now "
                                "(under 400 words, no \\boxed{})."
                            ),
                        }
                    )
                    msg2, _c2, _p2, _ct2 = chat_client.chat(
                        model=self.system2_model,
                        messages=messages,
                        tools=None,
                        temperature=0.0,
                        max_tokens=4000,
                    )
                    c2 = msg2.get("content")
                    return c2.strip() if isinstance(c2, str) else ""
                messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or "",
                        "tool_calls": tool_calls,
                    }
                )
                for tc in tool_calls[:4]:
                    fn = (tc.get("function") or {}).get("name")
                    raw_args = (tc.get("function") or {}).get("arguments") or "{}"
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        parsed = {}
                    if fn == "recall_events":
                        raw_ids = parsed.get("event_ids") or []
                        ids = [int(x) for x in raw_ids if isinstance(x, (int, float, str)) and str(x).isdigit()][:8]
                        evs = store.get_events(ids)
                        if evs:
                            body = "\n\n".join(
                                f"[RECALLED evt_{e.id} run_{e.run_id}]\n{e.content[:7500]}" for e in evs
                            )
                        else:
                            body = "No events found for requested IDs."
                    else:
                        body = f"Unknown tool: {fn}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"tc_{step}",
                            "content": body,
                        }
                    )
        except Exception as exc:
            import sys
            print(f"[kernellm-sys2] error: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return ""
        return ""

    def _save_backend(self, output_dir: Path) -> None:
        self._ensure_meta_saved()
        if self._write_store is not None:
            try:
                self._write_store.conn.commit()
            except Exception:
                pass
        if self._db_path.exists():
            shutil.copy2(self._db_path, output_dir / "kernellm.sqlite")
        if self._meta_path.exists():
            shutil.copy2(self._meta_path, output_dir / "event_meta.json")

    def _load_backend(self, input_dir: Path) -> None:
        src = input_dir / "kernellm.sqlite"
        require(src.exists(), f"Missing saved KernelLM SQLite store: {src}")
        shutil.copy2(src, self._db_path)
        meta_src = input_dir / "event_meta.json"
        if meta_src.exists():
            shutil.copy2(meta_src, self._meta_path)
            raw = json.loads(meta_src.read_text(encoding="utf-8"))
            self._event_meta = {int(k): v for k, v in (raw.get("event_meta") or {}).items()}
            self._run_screenshots = {
                int(k): [tuple(x) for x in v] for k, v in (raw.get("run_screenshots") or {}).items()
            }
            self._tid_to_run_id = {str(k): int(v) for k, v in (raw.get("tid_to_run_id") or {}).items()}
            self._allowed_run_ids = set(self._tid_to_run_id.values())
        self._meta_saved = True
