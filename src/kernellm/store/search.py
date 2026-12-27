from __future__ import annotations

import math
import re
import sqlite3
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from ..models import Event, EventKind

if TYPE_CHECKING:
    from . import KernelStore

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "what", "when", "where", "which", "who", "how", "did",
        "does", "can", "could", "would", "should", "about", "into", "your", "you",
    }
)

_CONSTRAINT_QUERY_STOPWORDS = _STOPWORDS | frozenset(
    {"some", "ways", "suggest", "recommend", "help", "best", "make", "get", "keep"}
)

_CONSTRAINT_PATTERN = re.compile(
    r"\b(?:always|never|whenever\s+i\s+(?:ask|mention|talk|discuss)|from\s+now\s+on|"
    r"make\s+sure\s+(?:to|you)|please\s+(?:always|include|avoid|use|remember)|"
    r"i\s+(?:prefer|always\s+want|dislike|hate|avoid)|my\s+preference|"
    r"every\s+time\s+(?:i|you)|don['’]t\s+(?:forget|use|include|suggest))\b",
    re.IGNORECASE,
)

_FTS_CONSTRAINT_QUERY = (
    '"always" OR "never" OR "prefer" OR "preference" OR "whenever" OR '
    '"remember" OR "avoid" OR "format" OR "include" OR "every time" OR '
    '"make sure" OR "from now on" OR "do not" OR "must"'
)


def parse_date_str(text: str | None) -> str | None:
    if not text:
        return None
    s = str(text).strip()
    m_iso = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", s)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m_mon = re.search(
        r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"[\s,-]+(\d{1,2})(?:st|nd|rd|th)?[\s,-]+(\d{4})\b",
        s,
        flags=re.IGNORECASE,
    )
    if m_mon:
        mon_raw, day_raw, yr_raw = m_mon.group(1)[:3].title(), int(m_mon.group(2)), int(m_mon.group(3))
        try:
            return datetime.strptime(f"{mon_raw} {day_raw} {yr_raw}", "%b %d %Y").strftime("%Y-%m-%d")
        except ValueError:
            pass
    m_dmy = re.search(
        r"\b(\d{1,2})[\s,-]+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
        r"[\s,-]+(\d{4})\b",
        s,
        flags=re.IGNORECASE,
    )
    if m_dmy:
        day_raw, mon_raw, yr_raw = int(m_dmy.group(1)), m_dmy.group(2)[:3].title(), int(m_dmy.group(3))
        try:
            return datetime.strptime(f"{mon_raw} {day_raw} {yr_raw}", "%b %d %Y").strftime("%Y-%m-%d")
        except ValueError:
            pass
    return None


def get_run_ids_in_date_range(
    store: KernelStore,
    *,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[int]:
    d_lo = parse_date_str(date_from) if date_from else None
    d_hi = parse_date_str(date_to) if date_to else None
    if not d_lo and not d_hi:
        return []
    matched: list[int] = []
    for r in store.list_runs():
        rd = parse_date_str(r.trigger_prompt[:120])
        if not rd and r.started_at > 0:
            try:
                rd = datetime.fromtimestamp(r.started_at, tz=timezone.utc).strftime("%Y-%m-%d")
            except (ValueError, OSError, OverflowError):
                rd = None
        if not rd:
            continue
        if d_lo and rd < d_lo:
            continue
        if d_hi and rd > d_hi:
            continue
        matched.append(r.run_id)
    return matched


def _finalize_chronological(events: list[Event], limit: int) -> list[Event]:
    out: list[Event] = []
    seen_runs: set[int] = set()
    for ev in events:
        if ev.run_id in seen_runs:
            continue
        seen_runs.add(ev.run_id)
        out.append(ev)
        if len(out) >= limit:
            break
    out.sort(key=lambda e: (e.run_id, e.id))
    return out


def search_disk(
    store: KernelStore,
    query: str,
    limit: int = 15,
    *,
    use_fts5: bool = True,
    date_from: str | None = None,
    date_to: str | None = None,
    chronological: bool = False,
) -> list[Event]:
    if limit <= 0:
        return []
    allowed_rids: list[int] | None = None
    if date_from or date_to:
        allowed_rids = get_run_ids_in_date_range(store, date_from=date_from, date_to=date_to)
        if not allowed_rids:
            return []

    raw_toks = [t.lower() for t in re.findall(r"[\w./-]{2,}", query or "", flags=re.UNICODE)]
    tokens = [t for t in raw_toks if t not in _STOPWORDS and len(t) >= 3]
    if not tokens:
        tokens = [t for t in raw_toks if len(t) >= 2]
    if not tokens:
        if allowed_rids is not None:
            evs = [e for e in store.get_events_for_runs(allowed_rids) if e.kind == EventKind.USER_MESSAGE]
            if not evs:
                evs = store.get_events_for_runs(allowed_rids)
            if len(evs) > limit:
                step = len(evs) / float(limit)
                evs = [evs[min(len(evs) - 1, int(i * step))] for i in range(limit)]
            return evs if chronological else evs[:limit]
        return []

    if use_fts5:
        fts_terms: list[str] = []
        seen_t: set[str] = set()
        for tok in tokens:
            for sub in re.findall(r"\w{2,}", tok, flags=re.UNICODE):
                if sub not in _STOPWORDS and sub not in seen_t:
                    seen_t.add(sub)
                    fts_terms.append(f'"{sub}"')
        if fts_terms:
            fts_query = " OR ".join(fts_terms[:24])
            try:
                rows: list[sqlite3.Row] = []
                if allowed_rids is None:
                    rows = store.conn.execute(
                        """
                        SELECT e.*, a.epistemic_kind, bm25(events_fts, 1.0, 2.5) AS rank_score
                        FROM events_fts
                        JOIN events e ON e.id = events_fts.rowid
                        LEFT JOIN event_axes a ON a.event_id = e.id
                        WHERE events_fts MATCH ?
                        ORDER BY rank_score ASC, e.id DESC
                        LIMIT ?
                        """,
                        (fts_query, limit * 2),
                    ).fetchall()
                else:
                    per_chunk_lim = max(limit * 2, 30)
                    for i in range(0, len(allowed_rids), 400):
                        chunk = allowed_rids[i : i + 400]
                        ph = ",".join("?" for _ in chunk)
                        rows.extend(
                            store.conn.execute(
                                f"""
                                SELECT e.*, a.epistemic_kind, bm25(events_fts, 1.0, 2.5) AS rank_score
                                FROM events_fts
                                JOIN events e ON e.id = events_fts.rowid
                                LEFT JOIN event_axes a ON a.event_id = e.id
                                WHERE events_fts MATCH ? AND e.run_id IN ({ph})
                                ORDER BY rank_score ASC, e.id DESC
                                LIMIT ?
                                """,
                                [fts_query, *chunk, per_chunk_lim],
                            ).fetchall()
                        )
                if rows:
                    reranked: list[tuple[float, Event]] = []
                    for r in rows:
                        ev = store._row_to_event(r)
                        score = -float(r["rank_score"])
                        ep = str(r["epistemic_kind"] or "")
                        if ev.kind == EventKind.USER_MESSAGE:
                            score *= 1.45
                        elif ev.kind != EventKind.TOOL_UNIT:
                            score *= 1.15
                        if ep in {"DECISION", "REJECTION", "CORRECTION", "FACT"}:
                            score *= 1.15
                        reranked.append((score, ev))
                    reranked.sort(key=lambda pair: (pair[0], pair[1].id), reverse=True)
                    ordered = [ev for _, ev in reranked]
                    return _finalize_chronological(ordered, limit) if chronological else ordered[:limit]
            except sqlite3.OperationalError:
                pass

    stems = [t[: max(4, len(t) - 2)] if len(t) >= 6 else t for t in tokens]
    if allowed_rids is not None:
        cand_evs = store.get_events_for_runs(allowed_rids)
        axes_map = store.get_axes_map([ev.id for ev in cand_evs])
        raw_pairs = [(ev, axes_map.get(ev.id).epistemic_kind.value if ev.id in axes_map else "") for ev in cand_evs]
    else:
        fb_rows = store.conn.execute(
            """
            SELECT e.*, a.epistemic_kind
            FROM events e
            LEFT JOIN event_axes a ON a.event_id = e.id
            ORDER BY e.id DESC
            LIMIT 5000
            """
        ).fetchall()
        raw_pairs = [(store._row_to_event(r), str(r["epistemic_kind"] or "")) for r in fb_rows]

    n_docs = max(1, len(raw_pairs))
    doc_texts: list[tuple[Event, str, str, str]] = []
    df = [0] * len(stems)
    for ev, ep in raw_pairs:
        low_content = ev.content.lower()
        low_ents = " ".join(ev.entities).lower()
        hay = low_content + " " + low_ents
        doc_texts.append((ev, low_content, low_ents, ep))
        for i, st in enumerate(stems):
            if st in hay:
                df[i] += 1

    scored: list[tuple[float, Event]] = []
    for ev, low_content, low_ents, ep in doc_texts:
        score = 0.0
        matched_stems = 0
        for i, (tok, st) in enumerate(zip(tokens, stems)):
            idf = math.log(1.0 + n_docs / (1.0 + df[i]))
            if tok in low_ents:
                score += 3.0 * idf
                matched_stems += 1
            elif tok in low_content:
                score += 1.6 * idf
                matched_stems += 1
            elif st in low_content or st in low_ents:
                score += 1.0 * idf
                matched_stems += 1
        if matched_stems == 0:
            continue
        if ev.kind == EventKind.USER_MESSAGE:
            score *= 1.45
        elif ev.kind != EventKind.TOOL_UNIT:
            score *= 1.25
        if ep in {"DECISION", "REJECTION", "CORRECTION", "FACT"}:
            score *= 1.2
        scored.append((score, ev))

    scored.sort(key=lambda pair: (pair[0], pair[1].id), reverse=True)
    ordered_fb = [ev for _, ev in scored]
    return _finalize_chronological(ordered_fb, limit) if chronological else ordered_fb[:limit]


def search_disk_hybrid(
    store: KernelStore,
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
    if limit <= 0:
        return []
    allowed_set: set[int] | None = None
    if date_from or date_to:
        rids = get_run_ids_in_date_range(store, date_from=date_from, date_to=date_to)
        if not rids:
            return []
        allowed_set = set(rids)

    fts_hits = search_disk(
        store,
        query,
        limit=limit * 2,
        use_fts5=True,
        date_from=date_from,
        date_to=date_to,
        chronological=False,
    )
    if not query_vector:
        return _finalize_chronological(fts_hits, limit) if chronological else fts_hits[:limit]

    rrf_scores: dict[int, float] = {}
    events_by_id: dict[int, Event] = {}
    for rank_i, ev in enumerate(fts_hits):
        rrf_scores[ev.id] = rrf_scores.get(ev.id, 0.0) + 1.0 / (10.0 + rank_i)
        events_by_id[ev.id] = ev

    chunk_hits = store.search_chunk_embeddings_cosine(
        query_vector,
        limit=max(limit * 4, 60),
        model=embedding_model,
        allowed_run_ids=allowed_set,
    )
    chunk_covered_runs: set[int] = set()
    if chunk_hits:
        chunk_eids: list[int] = []
        seen_ceid: set[int] = set()
        for rid, eid, _sim in chunk_hits:
            chunk_covered_runs.add(rid)
            if eid not in seen_ceid:
                seen_ceid.add(eid)
                chunk_eids.append(eid)
            if len(chunk_eids) >= max(limit * 2, 30):
                break
        fetched = {e.id: e for e in store.get_events(chunk_eids)}
        for r_idx, eid in enumerate(chunk_eids):
            ev = fetched.get(eid)
            if ev is not None:
                rrf_scores[ev.id] = rrf_scores.get(ev.id, 0.0) + 0.90 / (10.0 + r_idx)
                events_by_id[ev.id] = ev

    dense_run_hits = store.search_run_embeddings_cosine(
        query_vector,
        limit=dense_runs,
        model=embedding_model,
        allowed_run_ids=allowed_set,
    )
    extra_run_hits = [(rid, sim) for rid, sim in dense_run_hits if rid not in chunk_covered_runs]
    if extra_run_hits:
        run_rank = {rid: r_idx for r_idx, (rid, _sim) in enumerate(extra_run_hits)}
        dense_evs = store.get_events_for_runs(list(run_rank.keys()))
        dense_evs.sort(
            key=lambda e: (run_rank.get(e.run_id, 999), 0 if e.kind == EventKind.USER_MESSAGE else 1, e.id)
        )
        per_run_seen: dict[int, int] = {}
        for ev in dense_evs:
            cnt = per_run_seen.get(ev.run_id, 0)
            if cnt >= 3:
                continue
            per_run_seen[ev.run_id] = cnt + 1
            rrf_scores[ev.id] = rrf_scores.get(ev.id, 0.0) + 0.75 / (10.0 + run_rank[ev.run_id] + cnt * 0.5)
            events_by_id[ev.id] = ev

    ranked = [events_by_id[eid] for eid in sorted(rrf_scores, key=lambda eid: (rrf_scores[eid], eid), reverse=True)]
    return _finalize_chronological(ranked, limit) if chronological else ranked[:limit]


def search_standing_constraints(store: KernelStore, query: str = "", *, limit: int = 8) -> list[int]:
    if limit <= 0:
        return []
    try:
        fts_rows = store.conn.execute(
            """
            SELECT e.id, e.run_id, e.content, a.epistemic_kind
            FROM events_fts
            JOIN events e ON e.id = events_fts.rowid
            LEFT JOIN event_axes a ON a.event_id = e.id
            WHERE events_fts MATCH ? AND e.kind = ?
            ORDER BY bm25(events_fts, 1.0, 1.0) ASC, e.id DESC
            LIMIT 250
            """,
            (_FTS_CONSTRAINT_QUERY, EventKind.USER_MESSAGE.value),
        ).fetchall()
    except sqlite3.OperationalError:
        fts_rows = []

    ax_rows = store.conn.execute(
        """
        SELECT e.id, e.run_id, e.content, a.epistemic_kind
        FROM events e
        JOIN event_axes a ON a.event_id = e.id
        WHERE e.kind = ? AND a.epistemic_kind IN ('DECISION', 'REJECTION', 'CORRECTION')
        ORDER BY e.id DESC
        LIMIT 80
        """,
        (EventKind.USER_MESSAGE.value,),
    ).fetchall()

    seen_eids: set[int] = set()
    merged = []
    for r in (*ax_rows, *fts_rows):
        eid = int(r["id"])
        if eid not in seen_eids:
            seen_eids.add(eid)
            merged.append(r)
    if not merged:
        return []

    q_toks = {
        t.lower()
        for t in re.findall(r"[a-z0-9_]{3,}", query or "", flags=re.IGNORECASE)
        if t.lower() not in _CONSTRAINT_QUERY_STOPWORDS
    }
    q_stems = {t[: max(4, len(t) - 2)] if len(t) >= 6 else t for t in q_toks}

    best_by_run: dict[int, float] = {}
    for r in merged:
        content = str(r["content"] or "")
        matches = _CONSTRAINT_PATTERN.findall(content)
        ep = str(r["epistemic_kind"] or "")
        if not matches and ep not in {"DECISION", "REJECTION", "CORRECTION"}:
            continue
        score = min(4.0, len(matches) * 1.4) + (1.5 if ep in {"DECISION", "REJECTION", "CORRECTION"} else 0.0)
        if q_stems:
            low = content.lower()
            score += sum(1 for st in q_stems if st in low) * 2.5
        rid = int(r["run_id"])
        prev = best_by_run.get(rid)
        if prev is None or score > prev:
            best_by_run[rid] = score

    ranked = sorted(best_by_run.items(), key=lambda p: (p[1], p[0]), reverse=True)
    return [rid for rid, _ in ranked[:limit]]
