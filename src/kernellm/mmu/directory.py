"""Flat Level-1 and hierarchical 3-level Page Directory shortlisting over Disk."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..decisions.base import NoulResult, NoulSpec
from ..entities import estimate_tokens
from ..models import Event, EventKind
from .config import provider_batch_limits

if TYPE_CHECKING:
    from . import CognitiveMMU


def page_directory_shortlist(
    mmu: CognitiveMMU,
    prompt: str,
    *,
    top_k_runs: int = 6,
    max_adaptive_runs: int | None = None,
    adaptive_high_prob: float | None = None,
    max_promoted_events: int = 120,
    min_prob: float = 0.15,
    include_assistant_snippets: bool = True,
    assistant_snippet_chars: int = 220,
    max_chunk_tokens: int = 55_000,
    mutate_ram: bool = False,
    allowed_run_ids: set[int] | None = None,
) -> list[tuple[int, float]]:
    """Level-1 Page Directory lookup over Disk using calibrated Decision Model scoring."""
    runs = mmu.store.list_runs()
    if allowed_run_ids is not None:
        runs = [r for r in runs if r.run_id in allowed_run_ids]
    if not runs:
        mmu._shortlist_event_ids = []
        mmu._shortlist_run_probs = {}
        mmu._shortlist_truncated_count = 0
        mmu._shortlist_max_prob = 0.0
        return []

    all_events = (
        mmu.store.get_events_for_runs(allowed_run_ids)
        if allowed_run_ids is not None
        else mmu.store.list_all_events()
    )
    events_by_run: dict[int, list[Event]] = {}
    for ev in all_events:
        events_by_run.setdefault(ev.run_id, []).append(ev)

    entries: list[tuple[int, str, NoulSpec, int]] = []
    for r in runs:
        evs = events_by_run.get(r.run_id)
        if not evs:
            continue
        turn_snips: list[str] = []
        ents: list[str] = []
        saw_date = False
        for ev in evs:
            body = ev.content
            hdr, rest = body.split("\n", 1) if body.startswith("[DATE:") and "\n" in body else ("", body)
            prefix = f"{hdr} " if (hdr and not saw_date) else ""
            if ev.kind == EventKind.USER_MESSAGE:
                if hdr:
                    saw_date = True
                turn_snips.append(f"{prefix}U: {rest[:800].replace(chr(10), ' ')}")
            elif include_assistant_snippets and ev.kind == EventKind.ASSISTANT_TEXT:
                if hdr:
                    saw_date = True
                turn_snips.append(
                    f"{prefix}A: {rest[:assistant_snippet_chars].replace(chr(10), ' ')}"
                )
            elif ev.kind == EventKind.TOOL_UNIT:
                if hdr:
                    saw_date = True
                turn_snips.append(f"{prefix}T: {rest[:360].replace(chr(10), ' ')}")
            for ent in ev.entities:
                if ent not in ents and len(ents) < 6:
                    ents.append(ent)
        if not turn_snips:
            turn_snips.append(evs[0].content[:160].replace("\n", " "))

        entry_line = (
            f"[DIR run_{r.run_id} | {r.trigger_prompt[:80]} | turns={len(evs)} | "
            f"entities={ents}] " + " // ".join(turn_snips)
        )
        q_spec = NoulSpec(
            instructions=(
                f"Could past session/run `run_{r.run_id}` contain facts, preferences, updates, "
                "decisions, recommendations, or context relevant to answering INCOMING QUERY / PROMPT?"
            ),
            true_criteria=(
                "Topic, entity, preference, recommendation, date, or update in this session "
                "could help answer or constrain the query."
            ),
            false_criteria="Completely unrelated topic.",
            metadata={
                "layer": "read",
                "axis": "continues_work",
                "event_id": str(r.run_id),
                "prompt": prompt[:1500],
                "content": entry_line[:1500],
                "epistemic": "FACT",
                "scope": "SUBSYSTEM",
                "prompt_entities": "",
                "content_entities": ",".join(ents),
            },
        )
        entries.append((r.run_id, entry_line, q_spec, estimate_tokens(entry_line)))

    if not entries:
        mmu._shortlist_event_ids = []
        mmu._shortlist_run_probs = {}
        mmu._shortlist_truncated_count = 0
        mmu._shortlist_max_prob = 0.0
        return []

    header = (
        "=== INCOMING QUERY / PROMPT ===\n"
        f"{prompt[:2000]}\n\n"
        "=== DISK PAGE DIRECTORY (one deterministic entry per past session/run) ==="
    )
    header_toks = estimate_tokens(header)
    _, _, eff_max_items, provider_dir_tokens = provider_batch_limits(mmu.provider)
    eff_chunk_tokens = min(max_chunk_tokens, provider_dir_tokens)

    chunks: list[list[tuple[int, str, NoulSpec, int]]] = []
    cur_chunk: list[tuple[int, str, NoulSpec, int]] = []
    cur_toks = header_toks
    for item in entries:
        item_toks = item[3]
        if cur_chunk and (cur_toks + item_toks > eff_chunk_tokens or len(cur_chunk) >= eff_max_items):
            chunks.append(cur_chunk)
            cur_chunk = []
            cur_toks = header_toks
        cur_chunk.append(item)
        cur_toks += item_toks
    if cur_chunk:
        chunks.append(cur_chunk)

    scored: list[tuple[int, float]] = []
    for chunk in chunks:
        dir_text = header + "\n" + "\n".join(line for _, line, _, _ in chunk)
        q_batch = {f"dir_{rid}": q_spec for rid, _, q_spec, _ in chunk}
        answers = mmu.provider.evaluate(dir_text, q_batch)
        for rid, _, _, _ in chunk:
            ans = answers[f"dir_{rid}"]
            if not isinstance(ans, NoulResult):
                raise TypeError(f"Expected NoulResult for dir_{rid}, got {type(ans).__name__}")
            scored.append((rid, ans.probability))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    eff_max_adaptive = (
        mmu.config.max_adaptive_runs if max_adaptive_runs is None else max_adaptive_runs
    )
    eff_adaptive_prob = (
        mmu.config.adaptive_high_prob if adaptive_high_prob is None else adaptive_high_prob
    )
    winners = [pair for pair in scored[:top_k_runs] if pair[1] >= min_prob]
    if eff_max_adaptive is not None and eff_max_adaptive > top_k_runs:
        adaptive_floor = max(min_prob, eff_adaptive_prob)
        winners.extend(
            pair for pair in scored[top_k_runs:eff_max_adaptive] if pair[1] >= adaptive_floor
        )
    if not winners and scored:
        winners = scored[:2]

    winner_rids = {rid for rid, _ in winners}
    truncated_extra = sum(
        1 for rid, prob in scored if rid not in winner_rids and prob >= max(min_prob, 0.30)
    )

    promoted_ids: list[int] = []
    for rid, _prob in winners:
        for ev in events_by_run.get(rid, []):
            if len(promoted_ids) >= max_promoted_events:
                break
            promoted_ids.append(ev.id)

    mmu._shortlist_event_ids = promoted_ids
    mmu._shortlist_run_probs = {rid: prob for rid, prob in winners}
    mmu._shortlist_truncated_count = truncated_extra
    mmu._shortlist_max_prob = scored[0][1] if scored else 0.0
    if mutate_ram and not mmu.store.read_only:
        with mmu.store.batch():
            mmu.store.conn.execute("UPDATE event_axes SET in_ram = 0")
            if promoted_ids:
                mmu.store.set_ram_residency(promoted_ids, in_ram=True)
    return winners


def hierarchical_page_directory_shortlist(
    mmu: CognitiveMMU,
    prompt: str,
    *,
    top_k_runs: int = 6,
    max_promoted_events: int = 120,
    min_prob: float = 0.15,
    epoch_size: int = 25,
    top_k_epochs: int = 5,
    epoch_min_prob: float = 0.12,
    hierarchical_min_runs: int = 80,
    include_assistant_snippets: bool = True,
    assistant_snippet_chars: int = 220,
    max_chunk_tokens: int = 55_000,
    mutate_ram: bool = False,
) -> list[tuple[int, float]]:
    """3-Level Chronological Epoch Page Directory (Level-0 Epochs -> Level-1 Sessions -> Level-2 Events)."""
    runs = mmu.store.list_runs()
    if not runs:
        mmu._shortlist_event_ids = []
        mmu._shortlist_run_probs = {}
        mmu._shortlist_truncated_count = 0
        mmu._shortlist_max_prob = 0.0
        return []
    if len(runs) <= hierarchical_min_runs:
        return page_directory_shortlist(
            mmu,
            prompt,
            top_k_runs=top_k_runs,
            max_promoted_events=max_promoted_events,
            min_prob=min_prob,
            include_assistant_snippets=include_assistant_snippets,
            assistant_snippet_chars=assistant_snippet_chars,
            max_chunk_tokens=max_chunk_tokens,
            mutate_ram=mutate_ram,
        )

    events_by_run: dict[int, list[Event]] = {}
    for ev in mmu.store.list_all_events():
        events_by_run.setdefault(ev.run_id, []).append(ev)

    epochs: list[tuple[int, list[int], str, NoulSpec, int]] = []
    for ep_idx in range(0, len(runs), epoch_size):
        ep_runs = runs[ep_idx : ep_idx + epoch_size]
        ep_id = (ep_idx // epoch_size) + 1
        ep_rids = [r.run_id for r in ep_runs]
        dates: list[str] = []
        run_briefs: list[str] = []
        for r in ep_runs:
            user_bits: list[str] = []
            for ev in events_by_run.get(r.run_id, []):
                if ev.kind != EventKind.USER_MESSAGE:
                    continue
                txt = ev.content.strip()
                if txt.startswith("[DATE:"):
                    end_b = txt.find("]")
                    if end_b != -1:
                        d_str = txt[6:end_b].strip()
                        if d_str:
                            dates.append(d_str)
                        txt = txt[end_b + 1 :].strip()
                clean = " ".join(txt.split())
                if clean:
                    user_bits.append(clean[:115] if not user_bits else clean[:75])
                if len(user_bits) >= 2:
                    break
            if not user_bits:
                user_bits.append(r.trigger_prompt[:90])
            run_briefs.append(f"r{r.run_id}: {' | '.join(user_bits)}")

        date_span = f"{dates[0]}..{dates[-1]}" if dates else f"run_{ep_rids[0]}..run_{ep_rids[-1]}"
        ep_line = (
            f"[EPOCH {ep_id} | {date_span} | runs={ep_rids[0]}..{ep_rids[-1]}]\n  "
            + "\n  ".join(run_briefs)
        )
        q_spec = NoulSpec(
            instructions=(
                f"Could EPOCH {ep_id} ({date_span}, runs {ep_rids[0]}..{ep_rids[-1]}) contain ANY session "
                "with facts, preferences, dates, updates, or context relevant to answering INCOMING QUERY?"
            ),
            true_criteria=(
                "At least one session in this epoch touches a topic, entity, preference, date, "
                "or fact useful for the query."
            ),
            false_criteria="None of the sessions in this epoch are relevant to the query.",
            metadata={"layer": "read", "axis": "continues_work", "event_id": str(ep_id), "prompt": prompt[:1000]},
        )
        epochs.append((ep_id, ep_rids, ep_line, q_spec, estimate_tokens(ep_line)))

    header = (
        "=== INCOMING QUERY / PROMPT ===\n"
        f"{prompt[:2000]}\n\n"
        "=== LEVEL-0 EPOCH DIRECTORY (deterministic blocks of past sessions) ==="
    )
    header_toks = estimate_tokens(header)
    _, _, provider_dir_items, provider_dir_tokens = provider_batch_limits(mmu.provider)
    eff_ep_tokens = min(max_chunk_tokens, provider_dir_tokens)
    eff_ep_items = min(80, provider_dir_items)
    ep_chunks: list[list[tuple[int, list[int], str, NoulSpec, int]]] = []
    cur: list[tuple[int, list[int], str, NoulSpec, int]] = []
    cur_t = header_toks
    for ep in epochs:
        if cur and (cur_t + ep[4] > eff_ep_tokens or len(cur) >= eff_ep_items):
            ep_chunks.append(cur)
            cur = []
            cur_t = header_toks
        cur.append(ep)
        cur_t += ep[4]
    if cur:
        ep_chunks.append(cur)

    ep_scored: list[tuple[int, list[int], float]] = []
    for ch in ep_chunks:
        txt = header + "\n" + "\n".join(x[2] for x in ch)
        q_batch = {f"epoch_{x[0]}": x[3] for x in ch}
        ans_map = mmu.provider.evaluate(txt, q_batch)
        for ep_id, ep_rids, _, _, _ in ch:
            ans = ans_map[f"epoch_{ep_id}"]
            if not isinstance(ans, NoulResult):
                raise TypeError(f"Expected NoulResult for epoch_{ep_id}, got {type(ans).__name__}")
            ep_scored.append((ep_id, ep_rids, ans.probability))

    ep_scored.sort(key=lambda t: t[2], reverse=True)
    chosen_epochs = [t for t in ep_scored[:top_k_epochs] if t[2] >= epoch_min_prob]
    if len(chosen_epochs) < min(3, len(ep_scored)):
        chosen_epochs = ep_scored[: min(3, len(ep_scored))]

    allowed_rids: set[int] = set()
    for _, rids, _ in chosen_epochs:
        allowed_rids.update(rids)

    return page_directory_shortlist(
        mmu,
        prompt,
        top_k_runs=top_k_runs,
        max_promoted_events=max_promoted_events,
        min_prob=min_prob,
        include_assistant_snippets=include_assistant_snippets,
        assistant_snippet_chars=assistant_snippet_chars,
        max_chunk_tokens=max_chunk_tokens,
        mutate_ram=mutate_ram,
        allowed_run_ids=allowed_rids,
    )
