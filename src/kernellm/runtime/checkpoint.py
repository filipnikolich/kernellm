"""Zero-compaction intra-run checkpoint paging and verbatim Disk persistence helpers."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..entities import estimate_tokens
from ..mmu import CognitiveMMU, _extract_run_header
from ..models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, L1Context, ScopeKind
from .tools import KERNEL_TOOL_NAMES, EmbedFn


@dataclass
class CheckpointRecord:
    checkpoint_index: int
    checkpoint_run_id: int
    flushed_events: int
    working_tokens_before: int
    working_tokens_after: int
    refreshed_l1_tokens: int


def persist_run_embeddings(
    mmu: CognitiveMMU,
    run_id: int,
    *,
    embed_fn: EmbedFn | None,
    embedding_model: str,
    fallback_text: str = "",
) -> None:
    """Compute and store chunk or run embeddings for `run_id` without failing run completion."""
    if embed_fn is None or mmu.store.read_only:
        return
    try:
        r_evs = mmu.store.get_events_for_runs([run_id])
        if mmu.config.use_chunk_embeddings and r_evs:
            row = mmu.store.conn.execute(
                "SELECT trigger_prompt FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            r_hdr = (
                _extract_run_header(str(row["trigger_prompt"]))
                if (row is not None and mmu.config.propagate_run_headers)
                else ""
            )
            chunks = mmu.store.build_deterministic_run_chunks(
                r_evs, run_header=r_hdr, include_assistant=True
            )
            if chunks:
                vecs = embed_fn([ctxt for _, _, ctxt in chunks])
                if vecs and len(vecs) == len(chunks):
                    batch = [
                        (run_id, eid, cidx, vec)
                        for (eid, cidx, _), vec in zip(chunks, vecs)
                    ]
                    mmu.store.save_chunk_embeddings_batch(batch, model=embedding_model)
                    return

        parts: list[str] = []
        for ev in r_evs:
            parts.append(ev.content[:650] if ev.kind == EventKind.USER_MESSAGE else ev.content[:180])
        text = ("\n".join(parts) or fallback_text)[:1800]
        if text:
            vecs = embed_fn([text])
            if vecs:
                mmu.store.save_run_embedding(run_id, vecs[0], model=embedding_model)
    except Exception:  # noqa: BLE001
        pass


def _persist_batch_zero_write(
    mmu: CognitiveMMU,
    run_id: int,
    batch: list[tuple[EventKind, str, str | None]],
    *,
    embed_fn: EmbedFn | None = None,
    embedding_model: str = "openai/text-embedding-3-small",
) -> list[int]:
    """Persist verbatim events to SQLite Disk at $0.00 LLM cost, returning persisted event IDs."""
    if not batch:
        return []
    event_ids: list[int] = []
    with mmu.store.batch():
        for kind, content, tool_name in batch:
            ev = mmu.store.append_event(run_id, kind, content, tool_name=tool_name)
            event_ids.append(ev.id)
            is_tool = kind == EventKind.TOOL_UNIT
            auth = (
                AuthorityKind.USER_EXPLICIT
                if kind == EventKind.USER_MESSAGE
                else AuthorityKind.AGENT_UNCONFIRMED
            )
            mmu.store.save_axes(
                IntrinsicAxes(
                    event_id=ev.id,
                    epistemic_kind=EpistemicKind.SCAFFOLDING if is_tool else EpistemicKind.FACT,
                    authority=auth,
                    scope=ScopeKind.LOCAL if is_tool else ScopeKind.SUBSYSTEM,
                    reconstructibility=0.45 if is_tool else 0.10,
                    state_delta=0.40 if is_tool else 0.75,
                    in_ram=not is_tool,
                    last_accessed_run=run_id,
                    access_count=1,
                )
            )
    if embed_fn is not None:
        persist_run_embeddings(mmu, run_id, embed_fn=embed_fn, embedding_model=embedding_model)
    return event_ids


def _message_to_events(msg: dict[str, Any]) -> list[tuple[EventKind, str, str | None]]:
    """Deterministically convert one OpenAI-style chat message into verbatim Disk event tuples."""
    role = str(msg.get("role") or "")
    content = str(msg.get("content") or "")
    if role == "tool":
        if msg.get("_persisted_on_disk"):
            return []
        tname = str(msg.get("name") or "tool")
        return [(EventKind.TOOL_UNIT, f"TOOL {tname}\nRESULT:\n{content}", tname)]
    if role == "assistant":
        tcs = msg.get("tool_calls") or []
        if tcs:
            body = f"{content}\nTOOL_CALLS: {json.dumps(tcs)}".strip()
            return [(EventKind.ASSISTANT_TEXT, body, None)]
        if content.strip():
            return [(EventKind.ASSISTANT_TEXT, content, None)]
        return []
    if role == "user" and content.strip():
        if msg.get("_steering_injection"):
            return []
        return [(EventKind.USER_MESSAGE, content, None)]
    return []


class IntraRunContextManager:
    """Zero-compaction mid-run context manager: flushes overflow steps verbatim to Disk & refreshes L1."""

    def __init__(
        self,
        mmu: CognitiveMMU,
        *,
        max_working_tokens: int = 24_000,
        checkpoint_threshold_ratio: float = 0.75,
        keep_recent_messages: int = 4,
        l1_budget_tokens: int = 6_000,
        top_k_runs: int = 6,
        max_adaptive_runs: int = 12,
        dense_top_k: int = 40,
        fts_top_k: int = 15,
        embed_fn: EmbedFn | None = None,
        embedding_model: str = "openai/text-embedding-3-small",
    ) -> None:
        self.mmu = mmu
        self.max_working_tokens = max_working_tokens
        self.checkpoint_threshold = int(max_working_tokens * checkpoint_threshold_ratio)
        self.keep_recent_messages = max(2, keep_recent_messages)
        self.l1_budget_tokens = l1_budget_tokens
        self.top_k_runs = top_k_runs
        self.max_adaptive_runs = max_adaptive_runs
        self.dense_top_k = dense_top_k
        self.fts_top_k = fts_top_k
        self.embed_fn = embed_fn
        self.embedding_model = embedding_model
        self.checkpoints: list[CheckpointRecord] = []
        self.flushed_turn_count: int = 0

    @staticmethod
    def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
        tot = 0
        for m in messages:
            tot += estimate_tokens(str(m.get("content") or ""))
            tcs = m.get("tool_calls")
            if tcs:
                tot += estimate_tokens(json.dumps(tcs))
            tot += 8
        return tot

    def maybe_checkpoint(
        self,
        *,
        parent_run_id: int,
        goal_prompt: str,
        messages: list[dict[str, Any]],
        build_system_prompt: Callable[[L1Context], str],
    ) -> tuple[list[dict[str, Any]], L1Context | None, int]:
        """Flush older in-flight turns verbatim to Disk and refresh L1 if working context exceeds cap."""
        cur_toks = self.estimate_messages_tokens(messages)
        if cur_toks <= self.checkpoint_threshold:
            return messages, None, 0

        in_flight = messages[2:]
        if not in_flight:
            return messages, None, 0

        last_asst = -1
        for i in range(len(in_flight) - 1, -1, -1):
            if in_flight[i].get("role") == "assistant":
                last_asst = i
                break
        if last_asst <= 0:
            return messages, None, 0

        split_idx = min(last_asst, max(0, len(in_flight) - self.keep_recent_messages))
        while split_idx > 0 and in_flight[split_idx].get("role") == "tool":
            split_idx -= 1
        if split_idx == 0:
            split_idx = last_asst

        low_watermark = int(self.checkpoint_threshold * 0.78)
        sys_toks = self.estimate_messages_tokens([messages[0]])
        base_overhead = min(self.l1_budget_tokens, sys_toks) + self.estimate_messages_tokens([messages[1]]) + 250
        while split_idx < last_asst:
            keep_est = base_overhead + self.estimate_messages_tokens(in_flight[split_idx:])
            if keep_est <= low_watermark:
                break
            nxt = split_idx + 1
            while nxt < last_asst and in_flight[nxt].get("role") != "assistant":
                nxt += 1
            if nxt <= split_idx:
                break
            split_idx = nxt

        to_flush = in_flight[:split_idx]
        to_keep = in_flight[split_idx:]
        if not to_flush:
            return messages, None, 0

        has_new_payload = False
        for m in to_flush:
            role = m.get("role")
            if role == "tool" and not m.get("_persisted_on_disk") and m.get("name") not in KERNEL_TOOL_NAMES:
                has_new_payload = True
                break
            if role == "user" and not m.get("_steering_injection") and str(m.get("content") or "").strip():
                has_new_payload = True
                break
            if role == "assistant":
                txt = str(m.get("content") or "").strip()
                tcs = m.get("tool_calls") or []
                non_kernel_tc = any(
                    str((tc.get("function") if isinstance(tc.get("function"), dict) else {}).get("name") or "")
                    not in KERNEL_TOOL_NAMES
                    for tc in tcs
                    if isinstance(tc, dict)
                )
                if non_kernel_tc or len(txt) >= 40:
                    has_new_payload = True
                    break

        if not has_new_payload:
            self.flushed_turn_count += split_idx
            return [messages[0], messages[1], *to_keep], None, split_idx

        ckpt_num = len(self.checkpoints) + 1
        ckpt_rec = self.mmu.store.start_run(
            trigger_prompt=f"[Checkpoint {ckpt_num} | Run {parent_run_id}] {goal_prompt[:180]}",
            provider_name=self.mmu.provider.name,
        )

        batch: list[tuple[EventKind, str, str | None]] = []
        for m in to_flush:
            batch.extend(_message_to_events(m))

        try:
            persisted_ids = _persist_batch_zero_write(
                self.mmu,
                ckpt_rec.run_id,
                batch,
                embed_fn=self.embed_fn,
                embedding_model=self.embedding_model,
            )
        finally:
            self.mmu.store.finish_run(ckpt_rec.run_id)

        latest_snip = str((to_keep[-1] if to_keep else to_flush[-1]).get("content") or "")[:400]
        refresh_query = f"{goal_prompt}\n\nLatest progress: {latest_snip}"
        adaptive_cap = max(self.max_adaptive_runs, len(self.checkpoints) + 6)
        self._shortlist_for_query(refresh_query, adaptive_cap=adaptive_cap)
        refreshed_l1 = self.mmu.assemble_l1(
            refresh_query,
            budget_tokens=self.l1_budget_tokens,
            mutate_ram=False,
        )

        self.flushed_turn_count += split_idx
        new_messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(refreshed_l1)},
            messages[1],
            *to_keep,
        ]
        self.checkpoints.append(
            CheckpointRecord(
                checkpoint_index=ckpt_num,
                checkpoint_run_id=ckpt_rec.run_id,
                flushed_events=len(persisted_ids),
                working_tokens_before=cur_toks,
                working_tokens_after=self.estimate_messages_tokens(new_messages),
                refreshed_l1_tokens=refreshed_l1.total_tokens,
            )
        )
        return new_messages, refreshed_l1, split_idx

    def _shortlist_for_query(self, query: str, *, adaptive_cap: int) -> None:
        if self.embed_fn is not None:
            try:
                self.mmu.hybrid_page_directory_shortlist(
                    query,
                    embed_fn=self.embed_fn,
                    embedding_model=self.embedding_model,
                    dense_top_k=self.dense_top_k,
                    fts_top_k=self.fts_top_k,
                    top_k_runs=self.top_k_runs,
                    max_adaptive_runs=adaptive_cap,
                    min_prob=0.15,
                    mutate_ram=False,
                )
                return
            except Exception:  # noqa: BLE001
                pass
        self.mmu.page_directory_shortlist(
            query,
            top_k_runs=self.top_k_runs,
            max_adaptive_runs=adaptive_cap,
            min_prob=0.15,
            mutate_ram=False,
        )
