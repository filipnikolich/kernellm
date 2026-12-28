"""Per-run recall deduplication, loop detection, and cache-coherent active-buffer search."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..mmu import CognitiveMMU
from .tools import KERNEL_TOOL_NAMES, EmbedFn, handle_recall_events, handle_search_memory_disk

MAX_RECALLS_PER_SLICE = 2
MAX_IDENTICAL_DISK_SEARCHES = 2


@dataclass
class MemoryToolGuard:
    """Tracks per-run memory tool calls to block duplicate recalls and thrashing loops."""

    recall_counts: dict[tuple[int, int], int] = field(default_factory=dict)
    search_counts: dict[tuple[str, str | None, str | None, bool], int] = field(default_factory=dict)
    consecutive_redundant_steps: int = 0
    suppress_memory_tools_next: bool = False

    def collect_active_keys(
        self,
        messages: list[dict[str, Any]],
    ) -> tuple[set[tuple[int, int]], set[tuple[str, str | None, str | None, bool]]]:
        """Return `(event_id, offset)` recall keys and normalized search keys currently in active messages."""
        recall_keys: set[tuple[int, int]] = set()
        search_keys: set[tuple[str, str | None, str | None, bool]] = set()
        for msg in messages[2:]:
            r_keys = msg.get("_recalled_keys")
            if isinstance(r_keys, set):
                recall_keys.update(r_keys)
            s_keys = msg.get("_search_keys")
            if isinstance(s_keys, set):
                search_keys.update(s_keys)
        return recall_keys, search_keys

    def dispatch_recall(
        self,
        mmu: CognitiveMMU,
        args: dict[str, Any],
        *,
        per_recall_max_chars: int,
        recalled_ids: list[int],
        active_recall_keys: set[tuple[int, int]],
    ) -> tuple[str, dict[str, Any], bool]:
        raw_ids = args.get("event_ids")
        if not isinstance(raw_ids, list):
            out = handle_recall_events(
                mmu,
                args,
                per_recall_max_chars=per_recall_max_chars,
                recalled_ids=recalled_ids,
            )
            return out, {}, False

        valid_ids = _parse_valid_recall_ids(raw_ids)
        if not valid_ids:
            out = handle_recall_events(
                mmu,
                args,
                per_recall_max_chars=per_recall_max_chars,
                recalled_ids=recalled_ids,
            )
            return out, {}, False

        raw_offset = args.get("offset", 0)
        try:
            offset = max(0, int(raw_offset)) if not isinstance(raw_offset, bool) else 0
        except (TypeError, ValueError, OverflowError):
            offset = 0

        already_active: list[int] = []
        blocked_loop: list[int] = []
        fresh_ids: list[int] = []
        for eid in valid_ids:
            key = (eid, offset)
            if key in active_recall_keys:
                already_active.append(eid)
            elif self.recall_counts.get(key, 0) >= MAX_RECALLS_PER_SLICE:
                blocked_loop.append(eid)
            else:
                fresh_ids.append(eid)

        if not fresh_ids:
            parts: list[str] = []
            if already_active:
                parts.append(
                    f"[ALREADY_IN_CONTEXT] Event IDs {already_active} (offset={offset}) are already "
                    "loaded verbatim above in your active messages. Do not re-recall them."
                )
            if blocked_loop:
                parts.append(
                    f"[LOOP_GUARD] Event IDs {blocked_loop} (offset={offset}) were already recalled "
                    f"{MAX_RECALLS_PER_SLICE} times in this run. Stop repeating identical recalls "
                    "and advance the task or provide your final answer."
                )
            return "\n".join(parts), {}, False

        filtered_args = dict(args)
        filtered_args["event_ids"] = fresh_ids
        out = handle_recall_events(
            mmu,
            filtered_args,
            per_recall_max_chars=per_recall_max_chars,
            recalled_ids=recalled_ids,
        )
        deferred_ids: set[int] = set()
        m_def = re.search(r"\[DEFERRED_EVENT_IDS[^\]]*:\s*\[([0-9,\s]+)\]", out)
        if m_def:
            deferred_ids = {int(tok.strip()) for tok in m_def.group(1).split(",") if tok.strip().isdigit()}

        served_keys: set[tuple[int, int]] = set()
        reloaded_after_eviction = False
        for eid in fresh_ids:
            if eid in deferred_ids:
                continue
            key = (eid, offset)
            served_keys.add(key)
            active_recall_keys.add(key)
            self.recall_counts[key] = self.recall_counts.get(key, 0) + 1
            if self.recall_counts[key] >= 2:
                reloaded_after_eviction = True

        prefix_notes: list[str] = []
        if already_active:
            prefix_notes.append(f"[SKIPPED_ALREADY_IN_CONTEXT: {already_active}]")
        if blocked_loop:
            prefix_notes.append(f"[SKIPPED_LOOP_GUARD: {blocked_loop}]")
        if reloaded_after_eviction:
            out += (
                "\n[MEMORY_NOTE: Record re-loaded after checkpoint eviction. Note any key facts "
                "you still need in your assistant message before issuing additional recalls.]"
            )
        if prefix_notes:
            out = "\n".join(prefix_notes) + "\n" + out
        return out, {"_recalled_keys": served_keys}, bool(served_keys)

    def dispatch_search(
        self,
        mmu: CognitiveMMU,
        args: dict[str, Any],
        *,
        fallback_query: str,
        messages: list[dict[str, Any]],
        embed_fn: EmbedFn | None,
        embedding_model: str,
        disk_queries: list[str],
        active_search_keys: set[tuple[str, str | None, str | None, bool]],
    ) -> tuple[str, dict[str, Any], bool]:
        q = str(args.get("query") or fallback_query).encode("utf-8", errors="replace").decode("utf-8")
        date_from = str(args["date_from"]).strip() if args.get("date_from") else None
        date_to = str(args["date_to"]).strip() if args.get("date_to") else None
        chronological = bool(args.get("chronological", False))
        s_key = (re.sub(r"\s+", " ", q.strip().lower()), date_from, date_to, chronological)

        if s_key in active_search_keys:
            return (
                "[ALREADY_IN_CONTEXT] This exact disk search result is already present in your "
                "active messages above. Use those matches, refine your query, or provide your final answer.",
                {},
                False,
            )
        if self.search_counts.get(s_key, 0) >= MAX_IDENTICAL_DISK_SEARCHES:
            return (
                "[LOOP_GUARD] Identical disk search was already executed multiple times in this run. "
                "Stop repeating it; recall specific [POINTER evt_<id>] IDs or provide your final answer.",
                {},
                False,
            )

        out = handle_search_memory_disk(
            mmu,
            args,
            fallback_query=fallback_query,
            embed_fn=embed_fn,
            embedding_model=embedding_model,
            disk_queries=disk_queries,
        )
        unflushed = scan_unflushed_messages(messages, q)
        if unflushed:
            out = f"{out}\n\n{unflushed}" if out != "No matching events found on Disk." else unflushed
        self.search_counts[s_key] = self.search_counts.get(s_key, 0) + 1
        active_search_keys.add(s_key)
        return out, {"_search_keys": {s_key}}, self.search_counts[s_key] == 1

    def record_step_outcome(self, *, memory_only: bool, made_progress: bool) -> dict[str, Any] | None:
        """Update consecutive-thrash state and return a loop-break nudge message if tripped."""
        if memory_only and not made_progress:
            self.consecutive_redundant_steps += 1
            if self.consecutive_redundant_steps >= 2:
                self.suppress_memory_tools_next = True
                self.consecutive_redundant_steps = 0
                return {
                    "role": "user",
                    "content": (
                        "[LOOP_GUARD] Repeated memory tool calls produced no new records. "
                        "Memory tools are paused for the next turn; advance the task or "
                        "provide your final answer from the evidence already gathered."
                    ),
                    "_persisted_on_disk": True,
                    "_steering_injection": True,
                }
            return None
        self.consecutive_redundant_steps = 0
        return None


def _parse_valid_recall_ids(raw_ids: list[Any]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    max_sqlite_int = (1 << 63) - 1
    for x in raw_ids[:12]:
        if isinstance(x, bool) or (isinstance(x, float) and (x != x or abs(x) == float("inf"))):
            continue
        try:
            eid = int(x)
        except (TypeError, ValueError, OverflowError):
            continue
        if 1 <= eid <= max_sqlite_int and eid not in seen:
            seen.add(eid)
            out.append(eid)
    return out


def scan_unflushed_messages(messages: list[dict[str, Any]], query: str) -> str:
    """Cache-coherent scan of active unflushed tool/turn messages not yet persisted to SQLite Disk."""
    q_terms = {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9_.-]{3,}", query)
        if t.lower() not in {"the", "and", "for", "with", "from", "that", "this", "all", "are"}
    }
    if not q_terms:
        return ""
    matches: list[tuple[int, str]] = []
    for idx, msg in enumerate(messages[2:], start=1):
        if msg.get("_persisted_on_disk") or msg.get("_steering_injection"):
            continue
        if msg.get("name") in KERNEL_TOOL_NAMES:
            continue
        content = str(msg.get("content") or "")
        if not content.strip():
            continue
        label = str(msg.get("name") or msg.get("role") or "turn")
        for ln_no, raw_ln in enumerate(content.splitlines(), start=1):
            ln_s = raw_ln.strip()
            if not ln_s:
                continue
            ln_low = ln_s.lower()
            hits_n = sum(1 for t in q_terms if t in ln_low)
            if hits_n > 0:
                matches.append((hits_n, f"  [active #{idx} {label} L{ln_no}] {ln_s[:240]}"))
    if not matches:
        return ""
    matches.sort(key=lambda pair: -pair[0])
    top_lines = [line for _, line in matches[:6]]
    return "[IN_ACTIVE_UNFLUSHED_CONTEXT]\n" + "\n".join(top_lines)
