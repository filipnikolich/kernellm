"""Three-layer Cognitive MMU: Disk <-> RAM <-> L1 Cache with Decision Model paging.

Hard invariants:
1. Zero LLM-generated text ever enters RAM or L1.
2. Every L1 entry is strictly VERBATIM (exact event.content) or POINTER (deterministic metadata).
3. Event <-> Event causal graph mediates supersession, dependency closure, and contradiction alerts.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from ..decisions.base import DecisionProvider
from ..models import Event, EventKind, GraphEdge, IntrinsicAxes, L1Context, PromptRelevance
from ..store import KernelStore
from .config import MMUConfig, _extract_run_header
from .directory import (
    hierarchical_page_directory_shortlist,
    page_directory_shortlist,
)
from .eviction import evict_ram_if_needed
from .hybrid import hybrid_page_directory_shortlist, search_disk_pointers
from .ingest import (
    classify_intrinsic_batch,
    classify_tool_unit_deterministic,
    deterministic_scaffolding_edges,
    ingest_run_events,
    link_batch_against_ram,
    select_link_candidates,
)
from .packing import assemble_l1
from .scoring import score_ram_for_prompt

__all__ = ["CognitiveMMU", "MMUConfig", "ShortlistSnapshot", "_extract_run_header"]


@dataclass(frozen=True)
class ShortlistSnapshot:
    """Explicit shortlist state passed from Page Directory scoring into `assemble_l1`."""

    event_ids: list[int]
    run_probs: dict[int, float]
    truncated_count: int = 0
    max_prob: float | None = None


class CognitiveMMU:
    """Memory Management Unit orchestrating Disk, RAM, Event<->Event graph, and L1 Cache."""

    def __init__(
        self,
        store: KernelStore,
        provider: DecisionProvider,
        config: MMUConfig | None = None,
    ) -> None:
        self.store = store
        self.provider = provider
        self.config = config or MMUConfig()
        self._tl = threading.local()

    @property
    def _shortlist_event_ids(self) -> list[int] | None:
        return getattr(self._tl, "shortlist_event_ids", None)

    @_shortlist_event_ids.setter
    def _shortlist_event_ids(self, val: list[int] | None) -> None:
        self._tl.shortlist_event_ids = val

    @property
    def _shortlist_run_probs(self) -> dict[int, float]:
        return getattr(self._tl, "shortlist_run_probs", {})

    @_shortlist_run_probs.setter
    def _shortlist_run_probs(self, val: dict[int, float]) -> None:
        self._tl.shortlist_run_probs = val

    @property
    def _shortlist_truncated_count(self) -> int:
        return int(getattr(self._tl, "shortlist_truncated_count", 0))

    @_shortlist_truncated_count.setter
    def _shortlist_truncated_count(self, val: int) -> None:
        self._tl.shortlist_truncated_count = int(val)

    @property
    def _shortlist_max_prob(self) -> float | None:
        return getattr(self._tl, "shortlist_max_prob", None)

    @_shortlist_max_prob.setter
    def _shortlist_max_prob(self, val: float | None) -> None:
        self._tl.shortlist_max_prob = val

    def consume_shortlist(self) -> ShortlistSnapshot | None:
        """Pop and return the thread-local shortlist as an explicit `ShortlistSnapshot`, if present."""
        ids = self._shortlist_event_ids
        if ids is None:
            return None
        snap = ShortlistSnapshot(
            event_ids=list(ids),
            run_probs=dict(self._shortlist_run_probs),
            truncated_count=self._shortlist_truncated_count,
            max_prob=self._shortlist_max_prob,
        )
        self._shortlist_event_ids = None
        self._shortlist_run_probs = {}
        self._shortlist_truncated_count = 0
        self._shortlist_max_prob = None
        return snap

    def ingest_event(
        self,
        run_id: int,
        kind: EventKind,
        content: str,
        *,
        tool_name: str | None = None,
        created_at: float | None = None,
        link_to_ram: bool = True,
    ) -> tuple[Event, IntrinsicAxes, list[GraphEdge]]:
        """Persist raw event immutably to Disk, classify on Layer 1, and link into RAM graph."""
        out = self.ingest_run_events(
            run_id,
            [(kind, content, tool_name, created_at)],
            link_to_ram=link_to_ram,
        )
        return out[0]

    def ingest_run_events(
        self,
        run_id: int,
        items: list[tuple[EventKind, str, str | None, float | None]],
        *,
        link_to_ram: bool = True,
    ) -> list[tuple[Event, IntrinsicAxes, list[GraphEdge]]]:
        """Batch write-back for all events in a single Run."""
        return ingest_run_events(
            self.store, self.provider, self.config, run_id, items, link_to_ram=link_to_ram
        )

    @staticmethod
    def _classify_tool_unit_deterministic(event: Event) -> IntrinsicAxes:
        return classify_tool_unit_deterministic(event)

    def _classify_intrinsic(
        self,
        event: Event,
        recent_ram: list[tuple[Event, IntrinsicAxes]],
    ) -> IntrinsicAxes:
        return classify_intrinsic_batch(self.provider, self.config, [event], recent_ram)[0]

    def _classify_intrinsic_batch(
        self,
        events: list[Event],
        recent_ram: list[tuple[Event, IntrinsicAxes]],
    ) -> list[IntrinsicAxes]:
        return classify_intrinsic_batch(self.provider, self.config, events, recent_ram)

    def _select_link_candidates(
        self,
        new_event: Event,
        ram_items: list[tuple[Event, IntrinsicAxes]],
    ) -> list[tuple[Event, IntrinsicAxes]]:
        return select_link_candidates(self.store, self.config, new_event, ram_items)

    def _link_against_ram(
        self,
        new_event: Event,
        new_axes: IntrinsicAxes,
        ram_items: list[tuple[Event, IntrinsicAxes]],
    ) -> list[GraphEdge]:
        return link_batch_against_ram(
            self.store, self.provider, self.config, [(new_event, new_axes)], ram_items
        )

    def _link_batch_against_ram(
        self,
        new_items: list[tuple[Event, IntrinsicAxes]],
        ram_before: list[tuple[Event, IntrinsicAxes]],
    ) -> list[GraphEdge]:
        return link_batch_against_ram(self.store, self.provider, self.config, new_items, ram_before)

    def _deterministic_scaffolding_edges(
        self,
        new_event: Event,
        ram_items: list[tuple[Event, IntrinsicAxes]],
    ) -> list[GraphEdge]:
        return deterministic_scaffolding_edges(new_event, ram_items)

    def assemble_l1(
        self,
        prompt: str,
        *,
        budget_tokens: int | None = None,
        explicit_recall_ids: list[int] | None = None,
        mutate_ram: bool = False,
        shortlist: ShortlistSnapshot | None = None,
    ) -> L1Context:
        """Just-in-time construction of the L1 Cache for one Run."""
        return assemble_l1(
            self,
            prompt,
            budget_tokens=budget_tokens,
            explicit_recall_ids=explicit_recall_ids,
            mutate_ram=mutate_ram,
            shortlist=shortlist,
        )

    def _score_ram_for_prompt(
        self,
        prompt: str,
        active_ram: list[tuple[Event, IntrinsicAxes]],
        *,
        header_by_run: dict[int, str] | None = None,
    ) -> dict[int, PromptRelevance]:
        return score_ram_for_prompt(self.provider, prompt, active_ram, header_by_run=header_by_run)

    def evict_ram_if_needed(self, current_run_id: int) -> list[int]:
        """Evict stale scaffolding and lowest-value items from RAM to Disk-only."""
        return evict_ram_if_needed(self.store, self.config, current_run_id)

    def page_directory_shortlist(
        self,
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
        return page_directory_shortlist(
            self,
            prompt,
            top_k_runs=top_k_runs,
            max_adaptive_runs=max_adaptive_runs,
            adaptive_high_prob=adaptive_high_prob,
            max_promoted_events=max_promoted_events,
            min_prob=min_prob,
            include_assistant_snippets=include_assistant_snippets,
            assistant_snippet_chars=assistant_snippet_chars,
            max_chunk_tokens=max_chunk_tokens,
            mutate_ram=mutate_ram,
            allowed_run_ids=allowed_run_ids,
        )

    def hierarchical_page_directory_shortlist(
        self,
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
        return hierarchical_page_directory_shortlist(
            self,
            prompt,
            top_k_runs=top_k_runs,
            max_promoted_events=max_promoted_events,
            min_prob=min_prob,
            epoch_size=epoch_size,
            top_k_epochs=top_k_epochs,
            epoch_min_prob=epoch_min_prob,
            hierarchical_min_runs=hierarchical_min_runs,
            include_assistant_snippets=include_assistant_snippets,
            assistant_snippet_chars=assistant_snippet_chars,
            max_chunk_tokens=max_chunk_tokens,
            mutate_ram=mutate_ram,
        )

    def hybrid_page_directory_shortlist(
        self,
        prompt: str,
        *,
        embed_fn: object,
        embedding_model: str = "openai/text-embedding-3-small",
        dense_top_k: int = 40,
        fts_top_k: int = 15,
        recent_k: int | None = None,
        embed_batch_size: int = 128,
        top_k_runs: int = 6,
        max_adaptive_runs: int | None = None,
        adaptive_high_prob: float | None = None,
        max_promoted_events: int = 120,
        min_prob: float = 0.15,
        include_assistant_snippets: bool = True,
        assistant_snippet_chars: int = 220,
        max_chunk_tokens: int = 55_000,
        mutate_ram: bool = False,
    ) -> list[tuple[int, float]]:
        return hybrid_page_directory_shortlist(
            self,
            prompt,
            embed_fn=embed_fn,
            embedding_model=embedding_model,
            dense_top_k=dense_top_k,
            fts_top_k=fts_top_k,
            recent_k=recent_k,
            embed_batch_size=embed_batch_size,
            top_k_runs=top_k_runs,
            max_adaptive_runs=max_adaptive_runs,
            adaptive_high_prob=adaptive_high_prob,
            max_promoted_events=max_promoted_events,
            min_prob=min_prob,
            include_assistant_snippets=include_assistant_snippets,
            assistant_snippet_chars=assistant_snippet_chars,
            max_chunk_tokens=max_chunk_tokens,
            mutate_ram=mutate_ram,
        )

    def recall(self, event_ids: list[int], *, promote_ram: bool = False) -> list[Event]:
        """Explicit page-in tool: returns exact VERBATIM events from Disk."""
        events = self.store.get_events(event_ids)
        if events and promote_ram and not self.store.read_only:
            next_run = self.store.latest_run_id() + 1
            self.store.touch_access([e.id for e in events], run_id=next_run)
        return events

    def search_disk_pointers(
        self,
        query: str,
        limit: int = 10,
        *,
        embed_fn: object | None = None,
        embedding_model: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        chronological: bool = False,
    ) -> list[str]:
        """Cold Disk page-fault search returning deterministic POINTER handles."""
        return search_disk_pointers(
            self.store,
            query,
            limit=limit,
            embed_fn=embed_fn,
            embedding_model=embedding_model,
            date_from=date_from,
            date_to=date_to,
            chronological=chronological,
        )
