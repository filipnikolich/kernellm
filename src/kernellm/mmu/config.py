"""Configuration, criteria tables, and deterministic helpers for the Cognitive MMU."""

from __future__ import annotations

from dataclasses import dataclass

from ..decisions.base import DecisionProvider
from ..models import AuthorityKind, EdgeRelation, EpistemicKind, ScopeKind


@dataclass
class MMUConfig:
    """Policy thresholds for RAM residency, causal graph linking, and L1 Cache assembly."""

    l1_budget_tokens: int = 10_000
    packing_mode: str = "budget_fill"
    recent_k: int = 5
    constraint_top_k: int = 8
    max_adaptive_runs: int = 14
    adaptive_high_prob: float = 0.55
    use_chunk_embeddings: bool = True

    max_ram_items: int = 120
    max_link_candidates: int = 20
    edge_threshold: float = 0.65
    supersede_threshold: float = 0.85
    supersede_mode: str = "annotate_pointer"

    constrains_verbatim_threshold: float = 0.55
    continues_verbatim_threshold: float = 0.70
    referenced_verbatim_threshold: float = 0.72
    pointer_threshold: float = 0.35

    reconstructible_demote_threshold: float = 0.85
    reconstructible_demote_min_tokens: int = 120
    scaffolding_skip_link_threshold: float = 0.80
    layer1_batch_size: int = 24
    max_recent_tool_units_in_ram: int = 6

    low_confidence_threshold: float = 0.60
    low_dir_confidence_threshold: float = 0.55
    disk_page_fault_limit: int = 5

    l1_pointer_promote_threshold: float = 0.28
    l1_fill_ratio: float = 0.78
    cache_line_radius: int = 0
    l1_ram_fill_min_rel: float = 0.22
    propagate_run_headers: bool = True

    zero_silent_drops: bool = True
    zero_drop_min_run_prob: float = 0.45
    zero_drop_min_event_rel: float = 0.10
    max_fallback_pointers: int = 24

    dependency_verbatim_max_tokens: int = 250

    def __post_init__(self) -> None:
        if self.packing_mode not in {"relevance_first", "budget_fill"}:
            raise ValueError(
                f"Invalid packing_mode {self.packing_mode!r}; "
                "expected 'relevance_first' or 'budget_fill'."
            )


def _extract_run_header(trigger: str | None) -> str:
    """Deterministically extract a leading bracketed metadata tag (e.g. `[Batch 4 | Date: ...]`)."""
    if not trigger:
        return ""
    s = trigger.strip()
    if not s.startswith("["):
        return ""
    end = s.find("]")
    if end == -1 or end > 160:
        return ""
    return s[: end + 1]


def provider_batch_limits(
    provider: DecisionProvider,
    *,
    default_events: int = 90,
    default_tokens: int = 55_000,
    default_dir_items: int = 120,
    default_dir_tokens: int = 55_000,
) -> tuple[int, int, int, int]:
    """Read optional batch-sizing limits from the provider with safe defaults."""
    max_events = int(getattr(provider, "max_batch_events", default_events))
    max_tokens = int(getattr(provider, "max_batch_tokens", default_tokens))
    max_dir_items = int(getattr(provider, "max_dir_items", default_dir_items))
    max_dir_tokens = int(getattr(provider, "max_dir_tokens", default_dir_tokens))
    return max_events, max_tokens, max_dir_items, max_dir_tokens


EPISTEMIC_CRITERIA: dict[str, str] = {
    EpistemicKind.DECISION.value: (
        "Locks in a decision, architectural choice, requirement, invariant, or rule."
    ),
    EpistemicKind.REJECTION.value: (
        "Rejects an approach, bans a pattern, or states a negative constraint ('do not do X')."
    ),
    EpistemicKind.CORRECTION.value: (
        "Corrects an earlier claim, assumption, mistake, or changes direction."
    ),
    EpistemicKind.FACT.value: (
        "States an observed fact, measurement, benchmark, error root cause, or ground truth."
    ),
    EpistemicKind.OPEN_THREAD.value: (
        "Raises an unresolved question, dilemma, TODO, or open design blocker."
    ),
    EpistemicKind.MUTATION.value: (
        "Performs a real state-changing side effect (file edit, migration, commit, deploy)."
    ),
    EpistemicKind.SCAFFOLDING.value: (
        "Ephemeral exploration, file read, search output, verbose log, or intermediate step."
    ),
}

AUTHORITY_CRITERIA: dict[str, str] = {
    AuthorityKind.USER_EXPLICIT.value: "Directly stated or mandated by the human user.",
    AuthorityKind.USER_CONFIRMED.value: "Proposed by the agent and explicitly confirmed by the user.",
    AuthorityKind.WORLD_VERIFIED.value: "Verified objectively by a tool, test, compiler, or formal checker.",
    AuthorityKind.AGENT_UNCONFIRMED.value: (
        "Agent hypothesis, suggestion, or output not yet confirmed by the user or an objective tool."
    ),
}

SCOPE_CRITERIA: dict[str, str] = {
    ScopeKind.GLOBAL.value: "Applies globally across the whole project, system, or user workflow.",
    ScopeKind.SUBSYSTEM.value: "Applies to a specific subsystem, module, or recurring topic.",
    ScopeKind.LOCAL.value: "Applies only to the immediate local step or single command.",
}

LINK_RELATION_SPECS: dict[EdgeRelation, tuple[str, str, str]] = {
    EdgeRelation.SUPERSEDES: (
        "Does new event {src} explicitly invalidate, retract, or replace the SAME decision or rule in {dst}?",
        "New event directly cancels or replaces the prior decision/constraint so the old one is no longer valid.",
        "Prior event is historical evidence/findings or merely an earlier step before a progress update.",
    ),
    EdgeRelation.RESOLVES: (
        "Does new event {src} resolve or answer the open question/problem in {dst}?",
        "New event closes or settles the unresolved thread/blocker in the prior event.",
        "Prior event was not an open issue or remains unresolved.",
    ),
    EdgeRelation.DEPENDS_ON: (
        "Does new event {src} logically depend on or derive its justification from {dst}?",
        "Understanding or validating {src} requires the decision, constraint, or evidence in {dst}.",
        "{src} stands without requiring {dst}.",
    ),
    EdgeRelation.CONTRADICTS: (
        "Does new event {src} contradict or violate {dst} WITHOUT explicitly superseding it?",
        "Unresolved conflict or tension between {src} and {dst}.",
        "Compatible, unrelated, or cleanly superseded.",
    ),
    EdgeRelation.CONTINUES: (
        "Does new event {src} directly continue the same work thread or episode as {dst}?",
        "Same task thread or direct next step.",
        "Unrelated topic or separate thread.",
    ),
    EdgeRelation.DEAD_END_OF: (
        "Does new event {src} mark {dst} as a failed attempt or dead-end approach?",
        "{src} proves {dst} failed or was abandoned.",
        "Not a dead-end marker for {dst}.",
    ),
}
