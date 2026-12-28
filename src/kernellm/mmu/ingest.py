"""Write path for the Cognitive MMU: Layer 1 classification, Layer 2 causal linking, RAM eviction."""

from __future__ import annotations

import time

from ..decisions.base import (
    ChoiceResult,
    ChoiceSpec,
    DecisionProvider,
    NoulResult,
    NoulSpec,
    QuestionSpec,
)
from ..entities import estimate_tokens, extract_entities
from ..models import (
    AuthorityKind,
    EdgeRelation,
    EpistemicKind,
    Event,
    EventKind,
    GraphEdge,
    IntrinsicAxes,
    ScopeKind,
)
from ..store import KernelStore
from .config import (
    AUTHORITY_CRITERIA,
    EPISTEMIC_CRITERIA,
    LINK_RELATION_SPECS,
    SCOPE_CRITERIA,
    MMUConfig,
)
from .eviction import evict_ram_if_needed


def classify_tool_unit_deterministic(event: Event) -> IntrinsicAxes:
    """Zero-cost deterministic Layer-1 classification for TOOL_UNIT events."""
    tool = (event.tool_name or "").lower()
    is_mutation = any(k in tool for k in ("edit", "write", "patch", "commit", "deploy", "delete"))
    epistemic = EpistemicKind.MUTATION if is_mutation else EpistemicKind.SCAFFOLDING
    return IntrinsicAxes(
        event_id=event.id,
        epistemic_kind=epistemic,
        epistemic_probs={epistemic.value: 1.0},
        authority=AuthorityKind.AGENT_UNCONFIRMED,
        authority_probs={AuthorityKind.AGENT_UNCONFIRMED.value: 1.0},
        scope=ScopeKind.LOCAL,
        scope_probs={ScopeKind.LOCAL.value: 1.0},
        reconstructibility=0.72 if is_mutation else 0.96,
        state_delta=0.80 if is_mutation else 0.30,
        in_ram=True,
        last_accessed_run=event.run_id,
        access_count=1,
    )


def _fallback_axes(event: Event) -> IntrinsicAxes:
    fallback_auth = (
        AuthorityKind.USER_EXPLICIT
        if event.kind == EventKind.USER_MESSAGE
        else AuthorityKind.AGENT_UNCONFIRMED
    )
    return IntrinsicAxes(
        event_id=event.id,
        epistemic_kind=EpistemicKind.FACT,
        epistemic_probs={EpistemicKind.FACT.value: 1.0},
        authority=fallback_auth,
        authority_probs={fallback_auth.value: 1.0},
        scope=ScopeKind.LOCAL,
        scope_probs={ScopeKind.LOCAL.value: 1.0},
        reconstructibility=0.5,
        state_delta=0.5,
        in_ram=True,
        last_accessed_run=event.run_id,
        access_count=1,
    )


def deterministic_scaffolding_edges(
    new_event: Event,
    ram_items: list[tuple[Event, IntrinsicAxes]],
) -> list[GraphEdge]:
    """Deterministic SUPERSEDES edge when a tool re-reads or re-searches the same entity."""
    if not new_event.tool_name or not new_event.entities:
        return []
    new_ents = {e for e in new_event.entities if not e.startswith("tool:")}
    if not new_ents:
        return []
    now = time.time()
    for prev_ev, _ in reversed(ram_items):
        if prev_ev.tool_name != new_event.tool_name:
            continue
        prev_ents = {e for e in prev_ev.entities if not e.startswith("tool:")}
        if new_ents & prev_ents:
            return [
                GraphEdge(
                    src_id=new_event.id,
                    dst_id=prev_ev.id,
                    relation=EdgeRelation.SUPERSEDES,
                    probability=0.95,
                    confidence=0.95,
                    created_at=now,
                )
            ]
    return []


def classify_intrinsic_batch(
    provider: DecisionProvider,
    config: MMUConfig,
    events: list[Event],
    recent_ram: list[tuple[Event, IntrinsicAxes]],
) -> list[IntrinsicAxes]:
    """Layer 1: Classify one or more events on all 5 intrinsic axes in batched forward passes."""
    if not events:
        return []

    out: list[IntrinsicAxes] = []
    chunk_size = max(1, config.layer1_batch_size)
    single_mode = len(events) == 1
    body_limit = 4000 if single_mode else 1400

    for start in range(0, len(events), chunk_size):
        chunk = events[start : start + chunk_size]
        lines = ["=== RECENT PRIOR CONTEXT (for provenance/novelty only) ==="]
        for prev_ev, _ in recent_ram:
            snippet = prev_ev.content[:220].replace("\n", " ")
            lines.append(f"[{prev_ev.handle} {prev_ev.kind.value}] {snippet}")
        lines.append("\n=== TARGET EVENTS TO CLASSIFY ===")
        for ev in chunk:
            lines.append(
                f"[{ev.handle} kind={ev.kind.value} tool={ev.tool_name or 'none'} "
                f"tokens={ev.token_count} entities={ev.entities[:8]}]"
            )
            lines.append(ev.content[:body_limit])
            lines.append("")
        shared_input = "\n".join(lines)

        questions: dict[str, QuestionSpec] = {}
        for ev in chunk:
            base_meta = {
                "layer": "intrinsic",
                "event_kind": ev.kind.value,
                "tool_name": ev.tool_name or "",
                "content": ev.content[:1500],
            }
            p = f"ev_{ev.id}_"
            questions[p + "epistemic_kind"] = ChoiceSpec(
                instructions=f"Classify the primary epistemic/operational role of {ev.handle}.",
                criteria=EPISTEMIC_CRITERIA,
                metadata=base_meta,
            )
            questions[p + "authority"] = ChoiceSpec(
                instructions=f"Classify the epistemic authority/provenance of {ev.handle}.",
                criteria=AUTHORITY_CRITERIA,
                metadata=base_meta,
            )
            questions[p + "scope"] = ChoiceSpec(
                instructions=f"Classify the blast radius / scope of {ev.handle}.",
                criteria=SCOPE_CRITERIA,
                metadata=base_meta,
            )
            questions[p + "reconstructibility"] = NoulSpec(
                instructions=(
                    f"Can the information in {ev.handle} be easily re-obtained from files, "
                    "repositories, or tools on disk if dropped from active memory?"
                ),
                true_criteria="Easily reconstructible (e.g. raw file read, ls, grep, repeatable command output).",
                false_criteria="Not stored on disk (e.g. user intent, rationale, rejected idea, verbal decision).",
                metadata=base_meta,
            )
            questions[p + "state_delta"] = NoulSpec(
                instructions=(
                    f"Does {ev.handle} meaningfully change the working state, constraints, "
                    "or understanding compared to prior context?"
                ),
                true_criteria="Introduces new decision, fact, mutation, question, or constraint.",
                false_criteria="Trivial acknowledgement, duplicate read, or redundant chatter.",
                metadata=base_meta,
            )

        answers = provider.evaluate(shared_input, questions)
        for ev in chunk:
            p = f"ev_{ev.id}_"
            ep_ans = answers[p + "epistemic_kind"]
            au_ans = answers[p + "authority"]
            sc_ans = answers[p + "scope"]
            rc_ans = answers[p + "reconstructibility"]
            sd_ans = answers[p + "state_delta"]
            if not (
                isinstance(ep_ans, ChoiceResult)
                and isinstance(au_ans, ChoiceResult)
                and isinstance(sc_ans, ChoiceResult)
                and isinstance(rc_ans, NoulResult)
                and isinstance(sd_ans, NoulResult)
            ):
                raise TypeError(f"Unexpected decision result types for event {ev.id}")

            authority = AuthorityKind(au_ans.choice)
            if ev.kind == EventKind.USER_MESSAGE:
                authority = AuthorityKind.USER_EXPLICIT
            elif authority == AuthorityKind.USER_EXPLICIT:
                authority = (
                    AuthorityKind.WORLD_VERIFIED
                    if ev.kind == EventKind.TOOL_UNIT
                    else AuthorityKind.AGENT_UNCONFIRMED
                )

            out.append(
                IntrinsicAxes(
                    event_id=ev.id,
                    epistemic_kind=EpistemicKind(ep_ans.choice),
                    epistemic_probs=ep_ans.probabilities,
                    authority=authority,
                    authority_probs=au_ans.probabilities,
                    scope=ScopeKind(sc_ans.choice),
                    scope_probs=sc_ans.probabilities,
                    reconstructibility=rc_ans.probability,
                    state_delta=sd_ans.probability,
                    in_ram=True,
                    last_accessed_run=ev.run_id,
                    access_count=1,
                )
            )
    return out


def select_link_candidates(
    store: KernelStore,
    config: MMUConfig,
    new_event: Event,
    ram_items: list[tuple[Event, IntrinsicAxes]],
) -> list[tuple[Event, IntrinsicAxes]]:
    """Deterministically shortlist active semantic RAM events to compare against `new_event`."""
    superseded = store.get_superseded_ids(config.supersede_threshold)
    new_ents = set(new_event.entities)
    scored: list[tuple[float, tuple[Event, IntrinsicAxes]]] = []
    total = len(ram_items)

    for idx, (ev, ax) in enumerate(ram_items):
        if ev.id == new_event.id or ev.id in superseded or ev.kind == EventKind.TOOL_UNIT:
            continue
        score = (idx + 1) / max(1, total)
        if new_ents and (new_ents & set(ev.entities)):
            score += 2.0
        if new_event.tool_name and ev.tool_name == new_event.tool_name:
            score += 1.0
        if ax.epistemic_kind in {
            EpistemicKind.DECISION,
            EpistemicKind.REJECTION,
            EpistemicKind.CORRECTION,
            EpistemicKind.OPEN_THREAD,
        }:
            score += 1.2
        scored.append((score, (ev, ax)))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen = [pair for _, pair in scored[: config.max_link_candidates]]
    chosen.sort(key=lambda pair: pair[0].id)
    return chosen


def link_batch_against_ram(
    store: KernelStore,
    provider: DecisionProvider,
    config: MMUConfig,
    new_items: list[tuple[Event, IntrinsicAxes]],
    ram_before: list[tuple[Event, IntrinsicAxes]],
) -> list[GraphEdge]:
    """Layer 2: Evaluate causal Event <-> Event edges for one or more new events in one parallel pass."""
    if not new_items or not ram_before:
        return []

    cand_map: dict[int, tuple[Event, IntrinsicAxes]] = {}
    for ev, _ in new_items:
        for cev, cax in select_link_candidates(store, config, ev, ram_before):
            cand_map[cev.id] = (cev, cax)
    candidates = sorted(cand_map.values(), key=lambda pair: pair[0].id)[: config.max_link_candidates]
    if not candidates:
        return []

    single_mode = len(new_items) == 1
    src_limit = 2500 if single_mode else 1500
    dst_limit = 1200 if single_mode else 900

    lines = ["=== NEW EVENTS FROM CURRENT RUN (SRC) ==="]
    for ev, ax in new_items:
        lines.append(
            f"[{ev.handle} run_{ev.run_id} {ev.kind.value} role={ax.epistemic_kind.value} "
            f"entities={ev.entities[:8]}]"
        )
        lines.append(ev.content[:src_limit])
        lines.append("")
    lines.append("=== CANDIDATE PRIOR RAM EVENTS (DST) ===")
    for ev, ax in candidates:
        lines.append(
            f"[{ev.handle} run_{ev.run_id} {ev.kind.value} role={ax.epistemic_kind.value} "
            f"auth={ax.authority.value} entities={ev.entities[:8]}]"
        )
        lines.append(ev.content[:dst_limit])
        lines.append("")
    shared_input = "\n".join(lines)

    questions: dict[str, QuestionSpec] = {}
    key_map: dict[str, tuple[int, int, EdgeRelation]] = {}
    for src_ev, _ in new_items:
        for dst_ev, dst_ax in candidates:
            for rel, (tmpl, t_crit, f_crit) in LINK_RELATION_SPECS.items():
                if (
                    rel == EdgeRelation.RESOLVES
                    and dst_ax.epistemic_kind != EpistemicKind.OPEN_THREAD
                    and "?" not in dst_ev.content
                ):
                    continue
                qid = f"b_{src_ev.id}_{dst_ev.id}_{rel.value}"
                key_map[qid] = (src_ev.id, dst_ev.id, rel)
                questions[qid] = NoulSpec(
                    instructions=tmpl.format(src=src_ev.handle, dst=dst_ev.handle),
                    true_criteria=t_crit.format(src=src_ev.handle, dst=dst_ev.handle),
                    false_criteria=f_crit.format(src=src_ev.handle, dst=dst_ev.handle),
                    metadata={
                        "layer": "link",
                        "relation": rel.value,
                        "src_content": src_ev.content[:1200],
                        "dst_content": dst_ev.content[:1200],
                        "src_tool": src_ev.tool_name or "",
                        "dst_tool": dst_ev.tool_name or "",
                        "src_entities": ",".join(src_ev.entities),
                        "dst_entities": ",".join(dst_ev.entities),
                        "dst_epistemic": dst_ax.epistemic_kind.value,
                    },
                )

    if not questions:
        return []

    answers = provider.evaluate(shared_input, questions)
    now = time.time()
    edges: list[GraphEdge] = []
    for qid, ans in answers.items():
        if not isinstance(ans, NoulResult):
            raise TypeError(f"Expected NoulResult for edge question {qid}, got {type(ans).__name__}")
        if ans.probability >= config.edge_threshold:
            src_id, dst_id, rel = key_map[qid]
            edges.append(
                GraphEdge(
                    src_id=src_id,
                    dst_id=dst_id,
                    relation=rel,
                    probability=ans.probability,
                    confidence=ans.confidence,
                    created_at=now,
                )
            )
    return edges


def ingest_run_events(
    store: KernelStore,
    provider: DecisionProvider,
    config: MMUConfig,
    run_id: int,
    items: list[tuple[EventKind, str, str | None, float | None]],
    *,
    link_to_ram: bool = True,
) -> list[tuple[Event, IntrinsicAxes, list[GraphEdge]]]:
    """Atomically append Run events to Disk with Layer-1 intrinsic axes and Layer-2 causal edges."""
    if not items:
        return []

    ram_before = store.get_ram_items()
    now_ts = time.time()
    staged: list[Event] = [
        Event(
            id=-(idx + 1),
            run_id=run_id,
            kind=kind,
            content=content,
            tool_name=tool_name,
            entities=extract_entities(content, tool_name=tool_name),
            token_count=estimate_tokens(content),
            created_at=created_at if created_at is not None else now_ts,
        )
        for idx, (kind, content, tool_name, created_at) in enumerate(items)
    ]

    semantic_staged = [ev for ev in staged if ev.kind != EventKind.TOOL_UNIT]
    semantic_axes_map: dict[int, IntrinsicAxes] = {}
    if semantic_staged:
        try:
            sem_axes = classify_intrinsic_batch(
                provider, config, semantic_staged, recent_ram=ram_before[-5:]
            )
            semantic_axes_map = {ax.event_id: ax for ax in sem_axes}
        except Exception:
            semantic_axes_map = {}

    staged_axes: list[IntrinsicAxes] = []
    for st_ev in staged:
        if st_ev.id in semantic_axes_map:
            staged_axes.append(semantic_axes_map[st_ev.id])
        elif st_ev.kind == EventKind.TOOL_UNIT:
            staged_axes.append(classify_tool_unit_deterministic(st_ev))
        else:
            staged_axes.append(_fallback_axes(st_ev))

    staged_edges: list[GraphEdge] = []
    working_ram = list(ram_before)
    substantive_batch: list[tuple[Event, IntrinsicAxes]] = []
    if link_to_ram and (working_ram or len(staged) > 1):
        for st_ev, st_ax in zip(staged, staged_axes):
            if st_ev.kind == EventKind.TOOL_UNIT:
                staged_edges.extend(deterministic_scaffolding_edges(st_ev, working_ram))
            else:
                substantive_batch.append((st_ev, st_ax))
            working_ram.append((st_ev, st_ax))
        if substantive_batch and ram_before:
            try:
                staged_edges.extend(
                    link_batch_against_ram(store, provider, config, substantive_batch, ram_before)
                )
            except Exception:
                pass

    events: list[Event] = []
    axes_list: list[IntrinsicAxes] = []
    id_map: dict[int, int] = {}
    edges_by_src: dict[int, list[GraphEdge]] = {}

    with store.batch():
        for st_ev, st_ax, (kind, content, tool_name, created_at) in zip(staged, staged_axes, items):
            ev = store.append_event(
                run_id=run_id,
                kind=kind,
                content=content,
                tool_name=tool_name,
                created_at=created_at,
            )
            id_map[st_ev.id] = ev.id
            events.append(ev)
            edges_by_src[ev.id] = []
            real_ax = st_ax.model_copy(update={"event_id": ev.id})
            store.save_axes(real_ax)
            axes_list.append(real_ax)
        for edge in staged_edges:
            real_src = id_map.get(edge.src_id, edge.src_id)
            real_dst = id_map.get(edge.dst_id, edge.dst_id)
            real_edge = edge.model_copy(update={"src_id": real_src, "dst_id": real_dst})
            store.add_edge(real_edge)
            if real_src in edges_by_src:
                edges_by_src[real_src].append(real_edge)

    results = [(ev, ax, edges_by_src[ev.id]) for ev, ax in zip(events, axes_list)]
    evict_ram_if_needed(store, config, current_run_id=run_id)
    return results
