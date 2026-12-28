"""Layer-3 prompt relevance scoring and optional budget-fill headroom helpers."""

from __future__ import annotations

from ..decisions.base import DecisionProvider, NoulResult, NoulSpec, QuestionSpec
from ..entities import estimate_tokens, extract_entities, render_pointer
from ..models import Event, IntrinsicAxes, L1Entry, L1Mode, PromptRelevance
from .config import MMUConfig, provider_batch_limits

CandidateEntry = tuple[float, L1Mode, list[str], Event, IntrinsicAxes | None, PromptRelevance | None]


def is_demotable_scaffolding(config: MMUConfig, ev: Event, ax: IntrinsicAxes | None) -> bool:
    return (
        ax is not None
        and ax.reconstructibility >= config.reconstructible_demote_threshold
        and ev.token_count >= config.reconstructible_demote_min_tokens
    )


def score_ram_for_prompt(
    provider: DecisionProvider,
    prompt: str,
    active_ram: list[tuple[Event, IntrinsicAxes]],
    *,
    header_by_run: dict[int, str] | None = None,
) -> dict[int, PromptRelevance]:
    """Layer 3: Score active RAM events against `prompt` in bounded parallel Decision Model passes."""
    if not active_ram:
        return {}

    prompt_ents = extract_entities(prompt)
    out: dict[int, PromptRelevance] = {}
    max_events, max_batch_toks, _, _ = provider_batch_limits(provider)

    base_toks = estimate_tokens(prompt[:3000]) + 200
    batches: list[list[tuple[Event, IntrinsicAxes]]] = []
    cur_b: list[tuple[Event, IntrinsicAxes]] = []
    cur_t = base_toks
    for item in active_ram:
        ev_t = estimate_tokens(item[0].content[:1800]) + 60
        if cur_b and (len(cur_b) >= max_events or cur_t + ev_t > max_batch_toks):
            batches.append(cur_b)
            cur_b = []
            cur_t = base_toks
        cur_b.append(item)
        cur_t += ev_t
    if cur_b:
        batches.append(cur_b)

    for batch_ram in batches:
        lines = ["=== INCOMING USER PROMPT ===", prompt[:3000], "\n=== ACTIVE RAM EVENTS ==="]
        for ev, ax in batch_ram:
            r_hdr = (
                f" {header_by_run[ev.run_id]}"
                if header_by_run and header_by_run.get(ev.run_id)
                else ""
            )
            lines.append(
                f"[{ev.handle} run_{ev.run_id}{r_hdr} {ev.kind.value} role={ax.epistemic_kind.value} "
                f"auth={ax.authority.value} scope={ax.scope.value} entities={ev.entities}]"
            )
            lines.append(ev.content[:1800])
            lines.append("")
        shared_input = "\n".join(lines)

        questions: dict[str, QuestionSpec] = {}
        for ev, ax in batch_ram:
            meta_base = {
                "layer": "read",
                "event_id": str(ev.id),
                "prompt": prompt[:2000],
                "content": ev.content[:1500],
                "epistemic": ax.epistemic_kind.value,
                "scope": ax.scope.value,
                "prompt_entities": ",".join(prompt_ents),
                "content_entities": ",".join(ev.entities),
            }
            questions[f"r_{ev.id}_continues"] = NoulSpec(
                instructions=(
                    f"Does {ev.handle} contain facts, history, preferences, dates, or ongoing work "
                    "directly useful for answering or continuing INCOMING USER PROMPT?"
                ),
                true_criteria=(
                    "Direct continuation, follow-up, or relevant past fact, preference, date, "
                    "entity, or context needed to answer or execute the prompt."
                ),
                false_criteria="Unrelated topic or noise that does not help answer or execute the prompt.",
                metadata={**meta_base, "axis": "continues_work"},
            )
            questions[f"r_{ev.id}_constrains"] = NoulSpec(
                instructions=(
                    f"Does {ev.handle} state a decision, rule, rejection, or correction that constrains "
                    "what the agent may or must do when fulfilling INCOMING USER PROMPT?"
                ),
                true_criteria=(
                    "Ignoring this event risks violating a prior decision, user rule, "
                    "or repeating a rejected approach."
                ),
                false_criteria="Does not constrain or restrict the current run.",
                metadata={**meta_base, "axis": "constrains_run"},
            )
            questions[f"r_{ev.id}_referenced"] = NoulSpec(
                instructions=(
                    f"Does INCOMING USER PROMPT explicitly or implicitly refer to the exact content, "
                    f"file, symbol, or entity in {ev.handle}?"
                ),
                true_criteria="Prompt directly references this event or its specific artifact/entity.",
                false_criteria="Not referenced by the prompt.",
                metadata={**meta_base, "axis": "directly_referenced"},
            )

        answers = provider.evaluate(shared_input, questions)
        for ev, _ in batch_ram:
            c_ans = answers[f"r_{ev.id}_continues"]
            k_ans = answers[f"r_{ev.id}_constrains"]
            d_ans = answers[f"r_{ev.id}_referenced"]
            if not (
                isinstance(c_ans, NoulResult)
                and isinstance(k_ans, NoulResult)
                and isinstance(d_ans, NoulResult)
            ):
                raise TypeError(f"Expected NoulResult for relevance scoring of event {ev.id}")
            out[ev.id] = PromptRelevance(
                event_id=ev.id,
                continues_work=c_ans.probability,
                constrains_run=k_ans.probability,
                directly_referenced=d_ans.probability,
            )
    return out


def rendered_entry_tokens(mode: str, event_id: int, run_id: int, run_header: str, rendered: str) -> int:
    """Count exact rendered tokens for an L1 entry including its `[MODE evt_id run_id header]` tag."""
    hdr = f" {run_header}" if run_header else ""
    return estimate_tokens(f"[{mode} evt_{event_id} run_{run_id}{hdr}]\n{rendered}")


def _promote_or_append_verbatim(
    packed: list[L1Entry],
    packed_by_id: dict[int, int],
    ev: Event,
    rel: PromptRelevance | None,
    run_header: str,
    reason: str,
    used_tokens: int,
    fill_cap: int,
) -> int:
    v_toks = rendered_entry_tokens("VERBATIM", ev.id, ev.run_id, run_header, ev.content)
    if ev.id in packed_by_id:
        pidx = packed_by_id[ev.id]
        if packed[pidx].mode == "VERBATIM":
            return used_tokens
        delta = v_toks - packed[pidx].token_count
        if used_tokens + delta <= fill_cap:
            packed[pidx] = L1Entry(
                event_id=ev.id,
                run_id=ev.run_id,
                mode="VERBATIM",
                rendered=ev.content,
                token_count=v_toks,
                run_header=run_header,
                reasons=[*packed[pidx].reasons, reason],
                relevance=rel,
            )
            return used_tokens + delta
        return used_tokens
    if used_tokens + v_toks <= fill_cap:
        packed_by_id[ev.id] = len(packed)
        packed.append(
            L1Entry(
                event_id=ev.id,
                run_id=ev.run_id,
                mode="VERBATIM",
                rendered=ev.content,
                token_count=v_toks,
                run_header=run_header,
                reasons=[reason],
                relevance=rel,
            )
        )
        return used_tokens + v_toks
    return used_tokens


def apply_budget_fill(
    config: MMUConfig,
    packed: list[L1Entry],
    used_tokens: int,
    budget: int,
    ranked: list[CandidateEntry],
    eval_ram: list[tuple[Event, IntrinsicAxes]],
    ram_by_id: dict[int, tuple[Event, IntrinsicAxes]],
    superseded_ids: set[int],
    superseded_by: dict[int, int],
    relevance_by_id: dict[int, PromptRelevance],
    header_by_run: dict[int, str],
    trigger_by_run: dict[int, str],
    from_shortlist: bool,
    shortlist_run_probs: dict[int, float],
) -> int:
    """Fill unused L1 headroom in `budget_fill` mode with promoted turns and coverage pointers."""
    fill_cap = int(budget * config.l1_fill_ratio)

    if used_tokens < fill_cap:
        ev_lookup = {item[3].id: (item[3], item[4], item[5]) for item in ranked}
        for idx, entry in enumerate(packed):
            if used_tokens >= fill_cap:
                break
            if entry.mode != "POINTER" or entry.event_id in superseded_ids:
                continue
            ev_obj, ax_obj, rel_obj = ev_lookup[entry.event_id]
            if is_demotable_scaffolding(config, ev_obj, ax_obj):
                continue
            best_rel = (
                max(rel_obj.continues_work, rel_obj.constrains_run, rel_obj.directly_referenced)
                if rel_obj is not None
                else 0.0
            )
            if best_rel < config.l1_pointer_promote_threshold:
                continue
            r_hdr = header_by_run.get(ev_obj.run_id, "")
            v_toks = rendered_entry_tokens("VERBATIM", ev_obj.id, ev_obj.run_id, r_hdr, ev_obj.content)
            delta = v_toks - entry.token_count
            if used_tokens + delta <= fill_cap:
                packed[idx] = L1Entry(
                    event_id=ev_obj.id,
                    run_id=ev_obj.run_id,
                    mode="VERBATIM",
                    rendered=ev_obj.content,
                    token_count=v_toks,
                    run_header=r_hdr,
                    reasons=[*entry.reasons, f"cache_fill_promote={best_rel:.2f}"],
                    relevance=rel_obj,
                )
                used_tokens += delta

    if used_tokens < fill_cap and config.cache_line_radius > 0:
        packed_by_id = {e.event_id: idx for idx, e in enumerate(packed)}
        ram_by_run: dict[int, list[tuple[Event, IntrinsicAxes]]] = {}
        for ev_o, ax_o in eval_ram:
            ram_by_run.setdefault(ev_o.run_id, []).append((ev_o, ax_o))
        for run_evs in ram_by_run.values():
            run_evs.sort(key=lambda pair: pair[0].id)
        for aid in [e.event_id for e in packed if e.mode == "VERBATIM"]:
            if used_tokens >= fill_cap:
                break
            anchor_pair = ram_by_id.get(aid)
            if anchor_pair is None:
                continue
            run_evs = ram_by_run.get(anchor_pair[0].run_id, [])
            pos = next((i for i, (eo, _) in enumerate(run_evs) if eo.id == aid), -1)
            if pos < 0:
                continue
            for offset in range(1, config.cache_line_radius + 1):
                for npos in (pos - offset, pos + offset):
                    if used_tokens >= fill_cap or not (0 <= npos < len(run_evs)):
                        continue
                    nev, nax = run_evs[npos]
                    if nev.id in superseded_ids or is_demotable_scaffolding(config, nev, nax):
                        continue
                    used_tokens = _promote_or_append_verbatim(
                        packed,
                        packed_by_id,
                        nev,
                        relevance_by_id.get(nev.id),
                        header_by_run.get(nev.run_id, ""),
                        f"cache_line_neighbor=evt_{aid}",
                        used_tokens,
                        fill_cap,
                    )

    if used_tokens < fill_cap and config.l1_ram_fill_min_rel < 1.0:
        packed_by_id = {e.event_id: idx for idx, e in enumerate(packed)}
        extra_cands: list[tuple[float, Event, IntrinsicAxes, PromptRelevance]] = []
        for ev_o, ax_o in eval_ram:
            if ev_o.id in superseded_ids or is_demotable_scaffolding(config, ev_o, ax_o):
                continue
            if ev_o.id in packed_by_id and packed[packed_by_id[ev_o.id]].mode == "VERBATIM":
                continue
            rel_o = relevance_by_id.get(ev_o.id)
            if rel_o is None:
                continue
            best_r = max(rel_o.continues_work, rel_o.constrains_run, rel_o.directly_referenced)
            if best_r >= config.l1_ram_fill_min_rel:
                extra_cands.append((best_r, ev_o, ax_o, rel_o))
        extra_cands.sort(key=lambda t: (t[0], t[1].id), reverse=True)
        for best_r, ev_o, _ax_o, rel_o in extra_cands:
            if used_tokens >= fill_cap:
                break
            used_tokens = _promote_or_append_verbatim(
                packed,
                packed_by_id,
                ev_o,
                rel_o,
                header_by_run.get(ev_o.run_id, ""),
                f"ram_headroom_fill={best_r:.2f}",
                used_tokens,
                fill_cap,
            )

    if config.zero_silent_drops and from_shortlist and used_tokens < budget:
        packed_ids = {e.event_id for e in packed}
        rem_cands: list[tuple[float, float, Event, IntrinsicAxes, PromptRelevance | None]] = []
        for ev_o, ax_o in eval_ram:
            if ev_o.id in packed_ids:
                continue
            if ev_o.id in superseded_ids and config.supersede_mode == "mask":
                continue
            rel_o = relevance_by_id.get(ev_o.id)
            best_r = (
                max(rel_o.continues_work, rel_o.constrains_run, rel_o.directly_referenced)
                if rel_o is not None
                else 0.0
            )
            r_prob = shortlist_run_probs.get(ev_o.run_id, 0.0)
            if r_prob < config.zero_drop_min_run_prob and best_r < config.zero_drop_min_event_rel:
                continue
            rem_cands.append((best_r, r_prob, ev_o, ax_o, rel_o))
        rem_cands.sort(key=lambda t: (t[0], t[1], t[2].id), reverse=True)
        emitted_fb = 0
        for best_r, _r_prob, ev_o, ax_o, rel_o in rem_cands:
            if emitted_fb >= config.max_fallback_pointers:
                break
            ptr_text = render_pointer(
                ev_o,
                ax_o,
                superseded_by=superseded_by.get(ev_o.id),
                run_trigger=trigger_by_run.get(ev_o.run_id),
            )
            r_hdr = header_by_run.get(ev_o.run_id, "")
            ptr_toks = rendered_entry_tokens("POINTER", ev_o.id, ev_o.run_id, r_hdr, ptr_text)
            if used_tokens + ptr_toks > budget:
                continue
            packed.append(
                L1Entry(
                    event_id=ev_o.id,
                    run_id=ev_o.run_id,
                    mode="POINTER",
                    rendered=ptr_text,
                    token_count=ptr_toks,
                    run_header=r_hdr,
                    reasons=[f"shortlist_pointer_coverage={best_r:.2f}"],
                    relevance=rel_o,
                )
            )
            used_tokens += ptr_toks
            emitted_fb += 1

    return used_tokens
