"""Multi-signal Selective Relevance Gate and injection block renderer for mid-run L1 steering."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

from ..entities import estimate_tokens, extract_event_refs
from .models import (
    BRAIN_CONTROL_SOURCES,
    DEFAULT_STEERING_THRESHOLD,
    GENERIC_BASENAMES,
    MAX_SINGLE_ITEM_CHARS,
    ActiveRunProfile,
    SteeringCandidate,
    SteeringVerdict,
    extract_domain_keywords,
    extract_file_paths,
    extract_focus_symbols,
    parse_steering_metadata,
)


class SelectiveRelevanceGate:
    """Multi-signal relevance gate ensuring only directly pertinent updates enter active L1."""

    def __init__(
        self,
        *,
        threshold: float = DEFAULT_STEERING_THRESHOLD,
        decision_scorer: Callable[[ActiveRunProfile, SteeringCandidate], float | None] | None = None,
    ) -> None:
        self.threshold = max(0.15, min(0.95, float(threshold)))
        self.decision_scorer = decision_scorer

    def evaluate(
        self,
        profile: ActiveRunProfile,
        candidate: SteeringCandidate,
        *,
        superseded_ids: set[int] | None = None,
        delivery_channel: str = "pre_invocation_hook",
    ) -> SteeringVerdict:
        now = time.time()
        sup_set = superseded_ids or set()
        toks = candidate.token_count or estimate_tokens(candidate.content)
        parsed = parse_steering_metadata(candidate.content)
        body = str(parsed["body"] or candidate.content).strip()
        preview = body.replace("\n", " ")[:220]

        def _verdict(
            decision: str,
            score: float,
            signals: list[str],
            filter_reason: str | None = None,
            eff_thresh: float | None = None,
        ) -> SteeringVerdict:
            return SteeringVerdict(
                event_id=candidate.event_id,
                source_run_id=candidate.source_run_id,
                target_run_id=profile.run_id,
                target_core=profile.core_name,
                decision=decision,
                score=max(0.0, min(1.0, score)),
                threshold=eff_thresh if eff_thresh is not None else self.threshold,
                priority=candidate.priority,
                epistemic_kind=candidate.epistemic_kind,
                scope=candidate.scope,
                matched_signals=signals,
                filter_reason=filter_reason,
                preview=preview,
                content=candidate.content,
                token_count=toks,
                delivery_channel=delivery_channel,
                evaluated_at=now,
                authority=candidate.authority,
                source_core=candidate.source_core,
                event_kind=candidate.event_kind,
                tool_name=candidate.tool_name,
            )

        if candidate.event_id in profile.delivered_event_ids:
            return _verdict("FILTER", 0.0, [], "already_delivered")
        if candidate.event_id in sup_set:
            return _verdict("FILTER", 0.0, [], "superseded")
        if candidate.source_run_id == profile.run_id and not parsed["is_explicit_steer"]:
            return _verdict("FILTER", 0.0, [], "self_originated")

        if (
            candidate.source_core
            and candidate.source_core.lower() == profile.core_name.lower()
            and candidate.source_core.lower() not in BRAIN_CONTROL_SOURCES
            and candidate.source_core.lower() != "central"
            and (candidate.target_core or "").lower() != profile.core_name.lower()
            and candidate.target_run_id != profile.run_id
            and (candidate.source_run_id == profile.run_id or bool(profile.wave_id))
        ):
            return _verdict("FILTER", 0.0, [], "self_originated")

        if candidate.target_run_id is not None and candidate.target_run_id != profile.run_id:
            return _verdict("FILTER", 0.0, [], f"target_mismatch:run_{candidate.target_run_id}")
        if candidate.target_core and candidate.target_core.lower() != profile.core_name.lower():
            return _verdict("FILTER", 0.0, [], f"target_mismatch:core:{candidate.target_core}")

        if candidate.target_run_id == profile.run_id:
            return _verdict("INJECT", 1.0, [f"explicit_target:run_{profile.run_id}"])
        if candidate.target_core and candidate.target_core.lower() == profile.core_name.lower():
            return _verdict("INJECT", 1.0, [f"explicit_target:core:{profile.core_name}"])

        if (
            candidate.force_broadcast
            and candidate.priority == "critical"
            and candidate.tool_name == "steer"
            and candidate.authority == "USER_EXPLICIT"
        ):
            return _verdict("INJECT", 0.99, ["explicit_critical_broadcast"])

        loaded_l1 = set(profile.loaded_l1_event_ids)
        inv_hits = [eid for eid in candidate.supersedes_ids if eid in loaded_l1]
        if inv_hits:
            return _verdict("INJECT", 0.96, [f"supersedes_l1_event:evt_{eid}" for eid in inv_hits[:3]])
        contra_hits = [eid for eid in candidate.contradicts_ids if eid in loaded_l1]
        if contra_hits:
            return _verdict("INJECT", 0.92, [f"contradicts_l1_event:evt_{eid}" for eid in contra_hits[:3]])

        if (
            candidate.workstream
            and profile.workstream
            and candidate.workstream.lower() != profile.workstream.lower()
        ):
            return _verdict(
                "FILTER",
                0.0,
                [],
                f"workstream_mismatch:#{candidate.workstream}!=#{profile.workstream}",
            )

        if profile.injected_tokens + toks > profile.max_steering_tokens and candidate.priority != "critical":
            return _verdict("FILTER", 0.0, [], "steering_budget_exhausted")

        signals: list[str] = []
        score = 0.0

        cand_paths = extract_file_paths(body)
        if cand_paths and profile.file_paths:
            prof_full = {p.lower() for p in profile.file_paths}
            prof_base = {Path(p).name.lower() for p in profile.file_paths}
            prof_dirs = {
                str(Path(p).parent).lower()
                for p in profile.file_paths
                if str(Path(p).parent) not in {".", ""}
            }
            exact_hits = [p for p in cand_paths if p.lower() in prof_full]
            base_hits = [p for p in cand_paths if Path(p).name.lower() in prof_base and p not in exact_hits]
            dir_hits = [
                p
                for p in cand_paths
                if str(Path(p).parent).lower() in prof_dirs
                and p not in exact_hits
                and p not in base_hits
            ]
            if exact_hits:
                score += 0.48
                signals.append(f"file_exact:{exact_hits[0]}")
            elif base_hits:
                bname = Path(base_hits[0]).name.lower()
                if bname in GENERIC_BASENAMES:
                    score += 0.14
                    signals.append(f"file_generic_basename:{Path(base_hits[0]).name}")
                else:
                    score += 0.38
                    signals.append(f"file_basename:{Path(base_hits[0]).name}")
            elif dir_hits:
                score += 0.20
                signals.append(f"subsystem_dir:{Path(dir_hits[0]).parent}")

        cand_syms = extract_focus_symbols(body)
        for e in candidate.entities:
            if e not in cand_syms:
                cand_syms.append(e)
        prof_sym_low = {s.lower() for s in profile.entities}
        sym_hits = [s for s in cand_syms if s.lower() in prof_sym_low]
        ref_hits = [eid for eid in extract_event_refs(body) if eid in loaded_l1]
        if ref_hits:
            score += 0.42
            signals.append(f"references_l1_event:evt_{ref_hits[0]}")
        if sym_hits:
            uniq_syms = list(dict.fromkeys(sym_hits))
            score += 0.42 if len(uniq_syms) >= 2 else 0.28
            signals.append(f"entity_overlap:{','.join(uniq_syms[:3])}")

        edge_hits = [eid for eid in candidate.related_edge_ids if eid in loaded_l1]
        if edge_hits:
            score += 0.34
            signals.append(f"causal_graph_1hop:evt_{edge_hits[0]}")

        cand_kws = set(extract_domain_keywords(body))
        prof_kws = set(profile.keywords)
        kw_overlap = sorted(cand_kws & prof_kws)
        if kw_overlap:
            denom = max(3, min(len(cand_kws), len(prof_kws)))
            ratio = len(kw_overlap) / denom
            if len(kw_overlap) >= 4 or ratio >= 0.45:
                kw_score = min(0.38, 0.24 + 0.14 * min(1.0, ratio))
            elif len(kw_overlap) >= 2:
                kw_score = min(0.28, 0.14 + 0.14 * min(1.0, ratio))
            else:
                kw_score = 0.10
            score += kw_score
            signals.append(f"keyword_overlap:{','.join(kw_overlap[:4])}")

        if (
            candidate.workstream
            and profile.workstream
            and candidate.workstream.lower() == profile.workstream.lower()
            and score >= 0.15
        ):
            score += 0.12
            signals.append(f"workstream_match:#{profile.workstream}")

        if candidate.priority in {"high", "critical"} and score >= 0.34:
            score += 0.08
            signals.append(f"priority_boost:{candidate.priority}")
        elif candidate.epistemic_kind in {"CORRECTION", "REJECTION"} and score >= 0.38:
            score += 0.06
            signals.append(f"epistemic_boost:{candidate.epistemic_kind}")

        if self.decision_scorer is not None and 0.18 <= score <= 0.72:
            try:
                model_prob = self.decision_scorer(profile, candidate)
                if model_prob is not None:
                    fprob = float(model_prob)
                    if math.isfinite(fprob):
                        clamped_p = max(0.0, min(1.0, fprob))
                        score = 0.45 * score + 0.55 * clamped_p
                        signals.append(f"mmu_decision_prob:{clamped_p:.2f}")
            except Exception:  # noqa: BLE001
                pass

        score = min(1.0, round(score, 4))
        if score >= self.threshold:
            return _verdict("INJECT", score, signals, None, self.threshold)

        reason = (
            f"below_relevance_threshold({score:.2f}<{self.threshold:.2f})"
            if signals
            else "no_domain_overlap_with_core_focus"
        )
        return _verdict("FILTER", score, signals, reason, self.threshold)


def render_steering_injection_block(verdicts: list[SteeringVerdict]) -> str:
    """Format one or more relevance-gated verdicts into a compact mid-run L1 steering block."""
    if not verdicts:
        return ""
    lines = [
        "=== KERNELLM MID-RUN L1 STEERING (SELECTIVELY RELEVANCE-GATED BY MMU) ===",
        "The shared KerneLLM Brain determined the following new Disk update(s) are directly relevant "
        "to THIS active run. Incorporate them immediately without discarding verified work:",
    ]
    for v in verdicts:
        sig_s = ", ".join(v.matched_signals[:4]) or "mmu_relevant"
        body = v.content.strip()
        if len(body) > MAX_SINGLE_ITEM_CHARS:
            body = (
                body[:MAX_SINGLE_ITEM_CHARS]
                + f"... [truncated; call recall_events(event_ids=[{v.event_id}]) for full verbatim]"
            )
        lines.append(
            f"\n[STEERING VERBATIM evt_{v.event_id} | {v.epistemic_kind} | priority={v.priority} "
            f"| relevance={v.score:.2f} | signals={sig_s}]\n{body}"
        )
    return "\n".join(lines)
