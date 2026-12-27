"""Deterministic offline DecisionProvider for fast invariant testing and dry-run replays."""

from __future__ import annotations

import re

from .base import (
    ChoiceResult,
    ChoiceSpec,
    DecisionProvider,
    DecisionResult,
    NoulResult,
    NoulSpec,
    QuestionSpec,
)

_WORD_RE = re.compile(r"[a-zA-Z0-9_./-]{3,}")
_STOPWORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "have",
    "are",
    "was",
    "not",
    "but",
    "you",
    "your",
    "can",
    "will",
    "into",
    "use",
    "using",
    "new",
    "now",
    "also",
    "all",
    "only",
    "about",
    "what",
    "when",
    "how",
    "why",
}


def _keywords(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def _overlap(small: set[str], big: set[str]) -> float:
    if not small or not big:
        return 0.0
    return len(small & big) / len(small)


class MockDecisionProvider(DecisionProvider):
    """Deterministic lexical/structural decision provider for offline tests and dry runs.

    Uses question metadata keys attached by CognitiveMMU so every layer (intrinsic axes,
    Event<->Event relations, and Event<->Prompt relevance) returns reproducible calibrated scores
    without network calls.
    """

    name = "mock:deterministic"

    def __init__(self) -> None:
        self.total_calls = 0
        self.total_questions = 0

    def evaluate(
        self,
        shared_input: str,
        questions: dict[str, QuestionSpec],
    ) -> dict[str, DecisionResult]:
        self.total_calls += 1
        self.total_questions += len(questions)
        results: dict[str, DecisionResult] = {}

        for qid, spec in questions.items():
            meta = spec.metadata
            layer = meta.get("layer", "")

            if layer == "intrinsic":
                results[qid] = self._eval_intrinsic(qid, spec, meta)
            elif layer == "link":
                results[qid] = self._eval_link(spec, meta)
            elif layer == "read":
                results[qid] = self._eval_read(spec, meta)
            else:
                if isinstance(spec, NoulSpec):
                    results[qid] = NoulResult(probability=0.5, confidence=0.5)
                elif isinstance(spec, ChoiceSpec):
                    first = next(iter(spec.criteria.keys()))
                    probs = {k: (1.0 / len(spec.criteria)) for k in spec.criteria}
                    results[qid] = ChoiceResult(choice=first, probabilities=probs, confidence=probs[first])

        return results

    def _eval_intrinsic(
        self, qid: str, spec: QuestionSpec, meta: dict[str, str]
    ) -> DecisionResult:
        content = meta.get("content", "")
        lower = content.lower()
        kind = meta.get("event_kind", "")
        tool = meta.get("tool_name", "").lower()
        # Support both single-event qids ('epistemic_kind') and batched qids ('ev_12_epistemic_kind')
        axis_name = qid.split("_", 2)[2] if qid.startswith("ev_") and qid.count("_") >= 2 else qid

        if axis_name == "epistemic_kind" and isinstance(spec, ChoiceSpec):
            if any(
                k in lower
                for k in (
                    "never ",
                    "do not ",
                    "don't ",
                    "forbid",
                    "banned",
                    "reject",
                    "scratch ",
                    "drop ",
                )
            ):
                chosen = "REJECTION"
            elif any(
                k in lower
                for k in ("actually ", "correction:", "instead of", "no, ", "switch to", "replace ")
            ):
                chosen = "CORRECTION"
            elif any(
                k in lower
                for k in (
                    "decided",
                    "decision:",
                    "must ",
                    "always ",
                    "invariant",
                    "rule:",
                    "we will use",
                    "use ",
                )
            ):
                chosen = "DECISION"
            elif "?" in content or any(k in lower for k in ("open question", "todo", "tbd", "unsure")):
                chosen = "OPEN_THREAD"
            elif kind == "tool_unit" and any(k in tool for k in ("edit", "write", "patch", "deploy", "commit")):
                chosen = "MUTATION"
            elif kind == "tool_unit" and any(k in tool for k in ("read", "grep", "ls", "find", "search", "view")):
                chosen = "SCAFFOLDING"
            elif any(k in lower for k in ("benchmark", "measured", "error:", "root cause", "passed", "failed")):
                chosen = "FACT"
            else:
                chosen = "SCAFFOLDING" if kind == "tool_unit" else "FACT"

            return self._peaked_choice(spec, chosen, peak=0.86)

        if axis_name == "authority" and isinstance(spec, ChoiceSpec):
            if kind == "user_message":
                chosen = "USER_EXPLICIT"
            elif kind == "tool_unit":
                chosen = "WORLD_VERIFIED"
            else:
                chosen = "AGENT_UNCONFIRMED"
            return self._peaked_choice(spec, chosen, peak=0.90)

        if axis_name == "scope" and isinstance(spec, ChoiceSpec):
            if any(k in lower for k in ("global", "always", "never", "every ", "all ", "invariant")):
                chosen = "GLOBAL"
            elif any(k in lower for k in ("module", "service", "backend", "mmu", "ram", "disk", "cache", "store")):
                chosen = "SUBSYSTEM"
            else:
                chosen = "LOCAL"
            return self._peaked_choice(spec, chosen, peak=0.82)

        if axis_name == "reconstructibility":
            if kind == "tool_unit" and any(k in tool for k in ("read", "ls", "grep", "find", "cat")):
                p = 0.96
            elif kind == "user_message":
                p = 0.05
            elif "```" in content and len(content) > 600:
                p = 0.72
            else:
                p = 0.25
            return NoulResult(probability=p, confidence=max(p, 1.0 - p))

        if axis_name == "state_delta":
            if len(content.strip()) < 12 or lower.strip() in {"ok", "thanks", "got it", "sure"}:
                p = 0.15
            else:
                p = 0.85
            return NoulResult(probability=p, confidence=max(p, 1.0 - p))

        return NoulResult(probability=0.5, confidence=0.5)

    def _eval_link(self, spec: QuestionSpec, meta: dict[str, str]) -> DecisionResult:
        rel = meta.get("relation", "")
        src_text = meta.get("src_content", "")
        dst_text = meta.get("dst_content", "")
        src_low = src_text.lower()
        dst_low = dst_text.lower()
        src_kw = _keywords(src_text)
        dst_kw = _keywords(dst_text)
        shared = len(src_kw & dst_kw)
        src_tool = meta.get("src_tool", "")
        dst_tool = meta.get("dst_tool", "")
        src_ents = set(meta.get("src_entities", "").split(",")) - {""}
        dst_ents = set(meta.get("dst_entities", "").split(",")) - {""}
        ent_overlap = bool(src_ents & dst_ents)

        p = 0.05
        if rel == "SUPERSEDES":
            # Re-reading the exact same file supersedes older read
            if src_tool and src_tool == dst_tool and ent_overlap and "read" in src_tool.lower():
                p = 0.95
            elif (shared >= 1 or ent_overlap) and any(
                k in src_low
                for k in ("scratch ", "instead of", "replace ", "switch to", "supersede", "forget ", "drop ", "no longer")
            ):
                p = 0.90
        elif rel == "RESOLVES":
            dst_is_open = "?" in dst_text or meta.get("dst_epistemic") == "OPEN_THREAD"
            if dst_is_open and (shared >= 1 or ent_overlap) and "?" not in src_text:
                p = 0.85
        elif rel == "DEPENDS_ON":
            if (shared >= 2 or ent_overlap) and any(
                k in src_low for k in ("because ", "based on", "given ", "therefore", "since ", "per ", "using ")
            ):
                p = 0.82
        elif rel == "CONTRADICTS":
            dst_forbids = any(k in dst_low for k in ("never ", "do not ", "don't ", "forbid", "banned", "no "))
            src_uses = any(k in src_low for k in ("add ", "enable ", "use ", "generate ", "summarize", "summary"))
            if dst_forbids and src_uses and (shared >= 1 or ent_overlap):
                # Unless src explicitly supersedes it
                if not any(k in src_low for k in ("scratch ", "instead of", "supersede", "change our mind")):
                    p = 0.88
        elif rel == "CONTINUES":
            sim = _jaccard(src_kw, dst_kw)
            if ent_overlap or sim >= 0.25 or shared >= 3:
                p = min(0.92, 0.55 + sim)
        elif rel == "DEAD_END_OF":
            if (shared >= 1 or ent_overlap) and any(
                k in src_low for k in ("failed", "dead end", "didn't work", "did not work", "abandoned", "reverted")
            ):
                p = 0.84

        return NoulResult(probability=p, confidence=max(p, 1.0 - p))

    def _eval_read(self, spec: QuestionSpec, meta: dict[str, str]) -> DecisionResult:
        axis = meta.get("axis", "")
        prompt = meta.get("prompt", "")
        content = meta.get("content", "")
        epistemic = meta.get("epistemic", "")
        scope = meta.get("scope", "")
        prompt_kw = _keywords(prompt)
        content_kw = _keywords(content)
        prompt_ents = set(meta.get("prompt_entities", "").split(",")) - {""}
        content_ents = set(meta.get("content_entities", "").split(",")) - {""}

        ent_hit = bool(prompt_ents & content_ents)
        ov = _overlap(prompt_kw, content_kw)
        jac = _jaccard(prompt_kw, content_kw)

        if axis == "continues_work":
            p = min(0.95, 0.10 + 0.65 * ov + (0.35 if ent_hit else 0.0))
        elif axis == "constrains_run":
            is_normative = epistemic in {"DECISION", "REJECTION", "CORRECTION"}
            if is_normative and scope == "GLOBAL":
                p = min(0.96, 0.72 + 0.24 * max(ov, 1.0 if ent_hit else 0.0))
            elif is_normative and (ov > 0 or ent_hit):
                p = min(0.94, 0.55 + 0.40 * max(ov, 1.0 if ent_hit else 0.0))
            else:
                p = 0.08
        elif axis == "directly_referenced":
            event_handle = f"evt_{meta.get('event_id', '')}"
            if event_handle in prompt:
                p = 0.99
            elif ent_hit:
                p = 0.88
            else:
                p = min(0.90, 0.05 + 0.85 * jac)
        else:
            p = 0.5

        return NoulResult(probability=p, confidence=max(p, 1.0 - p))

    @staticmethod
    def _peaked_choice(spec: ChoiceSpec, chosen: str, peak: float) -> ChoiceResult:
        opts = list(spec.criteria.keys())
        if chosen not in opts:
            chosen = opts[0]
        rest = (1.0 - peak) / max(1, len(opts) - 1)
        probs = {opt: (peak if opt == chosen else rest) for opt in opts}
        return ChoiceResult(choice=chosen, probabilities=probs, confidence=peak)
