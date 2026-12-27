"""Deterministic entity extraction, token estimation, and zero-prose pointer rendering.

Zero LLM calls anywhere in this module.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

from .models import Event, IntrinsicAxes

# Matches file paths like src/foo/bar.py, ./a.ts, /Users/x/y.json, README.md
_PATH_RE = re.compile(
    r"(?:^|[\s`\"'(])((?:[./~][\w./-]+|[\w-]+/[\w./-]+|[\w-]+\.(?:py|ts|tsx|js|mjs|cjs|json|yaml|yml|md|toml|sql|sh|rs|go)))"
)
# Matches backtick-quoted identifiers/symbols like `CognitiveMMU` or `SUPERSEDES`
_BACKTICK_RE = re.compile(r"`([A-Za-z_][\w.:/-]{1,64})`")
# Matches event references like evt_42
_EVENT_REF_RE = re.compile(r"\bevt_(\d+)\b")


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimate (~4 chars per token, minimum 1)."""
    if not text:
        return 1
    return max(1, (len(text) + 3) // 4)


def extract_entities(text: str, tool_name: str | None = None, limit: int = 12) -> list[str]:
    """Deterministically extract file paths, code symbols, and tool names from text."""
    seen: list[str] = []

    def _add(val: str) -> None:
        cleaned = val.strip("`'\"(),;:[]")
        if not cleaned or len(cleaned) < 2 or len(cleaned) > 80:
            return
        if cleaned not in seen:
            seen.append(cleaned)

    if tool_name:
        _add(f"tool:{tool_name}")

    for m in _PATH_RE.finditer(text):
        _add(m.group(1))
        if len(seen) >= limit:
            return seen

    for m in _BACKTICK_RE.finditer(text):
        _add(m.group(1))
        if len(seen) >= limit:
            return seen

    return seen[:limit]


def extract_event_refs(text: str) -> list[int]:
    """Extract explicit `evt_<id>` references from a prompt or text."""
    return [int(m.group(1)) for m in _EVENT_REF_RE.finditer(text)]


def render_pointer(
    event: Event,
    axes: IntrinsicAxes | None = None,
    *,
    superseded_by: int | None = None,
    run_trigger: str | None = None,
) -> str:
    """Render a 100% deterministic structural pointer to a Disk event.

    HARD INVARIANT: Never contains LLM-generated prose or summarization.
    Only structured metadata fields + exact verbatim run-trigger slice + deterministic handle.
    """
    ts = datetime.fromtimestamp(event.created_at, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    parts: list[str] = [
        f"ptr:{event.handle}",
        f"run:{event.run_id}",
        f"ts:{ts}",
        f"kind:{event.kind.value}",
    ]
    if run_trigger:
        clean_trig = " ".join(run_trigger.split())[:72]
        parts.append(f'trigger:"{clean_trig}"')
    if event.tool_name:
        parts.append(f"tool:{event.tool_name}")
    if axes is not None:
        parts.append(f"role:{axes.epistemic_kind.value}")
        parts.append(f"auth:{axes.authority.value}")
        parts.append(f"scope:{axes.scope.value}")
        parts.append(f"reconstruct:{axes.reconstructibility:.2f}")
    if superseded_by is not None:
        parts.append(f"superseded_by:evt_{superseded_by}")
    if event.entities:
        ents = ",".join(event.entities[:6])
        parts.append(f"entities:[{ents}]")
    parts.append(f"tokens:{event.token_count}")
    parts.append(f"recall:recall_events([{event.id}])")
    return "[" + " | ".join(parts) + "]"
