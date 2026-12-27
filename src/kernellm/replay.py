"""Offline replay harness for real agent .jsonl transcripts (falsification-first benchmark)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .entities import estimate_tokens
from .mmu import CognitiveMMU
from .models import EdgeRelation, EventKind


@dataclass
class ParsedEvent:
    kind: EventKind
    content: str
    tool_name: str | None = None


@dataclass
class ParsedRun:
    user_prompt: str
    events: list[ParsedEvent] = field(default_factory=list)


@dataclass
class RunReplayMetrics:
    run_index: int
    prompt_preview: str
    raw_cumulative_tokens: int
    l1_tokens: int
    compression_ratio: float
    verbatim_count: int
    pointer_count: int
    ram_size: int
    disk_size: int
    superseded_skipped: int
    contradictions: int
    mmu_latency_ms: float


@dataclass
class ReplayReport:
    source_file: str
    provider: str
    runs_replayed: int
    total_disk_events: int
    final_ram_events: int
    total_raw_tokens: int
    mean_l1_tokens: float
    max_l1_tokens: int
    mean_mmu_latency_ms: float
    edge_counts: dict[str, int]
    per_run: list[RunReplayMetrics]


def _is_harness_wrapper(text: str) -> bool:
    """Detect synthetic harness/system messages that Claude Code logs with role='user'."""
    stripped = text.strip()
    prefixes = (
        "<system-reminder>",
        "<task-notification>",
        "<artifact-content-authored-by-others/>",
        "Tool loaded.",
        "[Request interrupted",
    )
    return stripped.startswith(prefixes)


def _classify_harness_event(text: str) -> ParsedEvent:
    """Subagent/worker reports (<task-notification> with <result>) are semantic nodes, not Bash noise."""
    if text.startswith("<task-notification>") and "<result>" in text:
        # Preserve the substantive worker result (up to 4000 chars) as a semantic ASSISTANT_TEXT node
        start = text.find("<result>")
        body = text[start : start + 4000] if start != -1 else text[:4000]
        return ParsedEvent(kind=EventKind.ASSISTANT_TEXT, content=f"[WORKER_REPORT]\n{body}")
    return ParsedEvent(kind=EventKind.TOOL_UNIT, content=text[:2400], tool_name="harness")


def parse_claude_jsonl(path: str | Path, max_runs: int | None = None) -> list[ParsedRun]:
    """Parse a Claude Code .jsonl session log into atomic Runs (user prompt -> tool/assistant events)."""
    runs: list[ParsedRun] = []
    current: ParsedRun | None = None
    pending_tool_uses: dict[str, tuple[str, str]] = {}

    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue

            msg = rec.get("message")
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content")

            if role == "user":
                # Could be a real user prompt (str or text blocks) OR tool_result blocks
                if isinstance(content, str) and content.strip():
                    text = content.strip()
                    if _is_harness_wrapper(text):
                        if current is not None:
                            current.events.append(_classify_harness_event(text))
                        continue
                    if current is not None:
                        runs.append(current)
                        if max_runs is not None and len(runs) >= max_runs:
                            return runs
                    current = ParsedRun(user_prompt=text)
                elif isinstance(content, list):
                    text_parts: list[str] = []
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type")
                        if btype == "tool_result" and current is not None:
                            tid = str(block.get("tool_use_id", ""))
                            tool_name, tool_input = pending_tool_uses.pop(tid, ("tool", ""))
                            raw_res = block.get("content", "")
                            if isinstance(raw_res, list):
                                res_text = "\n".join(
                                    str(x.get("text", "")) for x in raw_res if isinstance(x, dict)
                                )
                            else:
                                res_text = str(raw_res)
                            unit = f"TOOL {tool_name}({tool_input[:400]})\nRESULT:\n{res_text[:2400]}"
                            current.events.append(
                                ParsedEvent(kind=EventKind.TOOL_UNIT, content=unit, tool_name=tool_name)
                            )
                        elif btype == "text" and block.get("text"):
                            text_parts.append(str(block["text"]).strip())
                    if text_parts:
                        joined = "\n".join(text_parts).strip()
                        if joined and not _is_harness_wrapper(joined):
                            if current is not None:
                                runs.append(current)
                                if max_runs is not None and len(runs) >= max_runs:
                                    return runs
                            current = ParsedRun(user_prompt=joined)
                        elif joined and current is not None:
                            current.events.append(_classify_harness_event(joined))

            elif role == "assistant" and current is not None:
                if isinstance(content, str) and content.strip():
                    current.events.append(
                        ParsedEvent(kind=EventKind.ASSISTANT_TEXT, content=content.strip())
                    )
                elif isinstance(content, list):
                    text_parts = []
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type")
                        if btype == "text" and block.get("text"):
                            text_parts.append(str(block["text"]).strip())
                        elif btype == "tool_use":
                            tid = str(block.get("id", ""))
                            tname = str(block.get("name", "tool"))
                            tinp = json.dumps(block.get("input", {}), ensure_ascii=False)
                            pending_tool_uses[tid] = (tname, tinp)
                    if text_parts:
                        current.events.append(
                            ParsedEvent(
                                kind=EventKind.ASSISTANT_TEXT,
                                content="\n".join(text_parts).strip(),
                            )
                        )

    if current is not None and (max_runs is None or len(runs) < max_runs):
        runs.append(current)
    return runs


def replay_runs(
    mmu: CognitiveMMU,
    runs: list[ParsedRun],
    *,
    source_file: str = "<memory>",
    budget_tokens: int | None = None,
    progress: bool = False,
) -> ReplayReport:
    """Replay parsed runs through CognitiveMMU, recording compression, graph, and latency metrics."""
    per_run: list[RunReplayMetrics] = []
    raw_cumulative_tokens = 0

    for idx, prun in enumerate(runs, start=1):
        # 1. Pre-run: assemble L1 Cache from RAM
        l1 = mmu.assemble_l1(prun.user_prompt, budget_tokens=budget_tokens)
        ram_now = len(mmu.store.get_ram_items())
        disk_now = len(mmu.store.list_all_events())

        run_rec = mmu.store.start_run(
            trigger_prompt=prun.user_prompt,
            l1_tokens=l1.total_tokens,
            l1_verbatim_count=sum(1 for e in l1.entries if e.mode == "VERBATIM"),
            l1_pointer_count=sum(1 for e in l1.entries if e.mode == "POINTER"),
            ram_size_at_start=ram_now,
            mmu_latency_ms=l1.mmu_latency_ms,
            provider_name=mmu.provider.name,
        )

        # Record metrics BEFORE ingesting this run's events (so raw_cumulative matches what naive chat would send)
        denom = max(1, l1.total_tokens) if l1.total_tokens > 0 else 1
        ratio = (raw_cumulative_tokens / denom) if raw_cumulative_tokens > 0 else 1.0
        per_run.append(
            RunReplayMetrics(
                run_index=idx,
                prompt_preview=prun.user_prompt[:80].replace("\n", " "),
                raw_cumulative_tokens=raw_cumulative_tokens,
                l1_tokens=l1.total_tokens,
                compression_ratio=round(ratio, 2),
                verbatim_count=run_rec.l1_verbatim_count,
                pointer_count=run_rec.l1_pointer_count,
                ram_size=ram_now,
                disk_size=disk_now,
                superseded_skipped=l1.superseded_skipped,
                contradictions=len(l1.contradiction_pairs),
                mmu_latency_ms=round(l1.mmu_latency_ms, 2),
            )
        )

        # 2. Batched write-back: ingest trigger prompt + tool units + assistant outputs for this Run
        batch_items: list[tuple[EventKind, str, str | None, float | None]] = [
            (EventKind.USER_MESSAGE, prun.user_prompt, None, None),
            *((ev.kind, ev.content, ev.tool_name, None) for ev in prun.events),
        ]
        mmu.ingest_run_events(run_rec.run_id, batch_items)
        raw_cumulative_tokens += estimate_tokens(prun.user_prompt)
        for ev in prun.events:
            raw_cumulative_tokens += estimate_tokens(ev.content)

        mmu.store.finish_run(run_rec.run_id)
        if progress:
            print(
                f"  [run {idx:2d}/{len(runs)}] raw={raw_cumulative_tokens:7,d} tok | "
                f"L1={l1.total_tokens:5,d} tok ({ratio:4.1f}x) | "
                f"events={len(batch_items):3d} | RAM={ram_now:2d} | MMU={l1.mmu_latency_ms:6.0f}ms",
                flush=True,
            )

    all_edges = mmu.store.get_all_edges()
    edge_counts: dict[str, int] = {rel.value: 0 for rel in EdgeRelation}
    for e in all_edges:
        edge_counts[e.relation.value] = edge_counts.get(e.relation.value, 0) + 1

    l1_vals = [m.l1_tokens for m in per_run]
    lat_vals = [m.mmu_latency_ms for m in per_run]

    return ReplayReport(
        source_file=source_file,
        provider=mmu.provider.name,
        runs_replayed=len(per_run),
        total_disk_events=len(mmu.store.list_all_events()),
        final_ram_events=len(mmu.store.get_ram_items()),
        total_raw_tokens=raw_cumulative_tokens,
        mean_l1_tokens=round(sum(l1_vals) / max(1, len(l1_vals)), 1),
        max_l1_tokens=max(l1_vals, default=0),
        mean_mmu_latency_ms=round(sum(lat_vals) / max(1, len(lat_vals)), 2),
        edge_counts=edge_counts,
        per_run=per_run,
    )
