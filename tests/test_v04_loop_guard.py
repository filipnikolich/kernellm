"""Tests for v0.4.0 KernelRuntime recall deduplication, loop guard, and cache-coherent disk search."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kernellm import CognitiveMMU, KernelRuntime, KernelStore, MMUConfig, RuntimeConfig
from kernellm.decisions import MockDecisionProvider
from kernellm.mmu import ShortlistSnapshot
from kernellm.models import EventKind
from kernellm.os_kernel import ToolEntry


def test_recall_dedup_blocks_redundant_active_recalls_and_breaks_loop(tmp_path: Path) -> None:
    """Repeated recalls of an already-loaded event return [ALREADY_IN_CONTEXT] and pause memory tools."""
    store = KernelStore(tmp_path / "loop_guard.sqlite")
    mmu = CognitiveMMU(store=store, provider=MockDecisionProvider(), config=MMUConfig())
    r = store.start_run("seed", provider_name="mock")
    ev, _, _ = mmu.ingest_event(r.run_id, EventKind.USER_MESSAGE, "SECRET_TOKEN = KLM-9942")
    store.finish_run(r.run_id)

    seen_tool_names: list[list[str]] = []
    seen_tool_outputs: list[str] = []
    turn = 0

    def fake_chat(**kwargs: Any) -> tuple[dict[str, Any], float, int, int]:
        nonlocal turn
        turn += 1
        tools = kwargs.get("tools") or []
        seen_tool_names.append([t["function"]["name"] for t in tools])
        msgs = kwargs.get("messages") or []
        for m in msgs:
            if m.get("role") == "tool":
                seen_tool_outputs.append(str(m.get("content") or ""))

        if turn <= 3:
            return (
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"tc_{turn}",
                            "type": "function",
                            "function": {
                                "name": "recall_events",
                                "arguments": json.dumps({"event_ids": [ev.id]}),
                            },
                        }
                    ],
                },
                0.0,
                100,
                20,
            )
        return ({"content": "SECRET_TOKEN is KLM-9942"}, 0.0, 100, 20)

    rt = KernelRuntime(
        mmu=mmu,
        chat_fn=fake_chat,
        config=RuntimeConfig(reader_model="mock", max_steps=10, enable_mid_run_steering=False),
    )
    res = rt.execute_run("What is SECRET_TOKEN?")
    store.close()

    assert res.response_text == "SECRET_TOKEN is KLM-9942"
    # Event was only fetched from Disk once even though the model requested it 3 times
    assert res.recalled_event_ids == [ev.id]
    assert any("[ALREADY_IN_CONTEXT]" in out for out in seen_tool_outputs)
    # Turn 4 had memory tools temporarily paused by the loop guard after 2 consecutive redundant turns
    assert "recall_events" not in seen_tool_names[3]
    assert "search_memory_disk" not in seen_tool_names[3]


def test_search_memory_disk_is_coherent_with_unflushed_active_tool_outputs(tmp_path: Path) -> None:
    """`search_memory_disk` finds matching lines in active unflushed tool results before checkpoint."""
    store = KernelStore(tmp_path / "coherent.sqlite")
    mmu = CognitiveMMU(store=store, provider=MockDecisionProvider(), config=MMUConfig())
    captured_search_output: list[str] = []
    turn = 0

    def read_mod(args: dict[str, Any]) -> str:
        return f"module={args.get('id')}\nCRITICAL_OVERRIDE: eu_vat_rate_bps = 2150"

    tool_entry = ToolEntry(
        name="read_mod",
        category="audit",
        short_desc="Read a module by id.",
        json_schema={
            "type": "function",
            "function": {
                "name": "read_mod",
                "description": "Read a module by id.",
                "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
        },
    )

    def fake_chat(**kwargs: Any) -> tuple[dict[str, Any], float, int, int]:
        nonlocal turn
        turn += 1
        msgs = kwargs.get("messages") or []
        if turn == 1:
            return (
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read_mod", "arguments": json.dumps({"id": "mod_14"})},
                        }
                    ],
                },
                0.0,
                100,
                20,
            )
        if turn == 2:
            return (
                {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "search_memory_disk",
                                "arguments": json.dumps({"query": "CRITICAL_OVERRIDE"}),
                            },
                        }
                    ],
                },
                0.0,
                100,
                20,
            )
        for m in msgs:
            if m.get("role") == "tool" and m.get("name") == "search_memory_disk":
                captured_search_output.append(str(m.get("content") or ""))
        return ({"content": "2150"}, 0.0, 100, 20)

    rt = KernelRuntime(
        mmu=mmu,
        chat_fn=fake_chat,
        tools=[(tool_entry, read_mod)],
        config=RuntimeConfig(reader_model="mock", max_steps=6, enable_mid_run_steering=False),
    )
    res = rt.execute_run("Check mod_14 and search CRITICAL_OVERRIDE")
    store.close()

    assert res.response_text == "2150"
    assert any("[IN_ACTIVE_UNFLUSHED_CONTEXT]" in s and "2150" in s for s in captured_search_output)


def test_explicit_shortlist_snapshot_in_assemble_l1(tmp_path: Path) -> None:
    """`assemble_l1` accepts an explicit `ShortlistSnapshot` without relying on thread-local state."""
    store = KernelStore(tmp_path / "shortlist.sqlite")
    mmu = CognitiveMMU(store=store, provider=MockDecisionProvider(), config=MMUConfig())
    r1 = store.start_run("run 1", provider_name="mock")
    ev1, _, _ = mmu.ingest_event(r1.run_id, EventKind.USER_MESSAGE, "Alpha token = 111")
    store.finish_run(r1.run_id)
    r2 = store.start_run("run 2", provider_name="mock")
    ev2, _, _ = mmu.ingest_event(r2.run_id, EventKind.USER_MESSAGE, "Beta token = 222")
    store.finish_run(r2.run_id)

    snap = ShortlistSnapshot(event_ids=[ev1.id], run_probs={r1.run_id: 0.95}, max_prob=0.95)
    l1 = mmu.assemble_l1("What is Alpha token?", shortlist=snap)
    store.close()

    entry_ids = {e.event_id for e in l1.entries}
    assert ev1.id in entry_ids
    assert ev2.id not in entry_ids


def test_search_memory_disk_idf_ranks_rare_signal_above_boilerplate(tmp_path: Path) -> None:
    """IDF snippet ranking surfaces rare signal lines ahead of repeated boilerplate log lines."""
    from kernellm.runtime.tools import handle_search_memory_disk

    store = KernelStore(tmp_path / "idf.sqlite")
    mmu = CognitiveMMU(store=store, provider=MockDecisionProvider(), config=MMUConfig())
    r = store.start_run("seed", provider_name="mock")
    lines = ["# SERVICE LOG ALPHA BETA GAMMA"] + [
        f"[line {i:02d}] service log alpha beta gamma heartbeat=ok" for i in range(20)
    ]
    lines.insert(5, "SIGNAL_VALUE: rare_secret_code = Z991")
    mmu.ingest_event(r.run_id, EventKind.TOOL_UNIT, "\n".join(lines), tool_name="read_log")
    store.finish_run(r.run_id)

    out = handle_search_memory_disk(
        mmu,
        {"query": "service log alpha beta gamma rare_secret_code"},
        fallback_query="",
        embed_fn=None,
        embedding_model="unused",
        disk_queries=[],
    )
    store.close()
    assert "Z991" in out
