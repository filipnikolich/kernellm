"""Core architectural invariant tests for kernellm."""

from __future__ import annotations

import time

from kernellm import (
    AuthorityKind,
    CognitiveMMU,
    EdgeRelation,
    EpistemicKind,
    EventKind,
    GraphEdge,
    KernelStore,
    MMUConfig,
)
from kernellm.decisions import (
    ChoiceSpec,
    GeminiDecisionsProvider,
    MockDecisionProvider,
    NoulSpec,
)
from kernellm.entities import render_pointer
from kernellm.replay import ParsedEvent, ParsedRun, replay_runs


def _make_mmu(config: MMUConfig | None = None) -> tuple[KernelStore, CognitiveMMU]:
    store = KernelStore(":memory:")
    provider = MockDecisionProvider()
    mmu = CognitiveMMU(store=store, provider=provider, config=config or MMUConfig())
    return store, mmu


def test_zero_llm_prose_invariant() -> None:
    """Every L1 entry must be strictly exact VERBATIM event.content or deterministic POINTER."""
    store, mmu = _make_mmu()
    r1 = store.start_run("setup")
    e1, _, _ = mmu.ingest_event(
        r1.run_id,
        EventKind.USER_MESSAGE,
        "Global invariant: never put LLM-generated summaries into the context window.",
    )
    e2, _, _ = mmu.ingest_event(
        r1.run_id,
        EventKind.TOOL_UNIT,
        "TOOL read_file(src/store.py)\nRESULT:\n" + ("x = 1\n" * 200),
        tool_name="read_file",
    )

    l1 = mmu.assemble_l1("How should we render pointers for src/store.py without summaries?")
    assert l1.entries, "Expected non-empty L1 context"

    for entry in l1.entries:
        ev = store.get_event(entry.event_id)
        assert ev is not None
        ax = store.get_axes(entry.event_id)
        if entry.mode == "VERBATIM":
            assert entry.rendered == ev.content
        else:
            assert entry.mode == "POINTER"
            assert entry.rendered == render_pointer(ev, ax)

    # Specifically verify the large file read is not bloated verbatim if demoted or fits pointer shape
    by_id = {e.event_id: e for e in l1.entries}
    assert e1.id in by_id
    assert by_id[e1.id].mode == "VERBATIM"
    assert e2.id in by_id
    store.close()


def test_supersedes_masks_stale_decision_and_file_read() -> None:
    """SUPERSEDES edge must exclude stale decisions/reads from L1 while keeping the replacement."""
    store, mmu = _make_mmu()
    r1 = store.start_run("queue design")
    e_old, _, _ = mmu.ingest_event(
        r1.run_id,
        EventKind.USER_MESSAGE,
        "Decision: we will use Redis for the job queue.",
    )
    r2 = store.start_run("queue change")
    e_new, _, edges = mmu.ingest_event(
        r2.run_id,
        EventKind.USER_MESSAGE,
        "Scratch Redis for the job queue, instead of Redis switch to Postgres row locks.",
    )

    assert any(
        edge.src_id == e_new.id and edge.dst_id == e_old.id and edge.relation == EdgeRelation.SUPERSEDES
        for edge in edges
    )

    l1 = mmu.assemble_l1("Implement the job queue worker now.")
    by_id = {e.event_id: e for e in l1.entries}
    assert e_new.id in by_id and by_id[e_new.id].mode == "VERBATIM"
    # Non-destructive default: superseded old choice is NEVER promoted VERBATIM for forward work
    # (either omitted or demoted to an annotated POINTER carrying `superseded_by:evt_<new>`)
    if e_old.id in by_id:
        assert by_id[e_old.id].mode == "POINTER"
        assert f"superseded_by:evt_{e_new.id}" in by_id[e_old.id].rendered
    assert l1.superseded_skipped >= 1

    # Strict mask mode hides superseded node completely from forward work
    mmu_mask = CognitiveMMU(store=store, provider=MockDecisionProvider(), config=MMUConfig(supersede_mode="mask"))
    l1_masked = mmu_mask.assemble_l1("Implement the job queue worker now.")
    assert e_old.id not in {e.event_id for e in l1_masked.entries}

    # Retrospective query directly referencing the old superseded choice still retrieves it VERBATIM
    l1_retro = mmu.assemble_l1(f"Why did we originally consider Redis in evt_{e_old.id}?")
    retro_ids = {e.event_id for e in l1_retro.entries}
    assert e_old.id in retro_ids
    store.close()


def test_contradicts_surfaces_both_events_verbatim() -> None:
    """CONTRADICTS edge must surface BOTH conflicting events verbatim and report the pair."""
    store, mmu = _make_mmu()
    r1 = store.start_run("rule")
    e_rule, _, _ = mmu.ingest_event(
        r1.run_id,
        EventKind.USER_MESSAGE,
        "Global rule: never generate LLM summaries for memory compression.",
    )
    r2 = store.start_run("agent proposal")
    e_clash, _, edges = mmu.ingest_event(
        r2.run_id,
        EventKind.ASSISTANT_TEXT,
        "We could add a background job to generate LLM summaries for memory compression.",
    )

    assert any(
        edge.src_id == e_clash.id and edge.dst_id == e_rule.id and edge.relation == EdgeRelation.CONTRADICTS
        for edge in edges
    )

    l1 = mmu.assemble_l1("Let's build memory compression.")
    by_id = {e.event_id: e for e in l1.entries}
    assert e_rule.id in by_id and by_id[e_rule.id].mode == "VERBATIM"
    assert e_clash.id in by_id and by_id[e_clash.id].mode == "VERBATIM"
    assert (min(e_rule.id, e_clash.id), max(e_rule.id, e_clash.id)) in l1.contradiction_pairs
    store.close()


def test_depends_on_graph_closure_pulls_justification() -> None:
    """If selected event X DEPENDS_ON event Y, 0ms graph closure pulls Y into L1."""
    store, mmu = _make_mmu()
    r1 = store.start_run("benchmark")
    e_bench, _, _ = mmu.ingest_event(
        r1.run_id,
        EventKind.ASSISTANT_TEXT,
        "Measured benchmark: latency is 180ms at 200 parallel questions.",
        link_to_ram=False,
    )
    r2 = store.start_run("ram cap")
    e_cap, _, _ = mmu.ingest_event(
        r2.run_id,
        EventKind.USER_MESSAGE,
        "Decision: cap active RAM at 120 items for MMU paging.",
        link_to_ram=False,
    )
    store.add_edge(
        GraphEdge(
            src_id=e_cap.id,
            dst_id=e_bench.id,
            relation=EdgeRelation.DEPENDS_ON,
            probability=0.91,
            confidence=0.91,
            created_at=time.time(),
        )
    )

    l1 = mmu.assemble_l1("Configure MMU paging cap for active RAM.")
    by_id = {e.event_id: e for e in l1.entries}
    assert e_cap.id in by_id
    assert e_bench.id in by_id
    assert any("DEPENDS_ON" in r for r in by_id[e_bench.id].reasons)
    store.close()


def test_budget_downgrades_verbatim_to_pointer_instead_of_amnesia() -> None:
    """Under a tight token budget, oversized verbatim events downgrade to POINTER without exceeding budget."""
    store, mmu = _make_mmu(MMUConfig(l1_budget_tokens=120))
    r1 = store.start_run("long spec")
    long_body = "Decision: " + ("must preserve causal provenance across runs. " * 40)
    e1, _, _ = mmu.ingest_event(r1.run_id, EventKind.USER_MESSAGE, long_body)

    l1 = mmu.assemble_l1("Check causal provenance across runs.")
    assert l1.total_tokens <= 120
    by_id = {e.event_id: e for e in l1.entries}
    assert e1.id in by_id
    assert by_id[e1.id].mode == "POINTER"
    assert "budget_downgraded_to_pointer" in by_id[e1.id].reasons
    store.close()


def test_ram_eviction_preserves_disk_and_supports_recall_page_fault() -> None:
    """Evicting from RAM never deletes from Disk; recall() or evt_<id> pages it back verbatim."""
    store, mmu = _make_mmu(MMUConfig(max_ram_items=3))
    r1 = store.start_run("init")
    e_global, ax_g, _ = mmu.ingest_event(
        r1.run_id,
        EventKind.USER_MESSAGE,
        "Global invariant: always keep raw event history immutable on Disk.",
    )
    assert ax_g.authority == AuthorityKind.USER_EXPLICIT

    scaffolding_ids: list[int] = []
    for i in range(4):
        r = store.start_run(f"read {i}")
        ev, ax, _ = mmu.ingest_event(
            r.run_id,
            EventKind.TOOL_UNIT,
            f"TOOL read_file(src/mod_{i}.py)\nRESULT:\n# file {i} body",
            tool_name="read_file",
        )
        assert ax.epistemic_kind == EpistemicKind.SCAFFOLDING
        scaffolding_ids.append(ev.id)

    ram_ids = {ev.id for ev, _ in store.get_ram_items()}
    assert len(ram_ids) <= 3
    # Global user decision must survive RAM eviction ahead of scaffolding
    assert e_global.id in ram_ids

    evicted = [sid for sid in scaffolding_ids if sid not in ram_ids]
    assert evicted, "Expected at least one scaffolding event evicted from RAM"
    target = evicted[0]

    # Still intact on Disk and recallable verbatim via explicit evt_<id> reference
    l1 = mmu.assemble_l1(f"Please inspect evt_{target} verbatim.", mutate_ram=True)
    by_id = {e.event_id: e for e in l1.entries}
    assert target in by_id
    assert by_id[target].mode == "VERBATIM"

    # Promoted back into RAM after verbatim recall
    assert target in {ev.id for ev, _ in store.get_ram_items()}
    store.close()


def test_replay_pipeline_keeps_l1_bounded() -> None:
    """Replaying multiple runs keeps L1 bounded while Disk grows monotonically."""
    store, mmu = _make_mmu(MMUConfig(l1_budget_tokens=400, max_ram_items=10))
    runs = [
        ParsedRun(
            user_prompt=f"Task {i}: update module_{i}.py and verify constraints",
            events=[
                ParsedEvent(
                    kind=EventKind.TOOL_UNIT,
                    tool_name="read_file",
                    content=f"TOOL read_file(src/module_{i}.py)\nRESULT:\n" + ("line\n" * 80),
                ),
                ParsedEvent(
                    kind=EventKind.ASSISTANT_TEXT,
                    content=f"Updated src/module_{i}.py and tests passed.",
                ),
            ],
        )
        for i in range(1, 9)
    ]

    report = replay_runs(mmu, runs, budget_tokens=400)
    assert report.runs_replayed == 8
    assert report.total_disk_events == 24
    assert report.final_ram_events <= 10
    assert report.max_l1_tokens <= 400
    assert report.total_raw_tokens > report.max_l1_tokens
    store.close()


def test_gemini_decisions_payload_encoding_schema() -> None:
    """Verify GeminiDecisionsProvider question encoding produces valid public wire payloads."""
    noul_payload = GeminiDecisionsProvider._encode_question(
        NoulSpec(instructions="Does X hold?", true_criteria="Yes", false_criteria="No")
    )
    choice_payload = GeminiDecisionsProvider._encode_question(
        ChoiceSpec(instructions="Pick one", criteria={"A": "opt A", "B": "opt B"})
    )

    assert noul_payload["type"] == "noul"
    assert noul_payload["instructions"] == "Does X hold?"
    assert noul_payload["criteria"]["true_description"] == "Yes"
    assert noul_payload["criteria"]["false_description"] == "No"

    assert choice_payload["type"] == "choice"
    assert choice_payload["instructions"] == "Pick one"
    assert choice_payload["criteria"] == {"A": "opt A", "B": "opt B"}


def test_batched_run_ingest_and_scaffolding_fast_path() -> None:
    """Batching Layer-1 and skipping LLM Layer-2 for read scaffolding slashes Decision Model calls."""
    store = KernelStore(":memory:")
    provider = MockDecisionProvider()
    mmu = CognitiveMMU(store=store, provider=provider, config=MMUConfig(layer1_batch_size=24))

    r1 = store.start_run("inspect repo")
    items = [
        (EventKind.USER_MESSAGE, "Decision: check all files under src/.", None, None),
        *[
            (EventKind.TOOL_UNIT, f"TOOL read_file(src/f_{i}.py)\nRESULT:\n# body {i}", "read_file", None)
            for i in range(15)
        ],
        (EventKind.ASSISTANT_TEXT, "Found root cause in src/f_3.py.", None, None),
    ]
    mmu.ingest_run_events(r1.run_id, items)

    # 17 events would have been 33 sequential calls before batching;
    # with Layer-1 batching (1 call) + scaffolding fast-path (only 1 substantive link call) = 2 calls!
    assert provider.total_calls <= 3
    assert len(store.list_all_events()) == 17
    store.close()


def test_xray_html_generation(tmp_path) -> None:
    """X-Ray Inspector exports self-contained HTML from any kernellm SQLite DB."""
    from kernellm.xray import build_xray_html

    db_path = tmp_path / "test.sqlite"
    store = KernelStore(db_path)
    mmu = CognitiveMMU(store=store, provider=MockDecisionProvider())
    r1 = store.start_run("test")
    mmu.ingest_event(r1.run_id, EventKind.USER_MESSAGE, "Decision: zero LLM prose in L1.")
    store.close()

    out = build_xray_html(db_path, out_path=tmp_path / "xray.html")
    html = out.read_text(encoding="utf-8")
    assert "KerneLLM — X-Ray Inspector" in html
    assert "zero LLM prose in L1." in html
