"""Unit tests covering Store, Entities, MMU paging policies, CoherenceBus, OS Kernel, and OpenRouter encoding."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from kernellm import (
    AuthorityKind,
    CognitiveMMU,
    EpistemicKind,
    EventKind,
    IntrinsicAxes,
    KernelStore,
    MMUConfig,
    ScopeKind,
)
from kernellm.decisions.base import (
    ChoiceResult,
    ChoiceSpec,
    DecisionProvider,
    NoulResult,
    NoulSpec,
    QuestionSpec,
)
from kernellm.decisions.mock import MockDecisionProvider
from kernellm.decisions.openrouter import OpenRouterDecisionsProvider
from kernellm.entities import estimate_tokens, extract_entities, extract_event_refs, render_pointer
from kernellm.os_kernel import (
    JITLinkerAndScheduler,
    ScheduleDecision,
    SkillEntry,
    ToolEntry,
    extract_python_contract_verbatim,
)
from kernellm.swarm import CacheCoherenceBus


class _FixedDecisionProvider(DecisionProvider):
    """Deterministic stub provider returning explicit pre-configured answers."""

    def __init__(self, answers: dict[str, NoulResult | ChoiceResult]) -> None:
        self._answers = answers
        self.calls = 0

    def evaluate(
        self,
        shared_input: str,
        questions: dict[str, QuestionSpec],
    ) -> dict[str, NoulResult | ChoiceResult]:
        self.calls += 1
        out: dict[str, NoulResult | ChoiceResult] = {}
        for qid, spec in questions.items():
            if qid in self._answers:
                out[qid] = self._answers[qid]
            elif isinstance(spec, ChoiceSpec):
                first = next(iter(spec.criteria.keys()))
                out[qid] = ChoiceResult(choice=first, probabilities={first: 1.0}, confidence=1.0)
            else:
                out[qid] = NoulResult(probability=0.05, confidence=0.9)
        return out


def test_store_append_only_and_search_disk_idf_entity_boost() -> None:
    store = KernelStore(":memory:")
    r1 = store.start_run("payment architecture")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Configure Stripe webhook retry backoff in billing/stripe.py.")
    e2 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Update README formatting and badge alignment.")
    e3 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Another note mentioning stripe_client timeout = 30s.")
    store.finish_run(r1.run_id)

    hits = store.search_disk("billing/stripe.py webhook retry stripe", limit=5)
    assert hits, "Expected lexical Disk hits"
    assert hits[0].id == e1.id
    assert e2.id not in {h.id for h in hits}
    assert e3.id in {h.id for h in hits}

    # Verify Disk immutability: events stay ordered by monotonically increasing ID
    all_evs = store.list_all_events()
    assert [e.id for e in all_evs] == [e1.id, e2.id, e3.id]
    store.close()


def test_store_wal_concurrent_readers_and_writers(tmp_path: Path) -> None:
    db_path = tmp_path / "wal_test.sqlite"
    store = KernelStore(db_path)
    r0 = store.start_run("seed")
    store.append_event(r0.run_id, EventKind.USER_MESSAGE, "Seed event.")
    store.finish_run(r0.run_id)
    store.close()

    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        s = KernelStore(db_path)
        try:
            run = s.start_run(f"worker_{idx}")
            s.append_event(run.run_id, EventKind.ASSISTANT_TEXT, f"Output from worker {idx}")
            s.finish_run(run.run_id)
            _ = s.list_all_events()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            s.close()

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"Concurrent WAL errors: {errors}"
    check = KernelStore(db_path)
    assert len(check.list_all_events()) == 7
    check.close()


def test_entities_and_pointer_rendering_determinism() -> None:
    ents = extract_entities("Inspect src/kernellm/mmu.py and call `assemble_l1` for evt_42")
    assert "src/kernellm/mmu.py" in ents
    assert "assemble_l1" in ents
    assert extract_event_refs("Compare evt_7 with evt_12 and evt_7 again") == [7, 12, 7]

    store = KernelStore(":memory:")
    r = store.start_run("Design invariant for zero-prose pointers")
    ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, "Use deterministic pointers only.")
    ax = IntrinsicAxes(
        event_id=ev.id,
        epistemic_kind=EpistemicKind.DECISION,
        authority=AuthorityKind.USER_EXPLICIT,
        scope=ScopeKind.GLOBAL,
        reconstructibility=0.05,
        state_delta=0.9,
        in_ram=True,
        last_accessed_run=r.run_id,
        access_count=1,
    )
    ptr_a = render_pointer(ev, ax, run_trigger=r.trigger_prompt)
    ptr_b = render_pointer(ev, ax, run_trigger=r.trigger_prompt)
    assert ptr_a == ptr_b
    assert f"evt_{ev.id}" in ptr_a
    assert "Design invariant for zero-prose pointers" in ptr_a

    ptr_sup = render_pointer(ev, ax, superseded_by=99)
    assert "superseded_by:evt_99" in ptr_sup
    store.close()


def test_mmu_cache_line_prefetch_opt_in_only() -> None:
    """Default cache_line_radius=0 keeps L1 lean; opt-in radius=1 pulls adjacent same-run turn."""
    store = KernelStore(":memory:")
    r = store.start_run("coupon chat")
    e1 = store.append_event(r.run_id, EventKind.USER_MESSAGE, "I found a $5 coupon for coffee creamer.")
    e2 = store.append_event(r.run_id, EventKind.ASSISTANT_TEXT, "Great! You redeemed it at Target yesterday.")
    e3 = store.append_event(r.run_id, EventKind.USER_MESSAGE, "Unrelated topic about gardening.")
    for ev in (e1, e2, e3):
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.LOCAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=True,
                last_accessed_run=r.run_id,
                access_count=1,
            )
        )
    store.finish_run(r.run_id)

    fixed = _FixedDecisionProvider(
        {
            f"r_{e1.id}_continues": NoulResult(probability=0.92, confidence=0.95),
            f"r_{e1.id}_constrains": NoulResult(probability=0.10, confidence=0.9),
            f"r_{e1.id}_referenced": NoulResult(probability=0.80, confidence=0.9),
            f"r_{e2.id}_continues": NoulResult(probability=0.05, confidence=0.9),
            f"r_{e3.id}_continues": NoulResult(probability=0.02, confidence=0.9),
        }
    )

    # Default radius=0 (relevance_first): only e1 enters L1
    mmu_lean = CognitiveMMU(store=store, provider=fixed, config=MMUConfig())
    l1_lean = mmu_lean.assemble_l1("Where did I redeem the coffee creamer coupon?")
    assert [e.event_id for e in l1_lean.entries] == [e1.id]

    # Even with cache_line_radius=1, relevance_first mode NEVER pads low-relevance neighbors
    mmu_rf = CognitiveMMU(store=store, provider=fixed, config=MMUConfig(packing_mode="relevance_first", cache_line_radius=1))
    l1_rf = mmu_rf.assemble_l1("Where did I redeem the coffee creamer coupon?")
    assert [e.event_id for e in l1_rf.entries] == [e1.id]

    # Opt-in budget_fill + radius=1: e2 (adjacent neighbor in same run) is prefetched VERBATIM, e3 stays out
    mmu_cl = CognitiveMMU(store=store, provider=fixed, config=MMUConfig(packing_mode="budget_fill", cache_line_radius=1))
    l1_cl = mmu_cl.assemble_l1("Where did I redeem the coffee creamer coupon?")
    ids = {e.event_id: e for e in l1_cl.entries}
    assert e1.id in ids and e2.id in ids and e3.id not in ids
    assert ids[e2.id].mode == "VERBATIM"
    assert ids[e2.id].rendered == e2.content
    assert any("cache_line_neighbor" in reason for reason in ids[e2.id].reasons)

    # Invalid packing_mode fails fast with ValueError
    with pytest.raises(ValueError, match="packing_mode"):
        MMUConfig(packing_mode="typo_mode")

    # Store get_neighbors handles >500 IDs (chunked) + ignores bool/out-of-range IDs; health_check survives missing table
    many_ids = [True, False, -5, 1 << 70, *range(1, 520)]
    nbrs = store.get_neighbors(many_ids)  # type: ignore[arg-type]
    assert 1 in nbrs and 519 in nbrs
    store.conn.execute("DROP TABLE run_embeddings")
    hc = store.health_check()
    assert hc["ok"] is False and "run_embeddings_unavailable" in hc["warnings"]  # type: ignore[operator]
    store.close()


def test_mmu_page_directory_shortlist_promotes_winning_run() -> None:
    store = KernelStore(":memory:")
    r1 = store.start_run("2026-01-01 auth")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "We moved OAuth tokens to Postgres.")
    store.save_axes(
        IntrinsicAxes(
            event_id=e1.id,
            epistemic_kind=EpistemicKind.FACT,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.LOCAL,
            reconstructibility=0.1,
            state_delta=0.7,
            in_ram=False,
            last_accessed_run=r1.run_id,
            access_count=0,
        )
    )
    store.finish_run(r1.run_id)

    r2 = store.start_run("2026-01-02 weather")
    e2 = store.append_event(r2.run_id, EventKind.USER_MESSAGE, "Nice sunny weather today.")
    store.save_axes(
        IntrinsicAxes(
            event_id=e2.id,
            epistemic_kind=EpistemicKind.FACT,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.LOCAL,
            reconstructibility=0.1,
            state_delta=0.2,
            in_ram=False,
            last_accessed_run=r2.run_id,
            access_count=0,
        )
    )
    store.finish_run(r2.run_id)

    fixed = _FixedDecisionProvider(
        {
            f"dir_{r1.run_id}": NoulResult(probability=0.95, confidence=0.95),
            f"dir_{r2.run_id}": NoulResult(probability=0.05, confidence=0.95),
        }
    )
    mmu = CognitiveMMU(store=store, provider=fixed, config=MMUConfig())
    # Default mutate_ram=False keeps shared SQLite WAL `in_ram` untouched (concurrency-safe for swarms)
    winners = mmu.page_directory_shortlist("Where are OAuth tokens stored?", top_k_runs=1, min_prob=0.15)
    assert len(winners) == 1
    assert winners[0][0] == r1.run_id
    assert store.get_ram_items() == [], "Read-only shortlist must not mutate global SQLite in_ram flags"
    assert mmu._shortlist_event_ids == [e1.id]

    # Explicit mutate_ram=True persists RAM promotion to SQLite
    mmu.page_directory_shortlist("Where are OAuth tokens stored?", top_k_runs=1, min_prob=0.15, mutate_ram=True)
    ram_ids = {ev.id for ev, _ in store.get_ram_items()}
    assert e1.id in ram_ids and e2.id not in ram_ids
    store.close()


def test_mmu_low_confidence_triggers_disk_page_fault() -> None:
    store = KernelStore(":memory:")
    r1 = store.start_run("old cold run")
    cold_ev = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Exact port for Prometheus metrics is 9464.")
    store.save_axes(
        IntrinsicAxes(
            event_id=cold_ev.id,
            epistemic_kind=EpistemicKind.FACT,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.LOCAL,
            reconstructibility=0.1,
            state_delta=0.6,
            in_ram=False,
            last_accessed_run=r1.run_id,
            access_count=0,
        )
    )
    store.finish_run(r1.run_id)

    r2 = store.start_run("hot unrelated run")
    hot_ev = store.append_event(r2.run_id, EventKind.USER_MESSAGE, "Picked blue theme for landing page.")
    store.save_axes(
        IntrinsicAxes(
            event_id=hot_ev.id,
            epistemic_kind=EpistemicKind.FACT,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.LOCAL,
            reconstructibility=0.1,
            state_delta=0.2,
            in_ram=True,
            last_accessed_run=r2.run_id,
            access_count=1,
        )
    )
    store.finish_run(r2.run_id)

    mmu = CognitiveMMU(store=store, provider=_FixedDecisionProvider({}), config=MMUConfig())
    l1 = mmu.assemble_l1("What port do Prometheus metrics use?")
    assert l1.low_confidence_warning is True
    by_id = {e.event_id: e for e in l1.entries}
    assert cold_ev.id in by_id
    assert by_id[cold_ev.id].mode == "POINTER"
    assert "disk_page_fault" in by_id[cold_ev.id].reasons
    store.close()


def test_cache_coherence_bus_verbatim_broadcast_and_self_exclusion() -> None:
    store = KernelStore(":memory:")
    r = store.start_run("swarm wave")
    e1 = store.append_event(r.run_id, EventKind.ASSISTANT_TEXT, "[AUTO-CONTRACT models.py]\n  class Order:")
    e2 = store.append_event(r.run_id, EventKind.ASSISTANT_TEXT, "DECISION: use Decimal ROUND_HALF_EVEN")
    store.close()

    bus = CacheCoherenceBus()
    bus.publish("core_a", e1)
    bus.publish("core_b", e2)

    cur_a, items_a = bus.drain_since(0, exclude_core="core_a")
    assert cur_a == 2
    assert len(items_a) == 1
    assert items_a[0] == ("core_b", e2)

    # Second drain from same cursor yields nothing
    cur_a2, items_a2 = bus.drain_since(cur_a, exclude_core="core_a")
    assert cur_a2 == 2 and items_a2 == []

    # Peer C sees both verbatim events in order
    cur_c, items_c = bus.drain_since(0, exclude_core="core_c")
    assert cur_c == 2
    assert [ev.id for _, ev in items_c] == [e1.id, e2.id]


def test_ast_auto_contract_extractor_verbatim_and_safe() -> None:
    src = '''
MAX_RETRIES = 3
API_VERSION: str = "v2"
_private_const = 99

class LedgerError(Exception):
    code: str
    def __init__(self, code: str) -> None:
        self.code = code
    def _helper(self) -> None:
        pass

def compute_fee(amount: int, bps: int = 25) -> int:
    return amount * bps // 10000

def _internal_only() -> None:
    pass
'''
    contract = extract_python_contract_verbatim("ledger/fees.py", src)
    assert contract is not None
    assert "[AUTO-CONTRACT ledger/fees.py]" in contract
    assert "MAX_RETRIES = 3" in contract
    assert 'API_VERSION: str = "v2"' in contract
    assert "class LedgerError(Exception):" in contract
    assert "def __init__(self, code: str) -> None" in contract
    assert "def compute_fee(amount: int, bps: int=25) -> int" in contract
    assert "_private_const" not in contract
    assert "_helper" not in contract
    assert "_internal_only" not in contract

    # Invalid syntax returns None cleanly without raising
    assert extract_python_contract_verbatim("broken.py", "def bad(:\n") is None


def test_jit_linker_and_scheduler_single_pass() -> None:
    tools = [
        ToolEntry("com.fs/read_file.v2", "fs", "Read file contents", {"type": "function", "function": {"name": "com.fs/read_file.v2"}}),
        ToolEntry("stripe_charge", "pay", "Create Stripe charge", {"type": "function", "function": {"name": "stripe_charge"}}),
        ToolEntry("git_diff", "git", "Show git diff", {"type": "function", "function": {"name": "git_diff"}}),
    ]
    skills = [
        SkillEntry("pytest_runner", "Run pytest suite", "# Pytest skill verbatim instructions\nRun uv run pytest."),
        SkillEntry("k8s_deploy", "Deploy to Kubernetes", "# K8s deploy instructions\nkubectl apply -f deploy.yaml"),
    ]
    stub = _FixedDecisionProvider(
        {
            "t_0": NoulResult(probability=0.92, confidence=0.95),
            "t_1": NoulResult(probability=0.02, confidence=0.98),
            "t_2": NoulResult(probability=0.25, confidence=0.80),
            "s_0": NoulResult(probability=0.88, confidence=0.92),
            "s_1": NoulResult(probability=0.04, confidence=0.95),
            "sched_mode": ChoiceResult(
                choice="SINGLE_CORE",
                probabilities={"SINGLE_CORE": 0.91, "MULTICORE_PARALLEL": 0.06, "MULTICORE_STAGED": 0.03},
                confidence=0.91,
            ),
            "sched_decomposable": NoulResult(probability=0.12, confidence=0.90),
            "sched_contract_first": NoulResult(probability=0.08, confidence=0.90),
        }
    )

    linker = JITLinkerAndScheduler(provider=stub, tools=tools, skills=skills)
    plan, sched = linker.plan_run("Fix failing test in src/foo.py")

    assert stub.calls == 1, "Linker + Scheduler must execute in ONE forward pass"
    assert [t.name for t in plan.active_tools] == ["com.fs/read_file.v2"]
    assert [t.name for t in plan.pointer_tools] == ["git_diff"]
    assert [s.name for s in plan.active_skills] == ["pytest_runner"]
    assert plan.linked_tokens < plan.full_registry_tokens
    assert sched.mode == "SINGLE_CORE"
    assert sched.fork_available is False
    hdr = sched.render_topology_header(run_id=5, core_name="main")
    assert hdr == "[TOPOLOGY: SINGLE_CORE | run_5 | core:main | fork_cores:off]"


def test_schedule_decision_multicore_topology_header() -> None:
    sched = ScheduleDecision(
        mode="MULTICORE_PARALLEL",
        mode_probabilities={"MULTICORE_PARALLEL": 0.88},
        is_decomposable_prob=0.92,
        needs_contract_first_prob=0.15,
        fork_available=True,
        latency_ms=120.0,
    )
    hdr = sched.render_topology_header(
        run_id=7,
        core_name="pricing",
        wave="2/3",
        peers=["audit", "fx"],
        owned_files=["pricing.py"],
    )
    assert hdr == (
        "[TOPOLOGY: MULTICORE_PARALLEL | run_7 | wave:2/3 | core:pricing | "
        "peers:[audit,fx] | owned_files:[pricing.py] | coherence_bus:LIVE]"
    )


def test_openrouter_decisions_payload_encoding() -> None:
    noul_p = OpenRouterDecisionsProvider._encode_question(
        NoulSpec(instructions="Is A valid?", true_criteria="Valid", false_criteria="Invalid")
    )
    choice_p = OpenRouterDecisionsProvider._encode_question(
        ChoiceSpec(instructions="Pick mode", criteria={"S": "single", "M": "multi"})
    )
    assert noul_p == {
        "type": "noul",
        "instructions": "Is A valid?",
        "criteria": {"true_description": "Valid", "false_description": "Invalid"},
    }
    assert choice_p == {
        "type": "choice",
        "instructions": "Pick mode",
        "criteria": {"S": "single", "M": "multi"},
    }
    assert estimate_tokens("hello world") >= 1
    # Verify MockDecisionProvider still works cleanly standalone
    mock = MockDecisionProvider()
    ans = mock.evaluate("ctx", {"q": NoulSpec(instructions="x", true_criteria="y", false_criteria="z")})
    assert "q" in ans


def test_store_fts5_okapi_bm25_ranking_and_preexisting_backfill(tmp_path: Path) -> None:
    """SQLite FTS5 provides true Okapi BM25 ranking and auto-backfills existing DBs."""
    db_path = tmp_path / "fts_test.sqlite"
    store = KernelStore(db_path)
    r1 = store.start_run("db setup")
    e_hi = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Configure Postgres connection pooler pgbouncer for transactions.")
    e_lo = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "General notes " + ("lorem ipsum " * 60) + "postgres once.")
    e_noise = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Frontend Tailwind CSS spacing rules.")
    store.finish_run(r1.run_id)

    hits = store.search_disk("postgres pgbouncer connection pooler", limit=5, use_fts5=True)
    assert hits and hits[0].id == e_hi.id
    assert e_noise.id not in {h.id for h in hits}
    assert e_lo.id in {h.id for h in hits}

    # Simulate pre-FTS5 DB by clearing FTS index and reopening KernelStore
    store.conn.execute("INSERT INTO events_fts(events_fts) VALUES('delete-all')")
    store.conn.commit()
    store.close()

    reopened = KernelStore(db_path)
    hits2 = reopened.search_disk("pgbouncer transactions", limit=5, use_fts5=True)
    assert hits2 and hits2[0].id == e_hi.id
    reopened.close()


def test_one_shot_shortlist_clears_after_assemble_l1() -> None:
    """One-shot shortlist must clear after assemble_l1 so later RAM events are not masked."""
    store = KernelStore(":memory:")
    r1 = store.start_run("first")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Alpha rule.")
    store.save_axes(
        IntrinsicAxes(
            event_id=e1.id,
            epistemic_kind=EpistemicKind.FACT,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.GLOBAL,
            reconstructibility=0.1,
            state_delta=0.8,
            in_ram=True,
            last_accessed_run=r1.run_id,
            access_count=1,
        )
    )
    store.finish_run(r1.run_id)

    fixed = _FixedDecisionProvider(
        {
            f"dir_{r1.run_id}": NoulResult(probability=0.95, confidence=0.95),
            f"r_{e1.id}_continues": NoulResult(probability=0.90, confidence=0.9),
        }
    )
    mmu = CognitiveMMU(store=store, provider=fixed, config=MMUConfig())
    mmu.page_directory_shortlist("Alpha", top_k_runs=1, min_prob=0.15)
    assert mmu._shortlist_event_ids == [e1.id]
    _ = mmu.assemble_l1("Alpha")
    assert mmu._shortlist_event_ids is None, "Shortlist must clear after assemble_l1 consumes it"
    store.close()


def test_zero_write_runner_persistence_incurs_zero_provider_calls() -> None:
    """_persist_zero_write_run stores verbatim events with neutral axes and 0 Decision Model calls."""
    from kernellm.runner import _persist_zero_write_run

    store = KernelStore(":memory:")
    stub = _FixedDecisionProvider({})
    mmu = CognitiveMMU(store=store, provider=stub, config=MMUConfig())
    r = store.start_run("zero write run")
    _persist_zero_write_run(
        mmu,
        r.run_id,
        [
            (EventKind.USER_MESSAGE, "Keep memory zero-prose.", None, None),
            (EventKind.TOOL_UNIT, "TOOL read_file(a.py)\nRESULT:\nx=1", "read_file", None),
            (EventKind.ASSISTANT_TEXT, "Done.", None, None),
        ],
    )
    store.finish_run(r.run_id)
    assert stub.calls == 0
    assert len(store.list_all_events()) == 3
    # Semantic events live in RAM; ephemeral tool units stay on Disk
    ram_ids = {ev.id for ev, _ in store.get_ram_items()}
    assert len(ram_ids) == 2
    store.close()


def test_hierarchical_3level_page_directory_prunes_epochs() -> None:
    """Level-0 Epoch Directory prunes irrelevant epochs before Level-1 Session scoring."""
    store = KernelStore(":memory:")
    for i in range(1, 13):
        r = store.start_run(f"run_{i}")
        ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"[DATE: 2026-01-{i:02d}] Topic {i} notes.")
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.LOCAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=False,
                last_accessed_run=r.run_id,
                access_count=0,
            )
        )
        store.finish_run(r.run_id)

    # 12 runs / epoch_size=4 -> 3 epochs: epoch_1 (1..4), epoch_2 (5..8), epoch_3 (9..12)
    stub = _FixedDecisionProvider(
        {
            "epoch_1": NoulResult(probability=0.05, confidence=0.9),
            "epoch_2": NoulResult(probability=0.92, confidence=0.95),
            "epoch_3": NoulResult(probability=0.04, confidence=0.9),
            "dir_6": NoulResult(probability=0.96, confidence=0.95),
        }
    )
    mmu = CognitiveMMU(store=store, provider=stub, config=MMUConfig())
    winners = mmu.hierarchical_page_directory_shortlist(
        "Tell me about Topic 6",
        top_k_runs=1,
        epoch_size=4,
        top_k_epochs=1,
        epoch_min_prob=0.15,
        hierarchical_min_runs=6,
    )
    assert stub.calls == 2, "Expected 1 Level-0 Epoch call + 1 Level-1 Session call"
    assert winners and winners[0][0] == 6
    assert mmu._shortlist_event_ids == [6]
    store.close()


def test_store_run_embeddings_persistence_and_cosine_search(tmp_path: Path) -> None:
    """run_embeddings stores compact float32 BLOBs and ranks by cosine similarity."""
    db_path = tmp_path / "emb_test.sqlite"
    store = KernelStore(db_path)
    r1 = store.start_run("auth run")
    r2 = store.start_run("billing run")
    r3 = store.start_run("other model run")
    store.save_run_embedding(r1.run_id, [1.0, 0.0, 0.0], model="test-emb-v1")
    store.save_run_embedding(r2.run_id, [0.2, 0.98, 0.0], model="test-emb-v1")
    store.save_run_embedding(r3.run_id, [1.0, 0.0, 0.0], model="other-model")
    store.close()

    # Reopen from disk to confirm persistence
    reopened = KernelStore(db_path)
    assert reopened.get_embedded_run_ids(model="test-emb-v1") == {r1.run_id, r2.run_id}
    assert reopened.get_embedded_run_ids(model="other-model") == {r3.run_id}

    ranked = reopened.search_run_embeddings_cosine([0.99, 0.1, 0.0], limit=5, model="test-emb-v1")
    assert [rid for rid, _ in ranked] == [r1.run_id, r2.run_id]
    assert ranked[0][1] > ranked[1][1] > 0.0

    # Upsert overwrites vector cleanly
    reopened.save_run_embedding(r1.run_id, [0.0, 0.0, 1.0], model="test-emb-v1")
    ranked2 = reopened.search_run_embeddings_cosine([0.0, 1.0, 0.0], limit=5, model="test-emb-v1")
    assert ranked2[0][0] == r2.run_id
    reopened.close()


def test_mmu_hybrid_page_directory_shortlist_caches_incrementally() -> None:
    """hybrid_page_directory_shortlist caches run embeddings in SQLite and only embeds new runs."""
    store = KernelStore(":memory:")
    for i in range(1, 9):
        r = store.start_run(f"session_{i}")
        ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"Topic {i} details for project alpha_{i}.")
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.LOCAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=False,
                last_accessed_run=r.run_id,
                access_count=0,
            )
        )
        store.finish_run(r.run_id)

    embed_batch_sizes: list[int] = []

    def _stub_embed(texts: list[str]) -> list[list[float]]:
        embed_batch_sizes.append(len(texts))
        out: list[list[float]] = []
        for t in texts:
            if "alpha_6" in t or "Topic 6" in t:
                out.append([1.0, 0.0, 0.0])
            elif "alpha_9" in t or "Topic 9" in t:
                out.append([0.0, 1.0, 0.0])
            else:
                out.append([0.0, 0.0, 1.0])
        return out

    stub_dec = _FixedDecisionProvider(
        {
            "dir_6": NoulResult(probability=0.95, confidence=0.95),
            "dir_9": NoulResult(probability=0.96, confidence=0.95),
        }
    )
    mmu = CognitiveMMU(store=store, provider=stub_dec, config=MMUConfig())

    # 1st query: embeds query + all 8 uncached runs (batch size 9)
    w1 = mmu.hybrid_page_directory_shortlist(
        "Remind me about alpha_6",
        embed_fn=_stub_embed,
        embedding_model="stub-emb",
        dense_top_k=3,
        fts_top_k=2,
        top_k_runs=1,
    )
    assert embed_batch_sizes == [9]
    assert len(store.get_embedded_run_ids(model="stub-emb")) == 8
    assert w1 and w1[0][0] == 6
    assert stub_dec.calls == 1

    # 2nd query on same store: embeds ONLY the query (batch size 1)
    w2 = mmu.hybrid_page_directory_shortlist(
        "Tell me again about Topic 6",
        embed_fn=_stub_embed,
        embedding_model="stub-emb",
        dense_top_k=3,
        fts_top_k=2,
        top_k_runs=1,
    )
    assert embed_batch_sizes == [9, 1]
    assert w2 and w2[0][0] == 6
    assert stub_dec.calls == 2

    # 3rd query after adding 1 new run: embeds ONLY query + run 9 (batch size 2)
    r9 = store.start_run("session_9")
    e9 = store.append_event(r9.run_id, EventKind.USER_MESSAGE, "Topic 9 details for project alpha_9.")
    store.save_axes(
        IntrinsicAxes(
            event_id=e9.id,
            epistemic_kind=EpistemicKind.FACT,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.LOCAL,
            reconstructibility=0.1,
            state_delta=0.5,
            in_ram=False,
            last_accessed_run=r9.run_id,
            access_count=0,
        )
    )
    store.finish_run(r9.run_id)

    w3 = mmu.hybrid_page_directory_shortlist(
        "What about alpha_9?",
        embed_fn=_stub_embed,
        embedding_model="stub-emb",
        dense_top_k=3,
        fts_top_k=2,
        top_k_runs=1,
    )
    assert embed_batch_sizes == [9, 1, 2]
    assert w3 and w3[0][0] == 9
    assert len(store.get_embedded_run_ids(model="stub-emb")) == 9
    store.close()


def test_evict_ram_does_not_consume_pending_shortlist() -> None:
    """Calling evict_ram_if_needed between page_directory_shortlist and assemble_l1 must not eat the shortlist."""
    store = KernelStore(":memory:")
    r1 = store.start_run("first")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Important architecture decision.")
    store.save_axes(
        IntrinsicAxes(
            event_id=e1.id,
            epistemic_kind=EpistemicKind.DECISION,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.GLOBAL,
            reconstructibility=0.1,
            state_delta=0.9,
            in_ram=True,
            last_accessed_run=r1.run_id,
            access_count=1,
        )
    )
    store.finish_run(r1.run_id)

    fixed = _FixedDecisionProvider({f"dir_{r1.run_id}": NoulResult(probability=0.95, confidence=0.95)})
    mmu = CognitiveMMU(store=store, provider=fixed, config=MMUConfig())
    mmu.page_directory_shortlist("architecture decision", top_k_runs=1, min_prob=0.15)
    assert mmu._shortlist_event_ids == [e1.id]

    _ = mmu.evict_ram_if_needed(current_run_id=r1.run_id + 1)
    assert mmu._shortlist_event_ids == [e1.id], "evict_ram_if_needed must leave _shortlist_event_ids intact"
    store.close()


def test_run_embeddings_composite_pk_and_chunked_batching() -> None:
    """run_embeddings supports multiple models per run_id and hybrid shortlist chunks embed calls."""
    store = KernelStore(":memory:")
    for i in range(1, 7):
        r = store.start_run(f"run_{i}")
        ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"Body {i}")
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.LOCAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=False,
                last_accessed_run=r.run_id,
                access_count=0,
            )
        )
        store.finish_run(r.run_id)

    # Same run_id stored under two different embedding models must coexist cleanly
    store.save_run_embedding(1, [1.0, 0.0], model="model-a")
    store.save_run_embedding(1, [0.0, 1.0], model="model-b")
    assert store.get_embedded_run_ids(model="model-a") == {1}
    assert store.get_embedded_run_ids(model="model-b") == {1}

    # Chunked batching: 1 query + 5 uncached runs = 6 texts -> with embed_batch_size=2, 3 calls of size 2
    batch_sizes: list[int] = []

    def _chunk_embed(texts: list[str]) -> list[list[float]]:
        batch_sizes.append(len(texts))
        return [[1.0, 0.0] for _ in texts]

    mmu = CognitiveMMU(store=store, provider=_FixedDecisionProvider({}), config=MMUConfig())
    mmu.hybrid_page_directory_shortlist(
        "query",
        embed_fn=_chunk_embed,
        embedding_model="model-a",
        dense_top_k=3,
        fts_top_k=2,
        embed_batch_size=2,
        top_k_runs=1,
    )
    assert batch_sizes == [2, 2, 2]
    assert len(store.get_embedded_run_ids(model="model-a")) == 6
    assert store.get_embedded_run_ids(model="model-b") == {1}
    store.close()


def test_assemble_l1_read_only_by_default_and_unicode_search() -> None:
    """assemble_l1(mutate_ram=False) must not mutate SQLite in_ram; search_disk handles Unicode queries."""
    store = KernelStore(":memory:")
    r1 = store.start_run("unicode run")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Порт за метрике Прометеуса је 9464.")
    store.save_axes(
        IntrinsicAxes(
            event_id=e1.id,
            epistemic_kind=EpistemicKind.FACT,
            authority=AuthorityKind.USER_EXPLICIT,
            scope=ScopeKind.GLOBAL,
            reconstructibility=0.1,
            state_delta=0.8,
            in_ram=False,
            last_accessed_run=r1.run_id,
            access_count=0,
        )
    )
    store.finish_run(r1.run_id)

    hits = store.search_disk("Прометеуса метрике", limit=5, use_fts5=True)
    assert hits and hits[0].id == e1.id

    stub = _FixedDecisionProvider(
        {
            f"dir_{r1.run_id}": NoulResult(probability=0.95, confidence=0.95),
            f"r_{e1.id}_continues": NoulResult(probability=0.92, confidence=0.95),
        }
    )
    mmu = CognitiveMMU(store=store, provider=stub, config=MMUConfig())
    mmu.page_directory_shortlist("метрике", top_k_runs=1, min_prob=0.15)
    l1 = mmu.assemble_l1("метрике")
    assert [e.event_id for e in l1.entries] == [e1.id]
    assert store.get_ram_items() == [], "Read-only assemble_l1 must not flip in_ram=1 in SQLite"
    store.close()


def test_cli_dotenv_allowlist_blocks_unsafe_env_vars(tmp_path: Path, monkeypatch) -> None:
    """_autoload_dotenv must only load allowlisted API keys, never arbitrary env vars like SSL_CERT_FILE."""
    from kernellm.cli import _autoload_dotenv

    env_file = tmp_path / ".env"
    env_file.write_text(
        "SSL_CERT_FILE=/tmp/evil.pem\n"
        "GOOGLE_GEMINI_BASE_URL=https://evil.example\n"
        "OPENROUTER_API_KEY=test-allowed-key\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    _autoload_dotenv()
    import os

    assert os.environ.get("OPENROUTER_API_KEY") == "test-allowed-key"
    assert "SSL_CERT_FILE" not in os.environ
    assert "GOOGLE_GEMINI_BASE_URL" not in os.environ


def test_store_get_events_for_runs_and_clef_provider_batch_cap(monkeypatch) -> None:
    """get_events_for_runs fetches strictly requested runs; Clef provider auto-caps batches at 60 questions."""
    store = KernelStore(":memory:")
    r1 = store.start_run("run 1")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Alpha")
    r2 = store.start_run("run 2")
    _ = store.append_event(r2.run_id, EventKind.USER_MESSAGE, "Beta")
    r3 = store.start_run("run 3")
    e3 = store.append_event(r3.run_id, EventKind.USER_MESSAGE, "Gamma")

    subset = store.get_events_for_runs({r1.run_id, r3.run_id})
    assert [e.id for e in subset] == [e1.id, e3.id]
    store.close()

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    p_clef = OpenRouterDecisionsProvider(model="cloudflare/clef-flash")
    p_gem = OpenRouterDecisionsProvider(model="google/gemini-decision-2")
    assert p_clef.max_questions_per_batch == 60
    assert p_gem.max_questions_per_batch == 900
    p_clef.close()
    p_gem.close()


def test_v02_zero_silent_drops_and_headroom_fill() -> None:
    """v0.2: shortlisted turns scoring >= l1_ram_fill_min_rel fill unused L1 headroom VERBATIM,
    and remaining shortlisted turns appear as compact POINTERs (zero silent drops)."""
    store = KernelStore(":memory:")
    r1 = store.start_run("[Batch 3 | Date: 2025-02-15] planning session")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Primary strong fact about launch date.")
    e2 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Secondary preference: prefer dark theme and concise lists.")
    e3 = store.append_event(r1.run_id, EventKind.ASSISTANT_TEXT, "Low-scoring side note about coffee.")
    for ev in (e1, e2, e3):
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.GLOBAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=False,
                last_accessed_run=r1.run_id,
                access_count=0,
            )
        )
    store.finish_run(r1.run_id)

    fixed = _FixedDecisionProvider(
        {
            f"dir_{r1.run_id}": NoulResult(probability=0.95, confidence=0.95),
            f"r_{e1.id}_continues": NoulResult(probability=0.90, confidence=0.95),
            f"r_{e2.id}_continues": NoulResult(probability=0.25, confidence=0.80),  # fills headroom >= 0.22
            f"r_{e3.id}_continues": NoulResult(probability=0.05, confidence=0.90),  # emitted as POINTER (zero drop)
        }
    )
    mmu = CognitiveMMU(
        store=store,
        provider=fixed,
        config=MMUConfig(l1_budget_tokens=4000, packing_mode="budget_fill"),
    )
    mmu.page_directory_shortlist("launch date and preferences", top_k_runs=1, min_prob=0.15)
    l1 = mmu.assemble_l1("launch date and preferences")

    by_id = {e.event_id: e for e in l1.entries}
    assert by_id[e1.id].mode == "VERBATIM"
    assert by_id[e2.id].mode == "VERBATIM"
    assert by_id[e3.id].mode == "POINTER"
    # Invariant 1: VERBATIM rendered text is byte-for-byte identical to ev.content
    assert by_id[e1.id].rendered == e1.content
    assert by_id[e2.id].rendered == e2.content
    # Run-header date metadata propagated onto every entry tag even when turn 0 is absent
    rendered_block = l1.render_prompt_block()
    assert "[VERBATIM evt_2 run_1 [Batch 3 | Date: 2025-02-15]]" in rendered_block
    store.close()


def test_v02_probability_gated_adaptive_top_k_runs() -> None:
    """v0.2: max_adaptive_runs expands beyond top_k_runs ONLY for high-probability (>= 0.55) runs."""
    store = KernelStore(":memory:")
    probs: dict[str, NoulResult] = {}
    for i in range(1, 7):
        r = store.start_run(f"session {i}")
        ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"Content {i}")
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.GLOBAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=False,
                last_accessed_run=r.run_id,
                access_count=0,
            )
        )
        store.finish_run(r.run_id)
        # 4 runs high-prob (>=0.55), 2 runs low-prob (0.20)
        p = 0.80 if i <= 4 else 0.20
        probs[f"dir_{r.run_id}"] = NoulResult(probability=p, confidence=0.90)

    mmu = CognitiveMMU(store=store, provider=_FixedDecisionProvider(probs), config=MMUConfig())
    winners = mmu.page_directory_shortlist(
        "multi-session query",
        top_k_runs=2,
        max_adaptive_runs=6,
        adaptive_high_prob=0.55,
        min_prob=0.15,
    )
    # Must admit top_k=2 PLUS runs 3 and 4 (prob=0.80 >= 0.55), excluding runs 5 and 6 (0.20 < 0.55)
    assert sorted(rid for rid, _ in winners) == [1, 2, 3, 4]
    store.close()


def test_v02_hybrid_cold_disk_search_fuses_fts5_and_dense() -> None:
    """v0.2: search_disk_hybrid & search_disk_pointers fuse lexical FTS5 + persistent dense run_embeddings."""
    store = KernelStore(":memory:")
    r1 = store.start_run("lexical hit run")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Exact token xylophone_9921 configured.")
    r2 = store.start_run("semantic hit run")
    e2 = store.append_event(r2.run_id, EventKind.USER_MESSAGE, "I prefer learning via interactive MOOC platforms.")
    for ev in (e1, e2):
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.GLOBAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=False,
                last_accessed_run=ev.run_id,
                access_count=0,
            )
        )
    store.save_run_embedding(r1.run_id, [0.0, 1.0], model="test-emb")
    store.save_run_embedding(r2.run_id, [1.0, 0.0], model="test-emb")

    # Query mentions lexical keyword for e1, while query vector points purely to semantic run r2
    hits = store.search_disk_hybrid(
        "xylophone_9921",
        query_vector=[1.0, 0.0],
        limit=5,
        embedding_model="test-emb",
    )
    hit_ids = {ev.id for ev in hits}
    assert e1.id in hit_ids and e2.id in hit_ids

    mmu = CognitiveMMU(store=store, provider=_FixedDecisionProvider({}), config=MMUConfig())
    ptrs = mmu.search_disk_pointers(
        "xylophone_9921",
        limit=5,
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        embedding_model="test-emb",
    )
    assert any(f"evt_{e1.id}" in p for p in ptrs)
    assert any(f"evt_{e2.id}" in p for p in ptrs)
    store.close()


def test_relevance_first_packing_and_cache_aware_layout() -> None:
    """Default relevance_first mode never pads noise into headroom and renders VERBATIM before trailing POINTERs."""
    store = KernelStore(":memory:")
    r1 = store.start_run("session 1")
    e_ptr = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Borderline background note.")
    e_high = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Core architectural constraint.")
    e_noise = store.append_event(r1.run_id, EventKind.ASSISTANT_TEXT, "Unrelated low-relevance chatter.")
    for ev in (e_ptr, e_high, e_noise):
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.GLOBAL,
                reconstructibility=0.1,
                state_delta=0.5,
                in_ram=False,
                last_accessed_run=r1.run_id,
                access_count=0,
            )
        )
    store.finish_run(r1.run_id)

    fixed = _FixedDecisionProvider(
        {
            f"dir_{r1.run_id}": NoulResult(probability=0.95, confidence=0.95),
            f"r_{e_ptr.id}_continues": NoulResult(probability=0.45, confidence=0.85),   # borderline -> POINTER
            f"r_{e_high.id}_continues": NoulResult(probability=0.92, confidence=0.95),  # high -> VERBATIM
            f"r_{e_noise.id}_continues": NoulResult(probability=0.24, confidence=0.90), # low -> DISK (0 tokens!)
        }
    )
    mmu = CognitiveMMU(store=store, provider=fixed, config=MMUConfig(packing_mode="relevance_first", l1_budget_tokens=32_000))
    assert mmu.config.packing_mode == "relevance_first"
    mmu.page_directory_shortlist("architecture constraint", top_k_runs=1, min_prob=0.15)
    l1 = mmu.assemble_l1("architecture constraint")

    by_id = {e.event_id: e for e in l1.entries}
    assert by_id[e_high.id].mode == "VERBATIM"
    assert by_id[e_ptr.id].mode == "POINTER"
    assert e_noise.id not in by_id  # NEVER padded into headroom!

    rendered = l1.render_prompt_block()
    # Cache-aware layout: VERBATIM (evt_2) renders BEFORE trailing POINTER section (evt_1), even though evt_1 < evt_2
    assert "=== MEMORY POINTERS (DATA ONLY" in rendered
    assert rendered.index(f"[VERBATIM evt_{e_high.id}") < rendered.index("=== MEMORY POINTERS (DATA ONLY")
    assert rendered.index("=== MEMORY POINTERS (DATA ONLY") < rendered.index(f"[POINTER evt_{e_ptr.id}")
    store.close()


def test_hybrid_shortlist_includes_recent_k_and_rejects_topic_switch() -> None:
    """Dense U FTS5 U Recent_K guarantees recent follow-ups reach Decision Model while topic switches get 0 tokens."""
    store = KernelStore(":memory:")
    for i in range(1, 13):
        r = store.start_run(f"run {i}")
        ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"Unique payload alpha_{i}")
        store.save_axes(
            IntrinsicAxes(
                event_id=ev.id,
                epistemic_kind=EpistemicKind.FACT,
                authority=AuthorityKind.USER_EXPLICIT,
                scope=ScopeKind.SUBSYSTEM,
                reconstructibility=0.1,
                state_delta=0.6,
                in_ram=False,
                last_accessed_run=r.run_id,
                access_count=0,
            )
        )
        vec = [1.0, 0.0] if i <= 3 else [0.0, 1.0]
        store.save_run_embedding(r.run_id, vec, model="test-emb")
        store.finish_run(r.run_id)

    seen_qids: list[str] = []

    class _TrackingProvider(_FixedDecisionProvider):
        def evaluate(self, shared_input, questions):
            seen_qids.extend(questions.keys())
            return super().evaluate(shared_input, questions)

    follow_provider = _TrackingProvider(
        {
            "dir_12": NoulResult(probability=0.95, confidence=0.95),
            "r_12_continues": NoulResult(probability=0.92, confidence=0.95),
        }
    )
    mmu = CognitiveMMU(store=store, provider=follow_provider, config=MMUConfig(recent_k=3))
    winners = mmu.hybrid_page_directory_shortlist(
        "Iii? sta mozemo sad?",
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        embedding_model="test-emb",
        dense_top_k=3,
        fts_top_k=2,
        top_k_runs=2,
        min_prob=0.15,
    )
    assert "dir_12" in seen_qids and "dir_11" in seen_qids and "dir_10" in seen_qids
    assert any(rid == 12 for rid, _ in winners)
    l1_follow = mmu.assemble_l1("Iii? sta mozemo sad?")
    assert any(e.run_id == 12 and e.mode == "VERBATIM" for e in l1_follow.entries)

    # Topic switch: run_12 enters candidate pool, Decision Model scores 0.02 -> 0 tokens in L1!
    switch_provider = _FixedDecisionProvider({})
    mmu_switch = CognitiveMMU(store=store, provider=switch_provider, config=MMUConfig(recent_k=3))
    mmu_switch.hybrid_page_directory_shortlist(
        "Completely unrelated topic about recipes",
        embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        embedding_model="test-emb",
        dense_top_k=3,
        fts_top_k=2,
        top_k_runs=2,
        min_prob=0.15,
    )
    l1_switch = mmu_switch.assemble_l1("Completely unrelated topic about recipes")
    assert l1_switch.entries == []
    assert l1_switch.total_tokens == 0
    store.close()


def test_store_health_check_and_chain_of_recall_neighbors() -> None:
    """Deterministic health_check detects OK + FTS parity drift, and get_neighbors returns causal graph edges."""
    from kernellm.models import EdgeRelation, GraphEdge

    store = KernelStore(":memory:")
    r1 = store.start_run("health run")
    e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Root decision A.")
    e2 = store.append_event(r1.run_id, EventKind.ASSISTANT_TEXT, "Depends on root decision A.")
    store.add_edge(
        GraphEdge(
            src_id=e2.id,
            dst_id=e1.id,
            relation=EdgeRelation.DEPENDS_ON,
            probability=0.91,
            confidence=0.95,
            created_at=1.0,
        )
    )
    store.finish_run(r1.run_id)

    h = store.health_check()
    assert h["ok"] is True
    assert h["events"] == 2 and h["fts_docs"] == 2 and h["edges"] == 1
    assert "[MEMORY HEALTH: OK" in store.health_status_line()

    nbrs = store.get_neighbors([e1.id, e2.id])
    assert nbrs[e2.id] == [("DEPENDS_ON->", e1.id, 0.91)]
    assert nbrs[e1.id] == [("<-DEPENDS_ON", e2.id, 0.91)]
    store.close()

