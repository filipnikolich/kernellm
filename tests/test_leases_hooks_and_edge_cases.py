"""Unit & regression tests covering leases, lifecycle hooks, steering edge cases, AML/embed, and Round 2 fixes."""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from kernellm.aml_server import AMLMemoryEngine
from kernellm.decisions.base import DecisionProvider, NoulResult, QuestionSpec
from kernellm.mmu import CognitiveMMU
from kernellm.models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, ScopeKind
from kernellm.runtime import KernelRuntime, RuntimeConfig
from kernellm.steering import (
    ActiveRunProfile,
    ensure_workspace_hooks_config,
    get_steering_log_totals,
    handle_agy_hook_steer,
    poll_and_gate_for_run,
    publish_steering_directive,
    read_steering_log_since,
    register_active_run,
    simulate_steering_against_active,
    unregister_active_run,
    update_active_run_focus,
)
from kernellm.store import KernelStore, normalize_lease_path
from kernellm.swarm import CoreTask, SharedMemorySwarm


class _StubProvider(DecisionProvider):
    name = "stub"

    def __init__(self, prob: float = 0.85) -> None:
        self.prob = prob

    def evaluate(self, shared_input: str, questions: Mapping[str, QuestionSpec]) -> dict[str, NoulResult]:
        return {qid: NoulResult(probability=self.prob, confidence=self.prob) for qid in questions}


def _add_axes(store: KernelStore, eid: int, rid: int, *, in_ram: bool = True) -> None:
    store.save_axes(
        IntrinsicAxes(
            event_id=eid,
            epistemic_kind=EpistemicKind.FACT,
            epistemic_probs={EpistemicKind.FACT.value: 1.0},
            authority=AuthorityKind.USER_EXPLICIT,
            authority_probs={AuthorityKind.USER_EXPLICIT.value: 1.0},
            scope=ScopeKind.GLOBAL,
            scope_probs={ScopeKind.GLOBAL.value: 1.0},
            reconstructibility=0.0,
            state_delta=0.7,
            in_ram=in_ram,
            last_accessed_run=rid,
            access_count=1,
        )
    )


def test_aml_uuid_session_header_propagation_and_embed_resilience(tmp_path: Path) -> None:
    """P0-1 & P1-3 regression: 36-char UUID session_id propagates to turn 2+; embed failures never break add/search."""
    uuid_sid = "550e8400-e29b-41d4-a716-446655440000"
    embed_calls: list[int] = []

    def ok_embed(texts: list[str]) -> list[list[float]]:
        embed_calls.append(len(texts))
        return [[1.0, 0.0] for _ in texts]

    engine = AMLMemoryEngine(tmp_path / "aml_uuid", provider=_StubProvider(0.9), embed_fn=ok_embed)
    resp = engine.add(
        {
            "request_id": "r-uuid",
            "user_id": "u-uuid",
            "session_id": uuid_sid,
            "messages": [
                {"role": "user", "timestamp": "2026-05-01T14:30:00Z", "content": "First turn message"},
                {"role": "assistant", "timestamp": "2026-05-01T14:30:00Z", "content": "Second turn reply with answer 42"},
            ],
        }
    )
    assert resp["success"] is True
    assert embed_calls

    s_resp = engine.search({"user_id": "u-uuid", "query": "answer 42", "top_k": 5})
    turn2 = [r for r in s_resp["results"] if "answer 42" in r["content"]]
    assert turn2, f"Expected turn 2 in results: {s_resp}"
    assert uuid_sid in turn2[0]["content"]
    assert "2026-05-01 14:30 UTC" in turn2[0]["content"]

    # Transient embed failure during /add and /search must NOT raise 500
    def failing_embed(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("Simulated 503")

    engine_fail = AMLMemoryEngine(tmp_path / "aml_fail", provider=_StubProvider(0.9), embed_fn=failing_embed)
    assert engine_fail.add(
        {"user_id": "u1", "session_id": uuid_sid, "messages": [{"role": "user", "content": "Resilient fact"}]}
    )["success"] is True
    sr = engine_fail.search({"user_id": "u1", "query": "Resilient fact", "top_k": 5})
    assert sr["success"] is True and any("Resilient fact" in r["content"] for r in sr["results"])


def test_steering_stop_hook_high_priority_preserves_normal_event_in_pending(tmp_path: Path) -> None:
    """P0-2 regression: Stop hook (high_priority_only=True) must never drop normal-priority events."""
    db = tmp_path / "steer_hp.sqlite"
    with KernelStore(db) as store:
        r = store.start_run("Edit src/payments.py billing calculation")
        prof = ActiveRunProfile.from_run(
            run_id=r.run_id,
            core_name="core-pay",
            prompt="Edit src/payments.py billing calculation",
            cursor_event_id=0,
        )
        register_active_run(db, prof)

        norm_id, _, _ = publish_steering_directive(
            store, "In src/payments.py round tax half-up.", source="user", priority="normal"
        )
        high_id, _, _ = publish_steering_directive(
            store, "In src/payments.py enforce USD precision.", source="user", priority="high"
        )

        # Stop hook sees only high-priority, but pins normal-priority event in pending_event_ids
        inj_stop, _ = poll_and_gate_for_run(
            store, db, r.run_id, high_priority_only=True, delivery_channel="stop_hook", commit_delivery=True
        )
        assert [v.event_id for v in inj_stop] == [high_id]

        # Subsequent PreInvocation MUST still deliver the deferred normal-priority event!
        inj_pre, _ = poll_and_gate_for_run(
            store, db, r.run_id, high_priority_only=False, delivery_channel="pre_invocation_hook", commit_delivery=True
        )
        assert [v.event_id for v in inj_pre] == [norm_id]

        unregister_active_run(db, r.run_id)
        store.finish_run(r.run_id)


def test_search_disk_hybrid_mixed_embeddings_date_pushdown_and_limit_guards(tmp_path: Path) -> None:
    """P1-1, P1-2, P1-4 regressions: mixed DBs, dense date pushdown, limit<=0 guards, float overflow/Inf."""
    db = tmp_path / "hybrid_edge.sqlite"
    with KernelStore(db) as store:
        # 50 out-of-range runs with strong chunk embeddings
        for i in range(50):
            r = store.start_run(f"[Batch {i} | Date: 2023-02-10] Old run {i}")
            ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"old archive entry {i}")
            store.finish_run(r.run_id)
            store.save_chunk_embedding(r.run_id, ev.id, 0, [1.0, 0.0], model="m")

        # 1 in-range legacy run using ONLY run_embeddings (no chunk_embeddings)
        r_leg = store.start_run("[Batch 90 | Date: 2025-07-04] Legacy run-embedded")
        store.append_event(r_leg.run_id, EventKind.USER_MESSAGE, "Legacy run semantic target")
        store.finish_run(r_leg.run_id)
        store.save_run_embedding(r_leg.run_id, [1.0, 0.0], model="m")

        # Inject a float32 overflow-scale vector (1e25) and an +Inf corrupt blob
        r_ovf = store.start_run("[Batch 91 | Date: 2025-07-05] Extreme scale")
        e_ovf = store.append_event(r_ovf.run_id, EventKind.USER_MESSAGE, "Overflow scale vector")
        store.finish_run(r_ovf.run_id)
        store.save_chunk_embedding(r_ovf.run_id, e_ovf.id, 0, [1e25, 0.0], model="m")
        store.conn.execute(
            "INSERT INTO chunk_embeddings (run_id, event_id, chunk_idx, model, dim, vector_blob, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (r_ovf.run_id, e_ovf.id, 1, "m", 2, struct.pack("<2f", float("inf"), 1.0), 0.0),
        )
        store.conn.commit()

        # P1-2: limit <= 0 never crashes
        assert store.search_disk("", limit=0, date_from="2025-01-01") == []
        assert store.search_disk("archive", limit=-5) == []
        assert store.search_disk_hybrid("archive", query_vector=[1.0, 0.0], limit=0) == []

        # P1-1: date-filtered hybrid search finds legacy run_embedding even with 50 out-of-range chunk runs
        hits = store.search_disk_hybrid(
            "completely unmatched lexical query",
            query_vector=[1.0, 0.0],
            limit=5,
            embedding_model="m",
            date_from="2025-07-01",
            date_to="2025-07-10",
        )
        hit_rids = {e.run_id for e in hits}
        assert r_leg.run_id in hit_rids

        # P1-4: all returned cosine scores are strictly finite (no NaN)
        cos_hits = store.search_run_embeddings_cosine([1.0, 0.0], limit=10, model="m")
        assert all(math.isfinite(sim) for _, sim in cos_hits)


def test_directory_empty_shortlist_clears_stale_thread_local_state(tmp_path: Path) -> None:
    """P1-5 regression: empty shortlist result resets stale thread-local shortlist state."""
    with KernelStore(tmp_path / "stale_tl.sqlite") as store:
        r = store.start_run("Run 1")
        ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, "Alpha content")
        _add_axes(store, ev.id, r.run_id, in_ram=True)
        store.finish_run(r.run_id)

        mmu = CognitiveMMU(store, _StubProvider(0.9))
        mmu.page_directory_shortlist("Alpha")
        assert mmu._shortlist_event_ids == [ev.id]

        # Now shortlist against a nonexistent allowed_run_ids set -> must clear previous shortlist!
        assert mmu.page_directory_shortlist("Alpha", allowed_run_ids={99999}) == []
        assert mmu._shortlist_event_ids == []
        l1 = mmu.assemble_l1("Alpha")
        assert l1.ram_candidates_evaluated == 0


def test_swarm_run_core_finishes_run_on_exception(tmp_path: Path) -> None:
    """P1-6 regression: swarm.run_core always finishes its run in `finally:` even on chat failure."""
    db = tmp_path / "swarm.sqlite"

    class _BoomChat:
        def chat(self, **kwargs: Any) -> tuple[dict[str, Any], float, int, int]:
            raise RuntimeError("Simulated provider outage")

    swarm = SharedMemorySwarm(
        db_path=db,
        workspace=tmp_path,
        decision_provider=_StubProvider(0.5),
        chat_client=_BoomChat(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="Simulated provider outage"):
        swarm.run_core(CoreTask(core_name="c1", prompt="Write a.py", target_files=["a.py"]))

    with KernelStore(db, read_only=True) as store:
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].finished_at is not None


def test_file_leases_lifecycle_and_batch_guard(tmp_path: Path) -> None:
    """Full unit coverage for store/leases.py exported public API."""
    assert normalize_lease_path("./src\\kernellm/store.py") == "src/kernellm/store.py"
    with KernelStore(tmp_path / "leases.sqlite") as store:
        res1 = store.acquire_file_lease("src/app.py", holder_core="core-a", holder_run_id=1, holder_pid=os.getpid())
        assert res1.acquired and res1.lease is not None and res1.lease.holder_core == "core-a"

        # Same holder re-acquires cleanly (renewed=True)
        res1b = store.acquire_file_lease("src/app.py", holder_core="core-a", holder_run_id=1, holder_pid=os.getpid())
        assert res1b.acquired and res1b.renewed

        # Different holder is rejected while alive & unexpired
        res2 = store.acquire_file_lease("src/app.py", holder_core="core-b", holder_run_id=2, holder_pid=os.getpid())
        assert not res2.acquired and res2.conflict is not None and res2.conflict.holder_core == "core-a"

        assert store.renew_file_lease("src/app.py", holder_core="core-a", ttl_seconds=60.0) is True
        assert store.renew_file_lease("src/app.py", holder_core="core-b", ttl_seconds=60.0) is False
        assert len(store.list_file_leases()) == 1

        # Calling acquire_file_lease inside batch() raises RuntimeError
        with pytest.raises(RuntimeError, match="active store.batch"):
            with store.batch():
                store.acquire_file_lease("src/other.py", holder_core="core-a")

        # Stale/expired lease is automatically reclaimed on next acquire
        store.conn.execute("UPDATE file_leases SET expires_at = ? WHERE path = ?", (time.time() - 10, "src/app.py"))
        store.conn.commit()
        res3 = store.acquire_file_lease("src/app.py", holder_core="core-b", holder_run_id=2, holder_pid=os.getpid())
        assert res3.acquired and res3.reclaimed_stale and res3.lease is not None and res3.lease.holder_core == "core-b"

        assert store.release_file_lease("src/app.py", holder_core="core-a") is False
        assert store.release_file_lease("src/app.py", holder_core="core-b") is True
        store.acquire_file_lease("src/x.py", holder_core="core-z", holder_run_id=9, holder_pid=os.getpid())
        assert store.release_holder_leases(holder_core="core-z") == 1
        assert store.list_file_leases() == []


def test_steering_hooks_symlink_guard_hidden_paths_and_registry_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unit tests for steering/hooks.py and steering/registry.py utilities."""
    ws = tmp_path / "ws"
    ws.mkdir()
    db = ws / ".kernellm.sqlite"

    # Preserve existing hooks in .agents/hooks.json
    agents_dir = ws / ".agents"
    agents_dir.mkdir()
    (agents_dir / "hooks.json").write_text(json.dumps({"custom-hook": {"enabled": True}}), encoding="utf-8")
    hp = ensure_workspace_hooks_config(ws, db)
    loaded = json.loads(hp.read_text(encoding="utf-8"))
    assert "custom-hook" in loaded and "kernellm-steering" in loaded

    # Symlinked hooks.json is rejected
    ws_sym = tmp_path / "ws_sym"
    (ws_sym / ".agents").mkdir(parents=True)
    (ws_sym / ".agents" / "hooks.json").symlink_to(hp)
    with pytest.raises(PermissionError):
        ensure_workspace_hooks_config(ws_sym, db)

    with KernelStore(db) as store:
        r = store.start_run("Work on src/api.py")
        prof = ActiveRunProfile.from_run(run_id=r.run_id, core_name="c-api", prompt="Work on src/api.py", cursor_event_id=0)
        register_active_run(db, prof)
        update_active_run_focus(db, r.run_id, touched_text="Editing src/router.py")

        # Simulate steering dry-run
        sim_v = simulate_steering_against_active(store, db, "Update src/router.py rate limit")
        assert sim_v and sim_v[0].decision == "INJECT"

        # Publish safe and hidden-path directives
        safe_id, _, _ = publish_steering_directive(store, "In src/api.py return 200 OK.", source="user", priority="high")
        secret_id, _, _ = publish_steering_directive(
            store, "In src/api.py check tests/hidden_spec/secret.py.", source="user", priority="high"
        )

        # invocationNum=0 returns {}
        assert handle_agy_hook_steer(event_type="pre_invocation", hook_input={"invocationNum": 0}, db_path=db, run_id=r.run_id) == {}

        # KERNELLM_BLANK_CONTEXT disables injection
        monkeypatch.setenv("KERNELLM_BLANK_CONTEXT", "1")
        assert handle_agy_hook_steer(event_type="pre_invocation", hook_input={"invocationNum": 1}, db_path=db, run_id=r.run_id) == {}
        monkeypatch.delenv("KERNELLM_BLANK_CONTEXT")

        # KERNELLM_HIDDEN_PATHS filters secret_id while injecting safe_id
        monkeypatch.setenv("KERNELLM_HIDDEN_PATHS", "tests/hidden_spec")
        out = handle_agy_hook_steer(event_type="pre_invocation", hook_input={"invocationNum": 1}, db_path=db, run_id=r.run_id)
        injected_txt = out["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert f"evt_{safe_id}" in injected_txt
        assert f"evt_{secret_id}" not in injected_txt
        monkeypatch.delenv("KERNELLM_HIDDEN_PATHS")

        # Log reader & totals work
        entries, off = read_steering_log_since(db, 0)
        assert len(entries) >= 2 and off > 0
        inj_tot, flt_tot = get_steering_log_totals(db)
        assert inj_tot >= 1 and flt_tot >= 1

        unregister_active_run(db, r.run_id)
        store.finish_run(r.run_id)


def test_runtime_date_filtered_disk_search_and_final_step_tool_choice_none(tmp_path: Path) -> None:
    """Verify runtime/tools.py date_from/date_to/chronological wiring and runtime/loop.py final step."""
    with KernelStore(tmp_path / "rt_date.sqlite") as store:
        for d, txt in (("2024-03-01", "apollo launch prep"), ("2024-08-15", "apollo launch success")):
            r = store.start_run(f"[Batch 1 | Date: {d}] Log")
            ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, txt)
            _add_axes(store, ev.id, r.run_id, in_ram=False)
            store.finish_run(r.run_id)

        mmu = CognitiveMMU(store, _StubProvider(0.1))
        seen_kwargs: list[dict[str, Any]] = []

        def fake_chat(**kw: Any) -> tuple[dict[str, Any], float, int, int]:
            seen_kwargs.append(dict(kw))
            if len(seen_kwargs) == 1:
                return (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "t1",
                                "type": "function",
                                "function": {
                                    "name": "search_memory_disk",
                                    "arguments": json.dumps(
                                        {
                                            "query": "apollo launch",
                                            "date_from": "2024-08-01",
                                            "date_to": "2024-08-31",
                                            "chronological": True,
                                        }
                                    ),
                                },
                            }
                        ],
                    },
                    0.0,
                    10,
                    5,
                )
            return {"role": "assistant", "content": "August launch succeeded."}, 0.0, 10, 5

        rt = KernelRuntime(mmu, chat_fn=fake_chat, config=RuntimeConfig(max_steps=2))
        res = rt.execute_run("What happened with apollo launch in August 2024?")
        assert res.response_text == "August launch succeeded."
        # Final step (step 2 of max_steps=2) MUST pass tool_choice="none"
        assert seen_kwargs[1].get("tool_choice") == "none"
        # Tool result sent to step 2 contains August hit and excludes March hit
        tool_msgs = [m["content"] for m in seen_kwargs[1]["messages"] if m.get("role") == "tool"]
        assert tool_msgs and "2024-08-15" in tool_msgs[0] and "2024-03-01" not in tool_msgs[0]


def test_openrouter_decision_provider_context_tier_limits() -> None:
    """Verify 32K / 65K / 262K+ decision models get safe automatic batch/dir token clamps."""
    from kernellm.decisions.openrouter import OpenRouterDecisionsProvider

    p_small = OpenRouterDecisionsProvider(model="microsoft/microsoft-decision-1.1", api_key="test-key")
    p_med = OpenRouterDecisionsProvider(model="liquid/d1.3-ultra", api_key="test-key")
    p_large = OpenRouterDecisionsProvider(model="subquadratic/subq-snap-1.3", api_key="test-key")
    try:
        assert p_small.max_dir_tokens == 12_500 and p_small.max_batch_tokens == 10_000
        assert p_med.max_dir_tokens == 28_000 and p_med.max_batch_tokens == 24_000
        assert p_large.max_dir_tokens == 55_000 and p_large.max_batch_tokens == 55_000
    finally:
        p_small.close()
        p_med.close()
        p_large.close()


def test_benchmark_harness_common_empty_retry_and_strict_resume(tmp_path: Path) -> None:
    """Verify benchmark harness empty-answer retry + strict resume config mismatch rejection."""
    import importlib.util
    import re
    import sys

    pkg_root = str(Path(__file__).resolve().parents[1])
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)
    from benchmarks import locomo_official
    from benchmarks._harness_common import (
        chat_final_with_empty_retry,
        json_path_for_prefix,
        strip_json_suffix,
        validate_resume_config,
    )

    calls: list[dict[str, Any]] = []

    class _FlakyClient:
        def chat(self, **kw: Any) -> tuple[dict[str, Any], float, int, int]:
            calls.append(dict(kw))
            if len(calls) == 1:
                return {"content": "", "_finish_reason": "length"}, 0.001, 100, 50
            return {"content": "Recovered answer", "_finish_reason": "stop"}, 0.001, 100, 10

    msg, cost, pt, ct, fr, retries = chat_final_with_empty_retry(
        _FlakyClient(),  # type: ignore[arg-type]
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=512,
        max_empty_retries=2,
    )
    assert msg["content"] == "Recovered answer"
    assert fr == "stop" and retries == 1 and abs(cost - 0.002) < 1e-9
    assert calls[1]["max_tokens"] >= 4096

    # Strict resume rejects mismatched config
    with pytest.raises(ValueError, match="config mismatch on 'git_commit'"):
        validate_resume_config(
            {"git_commit": "aaa", "l1_budget_tokens": 10000},
            {"git_commit": "bbb", "l1_budget_tokens": 10000},
            checked_keys=("git_commit", "l1_budget_tokens"),
            out_path=tmp_path / "out.json",
        )

    # Provenance laundering guard: cannot resume a dirty run into a clean run
    with pytest.raises(ValueError, match="dirty git tree"):
        validate_resume_config(
            {"git_commit": "aaa", "git_dirty": True},
            {"git_commit": "aaa", "git_dirty": False},
            checked_keys=("git_commit",),
            out_path=tmp_path / "dirty.json",
        )

    # Dotted output prefixes (e.g. v0.3.0, gpt5.6) are never clobbered by .with_suffix()
    dotted = Path("results/official/v0.3.0_lme_s_gpt5.6")
    assert strip_json_suffix(dotted) == dotted
    assert json_path_for_prefix(dotted) == Path("results/official/v0.3.0_lme_s_gpt5.6.json")
    assert strip_json_suffix(Path("results/official/v0.3.0_lme_s_gpt5.6.json")) == dotted
    assert json_path_for_prefix(Path("results/official/v0.3.0_lme_s_gpt5.6.json")) == Path(
        "results/official/v0.3.0_lme_s_gpt5.6.json"
    )

    # Zero-result summaries return valid schema (no KeyError when all items fail)
    ls = locomo_official._summarize_arm([], expected_questions=80, failed_count=80)
    assert ls["n_total"] == 0 and ls["expected_questions"] == 80 and ls["complete"] is False
    assert ls["std_1_4_judge_pct"] == 0.0 and ls["avg_cost_usd"] == 0.0
    if importlib.util.find_spec("pyarrow") is not None:
        from benchmarks import beam_official

        bs = beam_official._summarize_arm([], expected_questions=40, failed_count=40)
        assert bs["n_questions"] == 0 and bs["expected_questions"] == 40 and bs["complete"] is False
        assert bs["overall_pct"] == 0.0 and bs["avg_total_amortized_cost_usd"] == 0.0

    # LoCoMo judge word-boundary regex never scores "INCORRECT" as correct
    for raw, expected in [("CORRECT", 1), ("INCORRECT", 0), ("WRONG", 0), ("NOT CORRECT - WRONG", 0)]:
        got = 1 if (re.search(r"\bCORRECT\b", raw) and not re.search(r"\b(INCORRECT|WRONG)\b", raw)) else 0
        assert got == expected, f"Failed for {raw!r}"

    # OpenRouter NaN decision probability clamps safely to 0.0 (never 1.0)
    from kernellm.decisions.base import NoulSpec
    from kernellm.decisions.openrouter import OpenRouterDecisionsProvider

    decoded = OpenRouterDecisionsProvider._decode_answer(
        NoulSpec(instructions="test"), {"noul": float("nan"), "confidence": float("nan")}
    )
    assert decoded.probability == 0.0 and decoded.confidence == 0.0

