"""Offline unit tests for KerneLLM v0.3 memory upgrades and AML REST adapter."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path
from urllib.request import Request, urlopen

from kernellm.aml_server import AMLMemoryEngine, create_aml_http_server
from kernellm.decisions.base import DecisionProvider, NoulResult, QuestionSpec
from kernellm.mmu import CognitiveMMU, MMUConfig
from kernellm.models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, ScopeKind
from kernellm.store import KernelStore


class _MapDecisionProvider(DecisionProvider):
    name = "map-stub"

    def __init__(self, scores: dict[str, float], default: float = 0.2) -> None:
        self.scores = scores
        self.default = default

    def evaluate(
        self,
        shared_input: str,
        questions: Mapping[str, QuestionSpec],
    ) -> dict[str, NoulResult]:
        out: dict[str, NoulResult] = {}
        for qid in questions:
            p = self.scores.get(qid, self.default)
            out[qid] = NoulResult(probability=p, confidence=max(p, 1.0 - p))
        return out


def _add_neutral_axes(store: KernelStore, event_id: int, run_id: int, *, is_user: bool = True) -> None:
    store.save_axes(
        IntrinsicAxes(
            event_id=event_id,
            epistemic_kind=EpistemicKind.FACT,
            epistemic_probs={EpistemicKind.FACT.value: 0.5},
            authority=AuthorityKind.USER_EXPLICIT if is_user else AuthorityKind.AGENT_UNCONFIRMED,
            authority_probs={AuthorityKind.USER_EXPLICIT.value: 1.0},
            scope=ScopeKind.GLOBAL,
            scope_probs={ScopeKind.GLOBAL.value: 1.0},
            reconstructibility=0.0,
            state_delta=0.5,
            in_ram=False,
            last_accessed_run=run_id,
            access_count=1,
        )
    )


def test_chunk_embeddings_full_coverage_and_hybrid_search(tmp_path: Path) -> None:
    db = tmp_path / "chunks.sqlite"
    with KernelStore(db) as store:
        r1 = store.start_run("[Batch 1 | Date: 2026-01-01] Long discussion")
        long_body = ("alpha filler " * 250) + " SECRET_NEEDLE_MILVUS_230 " + ("omega filler " * 250)
        ev1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, long_body)
        _add_neutral_axes(store, ev1.id, r1.run_id)
        store.finish_run(r1.run_id)

        chunks = store.build_deterministic_run_chunks([ev1], run_header="[Batch 1 | Date: 2026-01-01]", chunk_chars=800)
        assert len(chunks) >= 3
        assert any("SECRET_NEEDLE_MILVUS_230" in txt for _, _, txt in chunks)

        vecs = [
            (r1.run_id, eid, cidx, [1.0, 0.0] if "SECRET_NEEDLE_MILVUS_230" in txt else [0.0, 1.0])
            for eid, cidx, txt in chunks
        ]
        store.save_chunk_embeddings_batch(vecs, model="test-embed")
        assert r1.run_id in store.get_embedded_run_ids(model="test-embed")

        run_hits = store.search_run_embeddings_cosine([1.0, 0.0], limit=5, model="test-embed")
        assert run_hits and run_hits[0][0] == r1.run_id and run_hits[0][1] > 0.99

        hyb = store.search_disk_hybrid("unrelated query", query_vector=[1.0, 0.0], limit=5, embedding_model="test-embed")
        assert hyb and hyb[0].id == ev1.id


def test_zero_chunk_crowding_and_date_range_chronological_disk_search(tmp_path: Path) -> None:
    db = tmp_path / "date_crowd.sqlite"
    with KernelStore(db) as store:
        # 1 noisy run with 40 identical high-sim chunks must NOT crowd out 5 distinct runs
        r_noisy = store.start_run("[Batch 1 | Date: July-01-2024] Noisy run")
        e_noisy = store.append_event(r_noisy.run_id, EventKind.USER_MESSAGE, "RAG ingestion discussion early")
        store.finish_run(r_noisy.run_id)
        store.save_chunk_embeddings_batch(
            [(r_noisy.run_id, e_noisy.id, i, [1.0, 0.0]) for i in range(40)],
            model="m",
        )
        other_rids = []
        dates = ["August-05-2024", "August-20-2024", "September-10-2024", "October-15-2024", "November-12-2024"]
        for d in dates:
            r = store.start_run(f"[Batch 2 | Date: {d}] RAG milestone")
            e = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"RAG pipeline phase on {d}")
            store.finish_run(r.run_id)
            store.save_chunk_embedding(r.run_id, e.id, 0, [0.9, 0.1], model="m")
            other_rids.append(r.run_id)

        top_runs = [rid for rid, _ in store.search_run_embeddings_cosine([1.0, 0.0], limit=6, model="m")]
        assert len(top_runs) == 6
        assert set(other_rids).issubset(set(top_runs))

        # Date-range chronological search strictly returns Aug..Oct in ascending order (excludes July & Nov)
        hits = store.search_disk(
            "RAG pipeline",
            limit=10,
            date_from="2024-08-01",
            date_to="2024-10-22",
            chronological=True,
        )
        hit_rids = [e.run_id for e in hits]
        assert hit_rids == other_rids[:4]


def test_standing_constraint_channel_surfaces_global_user_instruction(tmp_path: Path) -> None:
    db = tmp_path / "constraints.sqlite"
    with KernelStore(db) as store:
        r1 = store.start_run("Standing preference")
        e1 = store.append_event(
            r1.run_id,
            EventKind.USER_MESSAGE,
            "Always provide latency statistics when I ask about query optimization.",
        )
        _add_neutral_axes(store, e1.id, r1.run_id)
        store.finish_run(r1.run_id)

        for i in range(20):
            r = store.start_run(f"Filler chat {i}")
            ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"Talking about weather item {i} today.")
            _add_neutral_axes(store, ev.id, r.run_id)
            store.finish_run(r.run_id)

        found = store.search_standing_constraints("How can I speed up query handling?", limit=5)
        assert r1.run_id in found


def test_adaptive_top_k_partial_coverage_and_low_confidence_signals(tmp_path: Path) -> None:
    db = tmp_path / "adaptive.sqlite"
    with KernelStore(db) as store:
        run_ids: list[int] = []
        for i in range(12):
            r = store.start_run(f"[Batch {i + 1}] Session {i + 1}")
            ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, f"Grand Canyon hike segment {i + 1}: 1 hour.")
            _add_neutral_axes(store, ev.id, r.run_id)
            store.finish_run(r.run_id)
            run_ids.append(r.run_id)

        # 10 runs score high (>=0.50), top_k_runs=4, max_adaptive_runs=8 -> 8 winners + 2 truncated candidates
        dir_scores = {f"dir_{rid}": (0.80 if idx < 10 else 0.05) for idx, rid in enumerate(run_ids)}
        provider = _MapDecisionProvider(dir_scores, default=0.75)
        mmu = CognitiveMMU(
            store,
            provider,
            config=MMUConfig(packing_mode="relevance_first", max_adaptive_runs=8, adaptive_high_prob=0.50),
        )
        winners = mmu.page_directory_shortlist("How many total hours?", top_k_runs=4)
        assert len(winners) == 8
        l1 = mmu.assemble_l1("How many total hours?")
        assert l1.truncated_candidates_count == 2
        rendered = l1.render_prompt_block()
        assert "PARTIAL DISK COVERAGE: 2 additional matching sessions exist on Disk" in rendered

        # Low-confidence directory match triggers explicit anti-extrapolation warning
        low_provider = _MapDecisionProvider({f"dir_{rid}": 0.25 for rid in run_ids}, default=0.20)
        mmu_low = CognitiveMMU(store, low_provider, config=MMUConfig())
        mmu_low.page_directory_shortlist("What was my dog's veterinarian's middle name?", top_k_runs=4)
        l1_low = mmu_low.assemble_l1("What was my dog's veterinarian's middle name?")
        assert l1_low.low_confidence_warning is True
        assert "LOW EVIDENCE CONFIDENCE" in l1_low.render_prompt_block()


def test_aml_http_server_contract_add_search_health_and_isolation(tmp_path: Path) -> None:
    provider = _MapDecisionProvider({}, default=0.80)
    engine = AMLMemoryEngine(tmp_path / "aml_data", provider=provider, embed_fn=None)
    server = create_aml_http_server(engine, host="127.0.0.1", port=0, api_key="secret-test-key")
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/health") as r:
            assert r.status == 200
            assert json.loads(r.read().decode())["status"] == "ok"

        add_body = json.dumps(
            {
                "request_id": "req-1",
                "user_id": "user-a",
                "session_id": "sess-1",
                "messages": [
                    {"role": "user", "timestamp": 1704067200000, "content": "Database timeout must be 60 seconds."}
                ],
            }
        ).encode()
        req = Request(
            f"http://127.0.0.1:{port}/add",
            data=add_body,
            headers={"Authorization": "Bearer secret-test-key", "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            resp = json.loads(r.read().decode())
            assert resp["success"] is True and resp["request_id"] == "req-1"

        # User A finds the record; User B is strictly isolated
        for uid, expect_found in (("user-a", True), ("user-b", False)):
            sreq = Request(
                f"http://127.0.0.1:{port}/search",
                data=json.dumps({"user_id": uid, "query": "database timeout", "top_k": 5}).encode(),
                headers={"X-Api-Key": "secret-test-key", "Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(sreq) as r:
                sresp = json.loads(r.read().decode())
                assert sresp["success"] is True
                if expect_found:
                    assert any("60 seconds" in m["content"] for m in sresp["results"])
                else:
                    assert sresp["results"] == []
    finally:
        server.shutdown()
        server.server_close()


def test_pre_v03_db_migration_rw_and_readonly(tmp_path: Path) -> None:
    """P0-1 regression: opening a legacy DB missing `chunk_embeddings` works in RW and read_only."""
    import sqlite3

    db = tmp_path / "legacy.sqlite"
    with KernelStore(db) as store:
        r = store.start_run("Legacy session")
        ev = store.append_event(r.run_id, EventKind.USER_MESSAGE, "Legacy user fact")
        _add_neutral_axes(store, ev.id, r.run_id)
        store.save_run_embedding(r.run_id, [1.0, 0.0], model="m")
        store.finish_run(r.run_id)

    # Simulate a pre-v0.3 database without chunk_embeddings table
    conn = sqlite3.connect(str(db))
    conn.execute("DROP TABLE chunk_embeddings")
    conn.commit()
    conn.close()

    # read_only=True must NOT crash on get_embedded_run_ids / search_run_embeddings_cosine / health_check
    with KernelStore(db, read_only=True) as ro_store:
        assert ro_store.get_embedded_run_ids(model="m") == {1}
        hits = ro_store.search_run_embeddings_cosine([1.0, 0.0], limit=5, model="m")
        assert hits and hits[0][0] == 1
        hc = ro_store.health_check()
        assert hc["chunk_embeddings"] == 0

    # Re-opening RW must recreate chunk_embeddings cleanly
    with KernelStore(db) as rw_store:
        rw_store.save_chunk_embedding(1, 1, 0, [1.0, 0.0], model="m")
        assert rw_store.health_check()["chunk_embeddings"] == 1


def test_merged_chunk_and_run_embeddings_and_cosine_guards(tmp_path: Path) -> None:
    """P0-2 regression + cosine edge-case guards (empty, zero-norm, mismatched dim, corrupt blob)."""
    db = tmp_path / "mixed_embed.sqlite"
    with KernelStore(db) as store:
        r1 = store.start_run("Chunk-embedded run")
        e1 = store.append_event(r1.run_id, EventKind.USER_MESSAGE, "Chunk-indexed topic")
        store.finish_run(r1.run_id)
        store.save_chunk_embedding(r1.run_id, e1.id, 0, [0.8, 0.6], model="m")

        r2 = store.start_run("Legacy run-embedded run")
        store.append_event(r2.run_id, EventKind.USER_MESSAGE, "Run-indexed topic")
        store.finish_run(r2.run_id)
        store.save_run_embedding(r2.run_id, [1.0, 0.0], model="m")

        # Insert a corrupt (non-multiple-of-4 bytes) blob directly to verify resilient skipping
        store.conn.execute(
            "INSERT INTO chunk_embeddings (run_id, event_id, chunk_idx, model, dim, vector_blob, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (r1.run_id, e1.id, 99, "m", 2, b"\x01\x02\x03", 0.0),
        )
        store.conn.commit()

        # Both r2 (from run_embeddings, sim=1.0) and r1 (from chunk_embeddings, sim=0.8) must rank properly
        hits = store.search_run_embeddings_cosine([1.0, 0.0], limit=5, model="m")
        assert [rid for rid, _ in hits] == [r2.run_id, r1.run_id]
        assert hits[0][1] > hits[1][1]

        # Edge cases: empty query, zero-norm query, wrong dimension query
        assert store.search_run_embeddings_cosine([], limit=5, model="m") == []
        assert store.search_run_embeddings_cosine([0.0, 0.0], limit=5, model="m") == []
        assert store.search_run_embeddings_cosine([1.0, 0.0, 0.0], limit=5, model="m") == []


def test_multi_turn_assistant_chunking_keeps_multiple_answers(tmp_path: Path) -> None:
    """P0-3 regression: up to 3 assistant turns per run are embedded (not just the first)."""
    db = tmp_path / "asst_chunks.sqlite"
    with KernelStore(db) as store:
        r = store.start_run("Multi-turn Q&A")
        evs = [
            store.append_event(r.run_id, EventKind.USER_MESSAGE, "Question 1"),
            store.append_event(r.run_id, EventKind.ASSISTANT_TEXT, "Assistant answer ONE unique_alpha"),
            store.append_event(r.run_id, EventKind.USER_MESSAGE, "Question 2"),
            store.append_event(r.run_id, EventKind.ASSISTANT_TEXT, "Assistant answer TWO unique_beta"),
            store.append_event(r.run_id, EventKind.USER_MESSAGE, "Question 3"),
            store.append_event(r.run_id, EventKind.ASSISTANT_TEXT, "Assistant answer THREE unique_gamma"),
        ]
        store.finish_run(r.run_id)
        chunks = store.build_deterministic_run_chunks(evs, include_assistant=True)
        joined = "\n".join(txt for _, _, txt in chunks)
        assert "unique_alpha" in joined
        assert "unique_beta" in joined
        assert "unique_gamma" in joined


def test_sql_pushed_date_filter_ignores_out_of_range_flood(tmp_path: Path) -> None:
    """P0-4 regression: 150 out-of-range FTS5 hits must not starve an in-range dated hit."""
    db = tmp_path / "date_flood.sqlite"
    with KernelStore(db) as store:
        for i in range(150):
            r = store.start_run(f"[Batch {i} | Date: 2023-01-05] Distractor")
            store.append_event(r.run_id, EventKind.USER_MESSAGE, f"quantum_widget calibration log {i}")
            store.finish_run(r.run_id)
        r_target = store.start_run("[Batch 999 | Date: 2025-06-15] Target")
        e_target = store.append_event(r_target.run_id, EventKind.USER_MESSAGE, "quantum_widget final milestone")
        store.finish_run(r_target.run_id)

        hits = store.search_disk(
            "quantum_widget",
            limit=5,
            date_from="2025-06-01",
            date_to="2025-06-30",
        )
        assert [e.id for e in hits] == [e_target.id]


def test_runtime_decision_model_steering_scorer_uses_evaluate() -> None:
    """P0-5 regression: steering_use_decision_model=True calls provider.evaluate(), not .score()."""
    from kernellm.runtime import KernelRuntime, RuntimeConfig
    from kernellm.steering import ActiveRunProfile, SteeringCandidate

    seen_calls: list[tuple[str, list[str]]] = []

    class _SpyDecisionProvider(DecisionProvider):
        name = "spy-decision"

        def evaluate(self, shared_input: str, questions: Mapping[str, QuestionSpec]) -> dict[str, NoulResult]:
            seen_calls.append((shared_input, list(questions.keys())))
            return {qid: NoulResult(probability=0.91, confidence=0.91) for qid in questions}

    with KernelStore(":memory:") as store:
        mmu = CognitiveMMU(store, _SpyDecisionProvider())
        rt = KernelRuntime(
            mmu,
            chat_fn=lambda **kw: ({"role": "assistant", "content": "done"}, 0.0, 10, 5),
            config=RuntimeConfig(steering_use_decision_model=True),
        )
        scorer = rt._build_steering_scorer()
        assert scorer is not None
        prof = ActiveRunProfile.from_run(
            run_id=1,
            core_name="worker-a",
            prompt="Refactor auth middleware in src/auth.py",
            cursor_event_id=0,
        )
        cand = SteeringCandidate(
            event_id=42,
            source_run_id=2,
            content="Switch src/auth.py to Ed25519 JWT signing.",
            epistemic_kind="DECISION",
        )
        prob = scorer(prof, cand)
        assert prob is not None and abs(prob - 0.91) < 1e-6
        assert len(seen_calls) == 1 and seen_calls[0][1] == ["steer"]


def test_aml_server_hardening_auth_iso_timestamps_empty_msgs_and_413(tmp_path: Path) -> None:
    """AML server P1 hardening: 401 auth, 400 malformed/empty, 413 oversized, ISO-8601 timestamps."""
    from urllib.error import HTTPError

    provider = _MapDecisionProvider({}, default=0.80)
    engine = AMLMemoryEngine(tmp_path / "aml_hard", provider=provider, embed_fn=None)
    server = create_aml_http_server(engine, host="127.0.0.1", port=0, api_key="top-secret")
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Missing/wrong auth -> 401
        bad_auth = Request(
            f"http://127.0.0.1:{port}/search",
            data=b'{"user_id":"u1","query":"hi"}',
            headers={"Authorization": "Bearer wrong", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            urlopen(bad_auth)
            raise AssertionError("Expected 401")
        except HTTPError as err:
            assert err.code == 401

        # 2. Malformed JSON -> 400
        bad_json = Request(
            f"http://127.0.0.1:{port}/add",
            data=b"{not-valid-json",
            headers={"Authorization": "Bearer top-secret", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            urlopen(bad_json)
            raise AssertionError("Expected 400")
        except HTTPError as err:
            assert err.code == 400

        # 3. All-empty messages -> 400 and does NOT create an empty DB/run
        empty_msgs = Request(
            f"http://127.0.0.1:{port}/add",
            data=json.dumps({"user_id": "u_empty", "messages": [{"role": "user", "content": "   "}]}).encode(),
            headers={"Authorization": "Bearer top-secret", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            urlopen(empty_msgs)
            raise AssertionError("Expected 400 for empty messages")
        except HTTPError as err:
            assert err.code == 400

        # 4. Oversized Content-Length -> 413
        import http.client

        hc = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        hc.putrequest("POST", "/add")
        hc.putheader("Authorization", "Bearer top-secret")
        hc.putheader("Content-Length", "60000000")
        hc.endheaders()
        resp_413 = hc.getresponse()
        assert resp_413.status == 413
        hc.close()

        # 5. ISO-8601 string timestamps parse cleanly
        iso_req = Request(
            f"http://127.0.0.1:{port}/add",
            data=json.dumps(
                {
                    "user_id": "u_iso",
                    "session_id": "s_iso",
                    "messages": [
                        {
                            "role": "user",
                            "timestamp": "2026-05-01T14:30:00Z",
                            "content": "Deployment window is Friday 14:30 UTC.",
                        }
                    ],
                }
            ).encode(),
            headers={"Authorization": "Bearer top-secret", "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(iso_req) as r:
            assert json.loads(r.read().decode())["success"] is True

        s_iso = Request(
            f"http://127.0.0.1:{port}/search",
            data=json.dumps({"user_id": "u_iso", "query": "deployment window"}).encode(),
            headers={"Authorization": "Bearer top-secret", "Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(s_iso) as r:
            s_data = json.loads(r.read().decode())
            assert s_data["results"]
            assert "2026-05-01 14:30 UTC" in s_data["results"][0]["content"]
    finally:
        server.shutdown()
        server.server_close()


def test_steering_selective_gate_and_poll_commit(tmp_path: Path) -> None:
    """Core steering unit tests inside packages/kernellm/tests/."""
    from kernellm.steering import (
        ActiveRunProfile,
        poll_and_gate_for_run,
        publish_steering_directive,
        register_active_run,
        unregister_active_run,
    )

    db = tmp_path / "steer_core.sqlite"
    with KernelStore(db) as store:
        r = store.start_run("Fix token bucket limiter in src/ratelimit.py")
        prof = ActiveRunProfile.from_run(
            run_id=r.run_id,
            core_name="core-rate",
            prompt="Fix token bucket limiter in src/ratelimit.py",
            cursor_event_id=0,
        )
        register_active_run(db, prof)

        rel_id, _, _ = publish_steering_directive(
            store, "In src/ratelimit.py keep burst cap <= 20 req/s.", source="user", priority="high"
        )
        irrel_id, _, _ = publish_steering_directive(
            store, "Update marketing landing page footer colors.", source="user", priority="normal"
        )

        inj, flt = poll_and_gate_for_run(store, db, r.run_id, commit_delivery=True)
        assert [v.event_id for v in inj] == [rel_id]
        assert any(v.event_id == irrel_id for v in flt)

        # Second poll must NOT re-deliver
        inj2, flt2 = poll_and_gate_for_run(store, db, r.run_id, commit_delivery=True)
        assert inj2 == [] and flt2 == []

        unregister_active_run(db, r.run_id)
        store.finish_run(r.run_id)


def test_package_quality_loc_limit_and_cleanliness() -> None:
    """Guardrail: every .py file in src/kernellm/ is <= 500 LOC."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "kernellm"
    py_files = sorted(src_root.rglob("*.py"))
    assert len(py_files) >= 20

    oversized: list[str] = []
    for p in py_files:
        loc = len(p.read_text(encoding="utf-8").splitlines())
        if loc > 500:
            oversized.append(f"{p.relative_to(src_root)}={loc}")

    assert not oversized, f"Files exceeding 500 LOC: {oversized}"
