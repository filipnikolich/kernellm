"""Offline CLI & benchmark-flag regression tests (zero external API calls)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from kernellm.cli import main as cli_main
from kernellm.decisions.mock import MockDecisionProvider
from kernellm.mmu import CognitiveMMU, MMUConfig
from kernellm.models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, ScopeKind
from kernellm.store import KernelStore


def test_cli_inspect_and_replay_exit_cleanly(tmp_path: Path, monkeypatch, capsys) -> None:
    """Regression: `kernellm inspect` and `kernellm replay` must exit 0 without NameError."""
    db_path = tmp_path / "test.sqlite"
    with KernelStore(db_path) as store:
        r = store.start_run("hello inspect")
        store.append_event(r.run_id, EventKind.USER_MESSAGE, "hello inspect")
        store.finish_run(r.run_id)

    monkeypatch.setattr(sys, "argv", ["kernellm", "inspect", str(db_path)])
    cli_main()
    out_inspect = capsys.readouterr().out
    assert "Runs: 1 | Disk events: 1" in out_inspect

    # Minimal JSONL including a non-object JSON line (must be ignored cleanly)
    jsonl_path = tmp_path / "session.jsonl"
    records = [
        "12345",
        json.dumps({"type": "user", "message": {"role": "user", "content": "Use PostgreSQL for persistence."}}),
        json.dumps({"type": "assistant", "message": {"role": "assistant", "content": "Confirmed PostgreSQL."}}),
    ]
    jsonl_path.write_text("\n".join(records) + "\n", encoding="utf-8")

    out_json = tmp_path / "nested" / "replay_report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["kernellm", "replay", str(jsonl_path), "--provider", "mock", "--out", str(out_json)],
    )
    cli_main()
    out_replay = capsys.readouterr().out
    assert "Disk events:" in out_replay
    assert out_json.exists()


def test_cli_inspect_and_xray_are_strictly_read_only(tmp_path: Path, monkeypatch, capsys) -> None:
    """Regression: inspect/xray must fail on missing DB without creating files, and must not mutate foreign SQLite DBs."""
    missing_db = tmp_path / "does_not_exist" / "ghost.sqlite"
    monkeypatch.setattr(sys, "argv", ["kernellm", "inspect", str(missing_db)])
    with pytest.raises(SystemExit) as exc_i:
        cli_main()
    assert exc_i.value.code == 2
    assert not missing_db.exists()
    assert not missing_db.parent.exists()

    monkeypatch.setattr(sys, "argv", ["kernellm", "xray", str(missing_db), "--out", str(tmp_path / "x.html")])
    with pytest.raises(SystemExit) as exc_x:
        cli_main()
    assert exc_x.value.code == 2
    assert not missing_db.exists()

    # Path with '#' and '?' must be properly percent-encoded (no stray file created!) and create no -wal/-shm sidecars
    weird_dir = tmp_path / "C#proj?dir"
    weird_dir.mkdir()
    weird_db = weird_dir / "mem#1.sqlite"
    with KernelStore(weird_db) as ws:
        r = ws.start_run("special path run")
        ws.append_event(r.run_id, EventKind.USER_MESSAGE, "hello special path")
        ws.finish_run(r.run_id)
    # Remove any -wal/-shm left by writer close if present, then inspect read-only
    before_files = set(p.name for p in weird_dir.iterdir())
    monkeypatch.setattr(sys, "argv", ["kernellm", "inspect", str(weird_db)])
    cli_main()
    out_w = capsys.readouterr().out
    assert "Runs: 1 | Disk events: 1" in out_w
    assert set(p.name for p in weird_dir.iterdir()) == before_files
    assert not (tmp_path / "C").exists()

    # xray must refuse to overwrite the input DB (exact, case-variant on macOS, or -wal sidecar)
    for bad_out in (weird_db, weird_dir / "MEM#1.SQLITE", weird_dir / "mem#1.sqlite-wal"):
        monkeypatch.setattr(sys, "argv", ["kernellm", "xray", str(weird_db), "--out", str(bad_out)])
        with pytest.raises(SystemExit) as exc_ow:
            cli_main()
        assert exc_ow.value.code == 2

    # Foreign SQLite file: `inspect` must fail cleanly WITHOUT adding KerneLLM tables or switching journal mode
    foreign_db = tmp_path / "foreign.sqlite"
    conn = sqlite3.connect(str(foreign_db))
    conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
    conn.execute("INSERT INTO notes (body) VALUES ('untouched')")
    conn.commit()
    conn.close()
    before_bytes = foreign_db.read_bytes()

    monkeypatch.setattr(sys, "argv", ["kernellm", "inspect", str(foreign_db)])
    with pytest.raises(SystemExit) as exc_f:
        cli_main()
    assert exc_f.value.code == 2
    assert foreign_db.read_bytes() == before_bytes


def test_cli_xray_exits_cleanly_and_rejects_missing_eval(tmp_path: Path, monkeypatch, capsys) -> None:
    db_path = tmp_path / "xray.sqlite"
    with KernelStore(db_path) as store:
        r = store.start_run("xray check")
        store.append_event(r.run_id, EventKind.USER_MESSAGE, "xray check")
        store.finish_run(r.run_id)

    out_html = tmp_path / "nested" / "out.html"
    monkeypatch.setattr(sys, "argv", ["kernellm", "xray", str(db_path), "--out", str(out_html)])
    cli_main()
    out = capsys.readouterr().out
    assert "Wrote X-Ray Inspector" in out
    assert out_html.exists()

    monkeypatch.setattr(
        sys,
        "argv",
        ["kernellm", "xray", str(db_path), "--eval", str(tmp_path / "nope.json"), "--out", str(out_html)],
    )
    with pytest.raises(SystemExit) as exc_e:
        cli_main()
    assert exc_e.value.code == 2


def test_beam_official_v01_compat_and_default_offline(tmp_path: Path, monkeypatch) -> None:
    """Regression: verify both default and --v01-compat BEAM runner paths work end-to-end with stubbed clients."""
    pytest.importorskip("pyarrow")
    repo_root = str(Path(__file__).resolve().parents[1])
    monkeypatch.syspath_prepend(repo_root)
    import benchmarks.beam_official as bo

    # 1. Verify MMUConfig.propagate_run_headers actually gates headers in CognitiveMMU.assemble_l1
    db_path = tmp_path / "beam_test.sqlite"
    with KernelStore(db_path) as store:
        r = store.start_run("[Batch 7 | Date: 2026-05-01] Project Atlas budget")
        ev1 = store.append_event(r.run_id, EventKind.USER_MESSAGE, "[Batch 7 | Date: 2026-05-01] Budget is 500k EUR.")
        ev2 = store.append_event(r.run_id, EventKind.ASSISTANT_TEXT, "Noted 500k EUR for Project Atlas.")
        for ev in (ev1, ev2):
            store.save_axes(
                IntrinsicAxes(
                    event_id=ev.id,
                    epistemic_kind=EpistemicKind.FACT,
                    authority=AuthorityKind.USER_EXPLICIT,
                    scope=ScopeKind.GLOBAL,
                    reconstructibility=0.0,
                    state_delta=0.9,
                    in_ram=True,
                    last_accessed_run=r.run_id,
                    access_count=1,
                )
            )
        store.save_run_embedding(r.run_id, [1.0, 0.0], model="stub-embed")
        store.finish_run(r.run_id)

        mmu_v01 = CognitiveMMU(
            store=store,
            provider=MockDecisionProvider(),
            config=MMUConfig(
                l1_budget_tokens=4000,
                l1_ram_fill_min_rel=1.0,
                zero_silent_drops=False,
                propagate_run_headers=False,
            ),
        )
        l1_v01 = mmu_v01.assemble_l1("What is Project Atlas budget?", mutate_ram=False)
        assert all(e.run_header == "" for e in l1_v01.entries)

        mmu_v02 = CognitiveMMU(
            store=store,
            provider=MockDecisionProvider(),
            config=MMUConfig(l1_budget_tokens=4000, propagate_run_headers=True),
        )
        l1_v02 = mmu_v02.assemble_l1("What is Project Atlas budget?", mutate_ram=False)
        assert any("[Batch 7 | Date: 2026-05-01]" in e.run_header for e in l1_v02.entries)

    # 2. Run _solve_one_question offline across BOTH v01_compat=True and v01_compat=False for all 4 arms
    class _StubChat:
        def embed(self, texts, model=""):
            return [[1.0, 0.0] for _ in texts], 0.0, 10

        def chat(self, **kwargs):
            # Judge calls expect JSON list; reader calls expect plain answer
            msgs = kwargs.get("messages") or []
            if any("rubric" in str(m.get("content", "")).lower() for m in msgs):
                return {"role": "assistant", "content": '[{"item": "500k EUR", "score": 1}]'}, 0.0, 20, 10
            return {"role": "assistant", "content": "500k EUR"}, 0.0, 50, 5

    q_item = {"conversation_id": "0", "question_idx": 0, "category": "information_extraction", "question": "What is the budget?", "rubric": ["500k EUR"]}
    conv_meta = {"raw_est_tokens": 1000, "embed_tokens": 200, "embed_cost_usd": 0.001}
    stub_chat = _StubChat()
    mock_dec = MockDecisionProvider()

    for v01 in (True, False):
        for arm in ("ck_hybrid", "hybrid_verbatim", "dense_verbatim", "fts5_verbatim"):
            res = bo._solve_one_question(
                db_path=db_path,
                arm=arm,
                q_item=q_item,
                chat_client=stub_chat,  # type: ignore[arg-type]
                decisions_provider=mock_dec,  # type: ignore[arg-type]
                reader_model="stub",
                judge_model="stub",
                judge_prompt_template="Rubric: {rubric}\nQ: {question}\nA: {response}",
                embed_model="stub-embed",
                top_k_runs=8,
                max_adaptive_runs=14,
                l1_budget_tokens=4000,
                dense_top_k=45,
                fts_top_k=20,
                hybrid_search_disk=not v01,
                v01_compat=v01,
                temperature=0.0,
                max_tokens=100,
                conv_meta=conv_meta,
                n_questions_in_conv=1,
            )
            assert res["answer"] == "500k EUR"
            if arm == "fts5_verbatim":
                assert res["amortized_write_embed_cost_usd"] == 0.0


def test_benchmark_help_flags_do_not_spend_api_money() -> None:
    """Regression: --help on official benchmark harnesses must exit 0 offline with zero side effects."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    cmds: list[list[str]] = [
        [sys.executable, "-m", "benchmarks.locomo_official", "--help"],
        [sys.executable, "-m", "benchmarks.longmemeval_official", "--help"],
        [sys.executable, "-m", "benchmarks.memory_arena_official", "--help"],
        [sys.executable, "-m", "benchmarks.runtime_live_bench", "--help"],
    ]
    if importlib.util.find_spec("pyarrow") is not None:
        cmds.append([sys.executable, str(repo_root / "benchmarks/beam_official.py"), "--help"])
        cmds.append([sys.executable, str(repo_root / "benchmarks/memory_agent_bench.py"), "--help"])
    if importlib.util.find_spec("numpy") is not None:
        cmds.append([sys.executable, "-m", "benchmarks.chunk_dense_rerank_lme", "--help"])
    for cmd in cmds:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0, f"{cmd} failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()
