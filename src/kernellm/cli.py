"""CLI entry point for kernellm (`kernellm replay`, `kernellm inspect`, `kernellm chat`, `kernellm xray`)."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

from .cli_code import cmd_code as _cmd_code
from .decisions import (
    DecisionProvider,
    GeminiDecisionsProvider,
    JevProvider,
    MockDecisionProvider,
    OpenRouterDecisionsProvider,
)
from .decisions.openrouter import autoload_dotenv
from .mmu import CognitiveMMU, MMUConfig
from .replay import parse_claude_jsonl, replay_runs
from .runner import GeminiRunExecutor
from .runtime import KernelRuntime, RuntimeConfig
from .store import KernelStore
from .xray import build_xray_html


def _autoload_dotenv() -> None:
    autoload_dotenv()


def _build_provider(name: str, model: str | None, pace: float = 0.0) -> DecisionProvider:
    if name == "mock":
        return MockDecisionProvider()
    if name == "openrouter":
        return OpenRouterDecisionsProvider(model=model or "google/gemini-decision-2")
    if name == "gemini":
        return GeminiDecisionsProvider(model=model or "gemini-decision-2", min_interval_seconds=pace)
    if name == "jev":
        return JevProvider(model=model or "jev-1.13.0")
    raise ValueError(f"Unknown provider: {name}")


def _build_openrouter_embedder(model: str = "openai/text-embedding-3-small"):
    from .decisions.openrouter import OpenRouterChatClient

    client = OpenRouterChatClient(timeout_seconds=60.0)

    def _embed(texts: list[str]) -> list[list[float]]:
        vecs, _cost, _ptok = client.embed(texts, model=model)
        return vecs

    return _embed, client


def _cmd_replay(args: argparse.Namespace) -> None:
    if args.limit <= 0 or args.budget <= 0 or args.max_ram <= 0:
        print("Error: --limit, --budget, and --max-ram must be positive integers.", file=sys.stderr)
        sys.exit(2)
    if not Path(args.jsonl).is_file():
        print(f"Error: JSONL transcript not found: {args.jsonl}", file=sys.stderr)
        sys.exit(2)
    try:
        provider = _build_provider(args.provider, args.model, pace=args.pace)
        store = KernelStore(args.db)
    except (ValueError, sqlite3.Error, OSError) as exc:
        print(f"Error initializing replay: {exc}", file=sys.stderr)
        sys.exit(2)
    try:
        cfg = MMUConfig(l1_budget_tokens=args.budget, max_ram_items=args.max_ram)
        mmu = CognitiveMMU(store=store, provider=provider, config=cfg)
        runs = parse_claude_jsonl(args.jsonl, max_runs=args.limit)
        report = replay_runs(
            mmu, runs, source_file=str(args.jsonl), budget_tokens=args.budget, progress=True
        )
        print(f"Source:        {report.source_file}")
        print(f"Provider:      {report.provider}")
        print(f"Runs replayed: {report.runs_replayed}")
        print(f"Disk events:   {report.total_disk_events}  |  Final RAM: {report.final_ram_events}")
        print(
            f"Raw tokens:    {report.total_raw_tokens:,}  |  "
            f"Mean L1: {report.mean_l1_tokens:,.1f}  |  Max L1: {report.max_l1_tokens:,}"
        )
        print(f"Mean MMU ms:   {report.mean_mmu_latency_ms:.2f} ms")
        print(f"Graph edges:   {json.dumps(report.edge_counts)}")
        print("\nRun | RawCumTok |  L1Tok | Ratio | Verb | Ptr | RAM | SupSkip | Contr | MMU(ms) | Prompt")
        print("-" * 105)
        for m in report.per_run:
            print(
                f"{m.run_index:3d} | {m.raw_cumulative_tokens:9,d} | {m.l1_tokens:6,d} | "
                f"{m.compression_ratio:5.1f}x | {m.verbatim_count:4d} | {m.pointer_count:3d} | "
                f"{m.ram_size:3d} | {m.superseded_skipped:7d} | {m.contradictions:5d} | "
                f"{m.mmu_latency_ms:7.1f} | {m.prompt_preview[:42]}"
            )
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(dataclasses.asdict(report), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            print(f"\nSaved full JSON report to {args.out}")
    except (UnicodeDecodeError, sqlite3.Error, OSError, ValueError) as exc:
        print(f"Error during replay: {exc}", file=sys.stderr)
        sys.exit(2)
    finally:
        if hasattr(provider, "close"):
            provider.close()
        store.close()


def _cmd_inspect(args: argparse.Namespace) -> None:
    try:
        store = KernelStore(args.db, read_only=True)
    except (FileNotFoundError, sqlite3.Error, OSError) as exc:
        print(f"Error opening database {args.db}: {exc}", file=sys.stderr)
        sys.exit(2)
    try:
        runs = store.list_runs()
        events = store.list_all_events()
        ram = store.get_ram_items()
        edges = store.get_all_edges()
        print(f"DB: {args.db}")
        print(f"Runs: {len(runs)} | Disk events: {len(events)} | RAM events: {len(ram)} | Edges: {len(edges)}")
        print("\nRecent RAM items:")
        for ev, ax in ram[-15:]:
            preview = ev.content[:75].replace("\n", " ")
            print(
                f"  {ev.handle:7s} run_{ev.run_id:<3d} {ax.epistemic_kind.value:11s} "
                f"{ax.authority.value:17s} rec={ax.reconstructibility:.2f} | {preview}"
            )
        if edges:
            print("\nRecent Causal Graph Edges:")
            for e in edges[-20:]:
                print(f"  evt_{e.src_id} --[{e.relation.value} p={e.probability:.2f}]--> evt_{e.dst_id}")
    except (sqlite3.Error, IndexError, KeyError, TypeError, ValueError) as exc:
        print(f"Error reading KerneLLM database {args.db}: {exc}", file=sys.stderr)
        sys.exit(2)
    finally:
        store.close()


def _cmd_xray(args: argparse.Namespace) -> None:
    try:
        out = build_xray_html(args.db, eval_json_path=args.eval, out_path=args.out)
    except (FileNotFoundError, ValueError, json.JSONDecodeError, sqlite3.Error, OSError) as exc:
        print(f"Error generating X-Ray HTML: {exc}", file=sys.stderr)
        sys.exit(2)
    print(f"Wrote X-Ray Inspector to {out.resolve()}")


def _cmd_chat(args: argparse.Namespace) -> None:
    try:
        provider = _build_provider(args.provider, args.decision_model, pace=args.pace)
    except (ValueError, RuntimeError) as exc:
        print(f"Error initializing decision provider: {exc}", file=sys.stderr)
        sys.exit(2)
    embed_client = None
    embed_fn = None
    if getattr(args, "hybrid_embed", False):
        embed_fn, embed_client = _build_openrouter_embedder(args.embed_model)
    store = KernelStore(args.db)
    backend = getattr(args, "backend", "openrouter")
    model = args.model or ("openai/gpt-5.6-luna" if backend == "openrouter" else "gemini-2.5-flash")
    if backend == "openrouter" and getattr(args, "graph_ingest", False):
        print(
            "Warning: --graph-ingest is only supported with --backend gemini; ignored on openrouter backend.",
            file=sys.stderr,
        )
    if backend == "gemini" and getattr(args, "max_working_tokens", None) is not None:
        print(
            "Warning: --max-working-tokens is only supported with --backend openrouter; ignored on gemini backend.",
            file=sys.stderr,
        )
    runtime: KernelRuntime | None = None
    try:
        mmu = CognitiveMMU(
            store=store,
            provider=provider,
            config=MMUConfig(l1_budget_tokens=args.budget, max_ram_items=args.max_ram),
        )
        if backend == "openrouter":
            rt_cfg = RuntimeConfig(
                reader_model=model,
                l1_budget_tokens=args.budget,
                auto_embed=False,
                embedding_model=getattr(args, "embed_model", "openai/text-embedding-3-small"),
                max_working_tokens=getattr(args, "max_working_tokens", None) or 24_000,
            )
            runtime = KernelRuntime(mmu=mmu, embed_fn=embed_fn, config=rt_cfg)
            executor: Any = runtime
        else:
            executor = GeminiRunExecutor(
                mmu=mmu,
                model=model,
                zero_write_cost=not getattr(args, "graph_ingest", False),
                embed_fn=embed_fn,
                embedding_model=getattr(args, "embed_model", "openai/text-embedding-3-small"),
            )
        print(
            f"KerneLLM live chat | Backend={backend} | DB={args.db} | Model={model} | MMU={provider.name} | "
            f"L1 budget={args.budget} tok\nType /exit to quit, /status to inspect memory.\n"
        )
        while True:
            try:
                prompt = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not prompt:
                continue
            if prompt in {"/exit", "/quit"}:
                break
            if prompt == "/status":
                print(
                    f"  Runs={len(store.list_runs())} | Disk={len(store.list_all_events())} | "
                    f"RAM={len(store.get_ram_items())} | Edges={len(store.get_all_edges())}"
                )
                continue
            try:
                res = executor.execute_run(prompt, budget_tokens=args.budget)
            except Exception as exc:  # noqa: BLE001
                print(f"\n  [error] {type(exc).__name__}: {exc}\n", file=sys.stderr)
                continue
            l1 = res.l1_context
            v_cnt = sum(1 for e in l1.entries if e.mode == "VERBATIM")
            p_cnt = sum(1 for e in l1.entries if e.mode == "POINTER")
            ckpts = len(getattr(res, "checkpoints", []) or [])
            ckpt_str = f" | checkpoints={ckpts}" if ckpts else ""
            print(
                f"  [run_{res.run_id} | L1={l1.total_tokens} tok ({v_cnt}V/{p_cnt}P) | "
                f"MMU={l1.mmu_latency_ms:.0f}ms | recalls={res.recalled_event_ids or []}{ckpt_str}]"
            )
            print(f"\nagent> {res.response_text}\n")
    finally:
        if runtime is not None:
            runtime.close()
        if embed_client is not None:
            embed_client.close()
        if hasattr(provider, "close"):
            provider.close()
        store.close()


def _cmd_hook_steer(args: argparse.Namespace) -> None:
    from .steering import handle_agy_hook_steer

    raw = sys.stdin.read()
    try:
        hook_input = json.loads(raw) if raw.strip() else {}
        if not isinstance(hook_input, dict):
            hook_input = {}
    except json.JSONDecodeError:
        hook_input = {}
    db_path = args.db or os.environ.get("KERNELLM_DB_PATH") or ".kernellm.sqlite"
    out = handle_agy_hook_steer(event_type=args.event, hook_input=hook_input, db_path=db_path)
    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _register_cli_plugins(subparsers: Any) -> None:
    """Discover optional CLI plugin subcommands registered under `kernellm.cli_plugins`."""
    try:
        eps = importlib.metadata.entry_points(group="kernellm.cli_plugins")
    except Exception:  # noqa: BLE001
        return
    for ep in eps:
        try:
            register_fn = ep.load()
            if callable(register_fn):
                register_fn(subparsers)
        except Exception:  # noqa: BLE001
            continue


def main() -> None:
    _autoload_dotenv()
    parser = argparse.ArgumentParser(prog="kernellm", description="KerneLLM CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rep = sub.add_parser("replay", help="Replay a Claude Code .jsonl session through the MMU")
    p_rep.add_argument("jsonl", type=Path, help="Path to .jsonl transcript")
    p_rep.add_argument("--provider", choices=["mock", "openrouter", "gemini", "jev"], default="mock")
    p_rep.add_argument("--model", default=None, help="Override decision model name")
    p_rep.add_argument("--limit", type=int, default=25, help="Max runs to replay")
    p_rep.add_argument("--budget", type=int, default=8000, help="L1 token budget")
    p_rep.add_argument("--max-ram", type=int, default=120, help="Max RAM items before eviction")
    p_rep.add_argument("--pace", type=float, default=0.0, help="Min seconds between API calls")
    p_rep.add_argument("--db", default=":memory:", help="SQLite DB path (default: in-memory)")
    p_rep.add_argument("--out", type=Path, default=None, help="Optional JSON report output path")
    p_rep.set_defaults(func=_cmd_replay)

    p_ins = sub.add_parser("inspect", help="Inspect a saved kernellm SQLite DB")
    p_ins.add_argument("db", type=Path, help="Path to SQLite DB")
    p_ins.set_defaults(func=_cmd_inspect)

    p_xray = sub.add_parser("xray", help="Generate interactive HTML X-Ray Inspector")
    p_xray.add_argument("db", type=Path, help="Path to SQLite DB")
    p_xray.add_argument("--eval", type=Path, default=None, help="Optional eval_continuity JSON")
    p_xray.add_argument("--out", type=Path, default=Path("xray.html"), help="Output HTML path")
    p_xray.set_defaults(func=_cmd_xray)

    p_chat = sub.add_parser("chat", help="Unified zero-compaction KerneLLM chat (OpenRouter or Gemini)")
    p_chat.add_argument("--db", default="kernellm.sqlite", help="SQLite DB path")
    p_chat.add_argument("--backend", choices=["openrouter", "gemini"], default="openrouter")
    p_chat.add_argument("--model", default=None, help="Chat model")
    p_chat.add_argument("--provider", choices=["openrouter", "gemini", "jev", "mock"], default="openrouter")
    p_chat.add_argument("--decision-model", default=None, help="Override decision model name")
    p_chat.add_argument("--budget", type=int, default=6000, help="L1 token budget")
    p_chat.add_argument("--max-working-tokens", type=int, default=None)
    p_chat.add_argument("--max-ram", type=int, default=120, help="Max RAM items")
    p_chat.add_argument("--pace", type=float, default=0.5, help="Min seconds between decision calls")
    p_chat.add_argument("--graph-ingest", action="store_true")
    p_chat.add_argument("--hybrid-embed", action="store_true")
    p_chat.add_argument("--embed-model", default="openai/text-embedding-3-small")
    p_chat.set_defaults(func=_cmd_chat)

    for cmd_name, help_txt, is_oneshot in (
        ("code", "Interactive coding REPL (experimental; requires optional google-antigravity SDK)", False),
        ("run", "Execute one atomic coding Run (experimental; requires optional google-antigravity SDK)", True),
    ):
        p_c = sub.add_parser(cmd_name, help=help_txt)
        if is_oneshot:
            p_c.add_argument("prompt", help="Single Run prompt to execute")
        p_c.add_argument("--workspace", "-w", default=".", help="Workspace directory (default: cwd)")
        p_c.add_argument("--db", default=None, help="SQLite memory DB (default: <workspace>/.kernellm.sqlite)")
        p_c.add_argument("--model", default="gemini-3.8-flash", help="Agent model")
        p_c.add_argument("--provider", choices=["openrouter", "gemini", "jev", "mock"], default="openrouter")
        p_c.add_argument("--decision-model", default=None, help="Override decision model name")
        p_c.add_argument("--budget", type=int, default=6000, help="L1 Cache token budget")
        p_c.add_argument("--max-ram", type=int, default=120, help="Max RAM items")
        p_c.add_argument("--pace", type=float, default=0.5, help="Min seconds between decision calls")
        p_c.add_argument("--allow-all", action="store_true")
        p_c.add_argument("--graph-ingest", action="store_true")
        p_c.add_argument("--hybrid-embed", action="store_true")
        p_c.add_argument("--embed-model", default="openai/text-embedding-3-small")
        p_c.set_defaults(func=_cmd_code)

    _register_cli_plugins(sub)

    if "hook-steer" not in sub.choices:
        p_hk = sub.add_parser("hook-steer", help="Lifecycle hook entry point for selective L1 steering")
        p_hk.add_argument("--event", choices=["pre_invocation", "stop"], default="pre_invocation")
        p_hk.add_argument("--db", default=None, help="SQLite WAL DB path")
        p_hk.set_defaults(func=_cmd_hook_steer)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
