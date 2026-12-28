"""Interactive coding REPL and one-shot runner commands for the KerneLLM CLI."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from .mmu import CognitiveMMU, MMUConfig
from .models import L1Context
from .runner import AntigravityRunExecutor
from .store import KernelStore
from .xray import build_xray_html


def print_l1_summary(
    run_id: int,
    l1: L1Context,
    disk_total: int,
    ram_total: int,
    recalls: list[int] | None,
) -> None:
    v_cnt = sum(1 for e in l1.entries if e.mode == "VERBATIM")
    p_cnt = sum(1 for e in l1.entries if e.mode == "POINTER")
    contr = f" | CONTRADICTIONS={l1.contradiction_pairs}" if l1.contradiction_pairs else ""
    rec = f" | recalls={recalls}" if recalls else ""
    print(
        f"\n[run_{run_id} | L1={l1.total_tokens:,}/{l1.budget_tokens:,} tok ({v_cnt}V/{p_cnt}P) | "
        f"RAM={ram_total} | Disk={disk_total} | MMU={l1.mmu_latency_ms:.0f}ms{contr}{rec}]",
        flush=True,
    )


def cmd_code(args: argparse.Namespace) -> None:
    """Run-as-primitive coding REPL or one-shot runner backed by Antigravity SDK + CognitiveMMU."""
    try:
        asyncio.run(_run_code_repl(args))
    except (ImportError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)


async def _run_code_repl(args: argparse.Namespace) -> None:
    from .cli import _build_openrouter_embedder, _build_provider

    provider = _build_provider(args.provider, args.decision_model, pace=args.pace)
    embed_client = None
    embed_fn = None
    if getattr(args, "hybrid_embed", False):
        embed_fn, embed_client = _build_openrouter_embedder(args.embed_model)
    workspace = Path(args.workspace).resolve()
    db_path = Path(args.db) if args.db else (workspace / ".kernellm.sqlite")
    store = KernelStore(db_path)
    last_l1: L1Context | None = None

    try:
        mmu = CognitiveMMU(
            store=store,
            provider=provider,
            config=MMUConfig(l1_budget_tokens=args.budget, max_ram_items=args.max_ram),
        )
        executor = AntigravityRunExecutor(
            mmu=mmu,
            workspace=workspace,
            model=args.model,
            allow_all_tools=args.allow_all,
            zero_write_cost=not getattr(args, "graph_ingest", False),
            embed_fn=embed_fn,
            embedding_model=getattr(args, "embed_model", "openai/text-embedding-3-small"),
        )

        def _on_tok(tok: str) -> None:
            sys.stdout.write(tok)
            sys.stdout.flush()

        def _on_tool(name: str, arg_preview: str) -> None:
            print(f"\n  ⚙ {name}({arg_preview})", file=sys.stderr, flush=True)

        if getattr(args, "prompt", None):
            res = await executor.execute_run(
                args.prompt,
                budget_tokens=args.budget,
                on_token=_on_tok,
                on_tool=_on_tool,
            )
            print()
            print_l1_summary(
                res.run_id,
                res.l1_context,
                len(store.list_all_events()),
                len(store.get_ram_items()),
                res.recalled_event_ids,
            )
            return

        print(
            f"=== KerneLLM Coding Harness (Antigravity SDK) ===\n"
            f"Workspace: {workspace}\n"
            f"Memory DB: {db_path}  "
            f"(Disk={len(store.list_all_events())} | RAM={len(store.get_ram_items())} | Edges={len(store.get_all_edges())})\n"
            f"Model:     {args.model} | MMU: {provider.name} | L1 budget: {args.budget:,} tok | "
            f"Tools: {'allow-all' if args.allow_all else 'safe-defaults'}\n"
            f"Commands:  /status  /l1  /ram  /recall <id>  /xray [file]  /exit\n"
        )

        while True:
            try:
                prompt = input("kernellm> ").strip()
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
            if prompt == "/l1":
                print(last_l1.render_prompt_block() if last_l1 is not None else "  No runs executed yet.")
                continue
            if prompt == "/ram":
                for ev, ax in store.get_ram_items()[-20:]:
                    prev = ev.content[:72].replace("\n", " ")
                    print(
                        f"  {ev.handle:7s} run_{ev.run_id:<3d} {ax.epistemic_kind.value:11s} "
                        f"rec={ax.reconstructibility:.2f} | {prev}"
                    )
                continue
            if prompt.startswith("/recall "):
                ids = [
                    int(raw)
                    for tok in prompt.split()[1:]
                    if (raw := tok.replace("evt_", "")).isascii() and raw.isdigit()
                ]
                for ev in mmu.recall(ids):
                    print(f"\n--- {ev.handle} (run_{ev.run_id}, {ev.kind.value}, {ev.token_count} tok) ---")
                    print(ev.content)
                continue
            if prompt.startswith("/xray"):
                parts = prompt.split(maxsplit=1)
                out_file = Path(parts[1]) if len(parts) > 1 else Path("xray.html")
                out = build_xray_html(db_path, out_path=out_file)
                print(f"  Wrote X-Ray Inspector to {out.resolve()}")
                continue

            before_disk = len(store.list_all_events())
            before_edges = len(store.get_all_edges())
            print()
            res = await executor.execute_run(
                prompt,
                budget_tokens=args.budget,
                on_token=_on_tok,
                on_tool=_on_tool,
            )
            last_l1 = res.l1_context
            print()
            after_disk = len(store.list_all_events())
            after_edges = len(store.get_all_edges())
            print_l1_summary(
                res.run_id,
                res.l1_context,
                after_disk,
                len(store.get_ram_items()),
                res.recalled_event_ids,
            )
            print(
                f"  [write-back: +{after_disk - before_disk} Disk events, "
                f"+{after_edges - before_edges} edges, {res.captured_tool_calls} tool calls]\n"
            )
    finally:
        if embed_client is not None:
            embed_client.close()
        if hasattr(provider, "close"):
            provider.close()
        store.close()
