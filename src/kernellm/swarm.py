"""Multicore Shared-Memory Swarm Runtime over KerneLLM (v0.2 prototype).

Paradigm: SMP Threads over Shared Virtual Memory (not isolated subagents passing lossy LLM briefs).

- ONE shared central brain: SQLite WAL Disk (`KernelStore`) holding immutable verbatim events.
- N parallel execution cores (`CoreTask`): each core runs an independent LLM execution loop
  with its OWN private L1 Cache assembled directly from the shared Disk by the Decision-Model MMU.
- Zero coordinator briefs, zero LLM-generated summaries, $0.00 write-time LLM cost.
- Real-time `CacheCoherenceBus`: whenever any core publishes a new verbatim decision/contract or
  writes a file, peer cores currently in flight automatically receive a verbatim coherence notice
  on their next tool boundary (SMP L1 cache invalidation / snooping).
"""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .decisions.base import DecisionProvider
from .decisions.openrouter import OpenRouterChatClient, get_thread_cost_usd
from .entities import estimate_tokens
from .mmu import CognitiveMMU, MMUConfig
from .models import AuthorityKind, EpistemicKind, Event, EventKind, IntrinsicAxes, ScopeKind
from .os_kernel import extract_python_contract_verbatim
from .store import KernelStore


@dataclass
class CoreTask:
    """A single execution core assigned to a task against the shared KerneLLM brain."""

    core_name: str
    prompt: str
    target_files: list[str]
    model: str = "google/gemini-3.8-flash"
    l1_budget_tokens: int = 4000
    top_k_runs: int = 8
    max_steps: int = 10


@dataclass
class CoreRunReport:
    core_name: str
    run_id: int
    model: str
    written_files: list[str]
    l1_tokens: int
    extra_recall_tokens: int
    coherence_events_received: int
    published_decisions: int
    decisions_cost_usd: float
    coder_cost_usd: float
    elapsed_ms: float
    final_message: str


class CacheCoherenceBus:
    """In-process SMP snooping bus for real-time verbatim L1 coherence between parallel cores.

    HARD INVARIANT: Only broadcasts exact VERBATIM event handles & contents written by sibling cores.
    Never generates or summarizes prose.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._log: list[tuple[str, Event]] = []  # (publisher_core, exact verbatim Event)

    def publish(self, core_name: str, event: Event) -> None:
        with self._lock:
            self._log.append((core_name, event))

    def drain_since(self, cursor: int, *, exclude_core: str) -> tuple[int, list[tuple[str, Event]]]:
        with self._lock:
            new_cursor = len(self._log)
            items = [(c, ev) for c, ev in self._log[cursor:] if c != exclude_core]
            return new_cursor, items


_SWARM_CORE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_code_file",
            "description": "Write complete source code to a relative file path inside the shared workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "publish_decision",
            "description": (
                "Atomically publish an exact architectural decision, contract, symbol signature, "
                "error code, or rule to the shared KerneLLM Disk so all sibling and future "
                "cores see it verbatim immediately."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "statement": {
                        "type": "string",
                        "description": "Exact verbatim contract, signature, constant, or decision.",
                    }
                },
                "required": ["statement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_events",
            "description": "Fetch exact VERBATIM events from the shared Disk for integer event IDs.",
            "parameters": {
                "type": "object",
                "properties": {"event_ids": {"type": "array", "items": {"type": "integer"}}},
                "required": ["event_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory_disk",
            "description": "Search the shared Disk across all past and sibling runs and return deterministic POINTERs.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


class SharedMemorySwarm:
    """Multicore agent runtime where N parallel cores share ONE zero-prose KerneLLM Disk."""

    def __init__(
        self,
        *,
        db_path: Path,
        workspace: Path,
        decision_provider: DecisionProvider,
        chat_client: OpenRouterChatClient,
    ) -> None:
        self.db_path = db_path
        self.workspace = workspace
        self.decision_provider = decision_provider
        self.chat_client = chat_client
        self.coherence = CacheCoherenceBus()
        self._db_lock = threading.Lock()
        self._fs_lock = threading.Lock()

        # Ensure schema initialized in WAL mode
        store = KernelStore(self.db_path)
        store.close()

    def _open_store(self) -> KernelStore:
        store = KernelStore(self.db_path)
        store.conn.execute("PRAGMA busy_timeout=15000")
        return store

    def append_shared_event(
        self,
        run_id: int,
        kind: EventKind,
        content: str,
        *,
        epistemic: EpistemicKind = EpistemicKind.FACT,
        authority: AuthorityKind = AuthorityKind.AGENT_UNCONFIRMED,
        scope: ScopeKind = ScopeKind.SUBSYSTEM,
        tool_name: str | None = None,
        broadcast_core: str | None = None,
    ) -> Event:
        with self._db_lock:
            store = self._open_store()
            try:
                ev = store.append_event(run_id, kind, content, tool_name=tool_name)
                ax = IntrinsicAxes(
                    event_id=ev.id,
                    epistemic_kind=epistemic,
                    authority=authority,
                    scope=scope,
                    reconstructibility=0.05 if kind != EventKind.TOOL_UNIT else 0.85,
                    state_delta=0.85,
                    in_ram=True,
                    last_accessed_run=run_id,
                    access_count=0,
                )
                store.save_axes(ax)
            finally:
                store.close()
        if broadcast_core is not None:
            self.coherence.publish(broadcast_core, ev)
        return ev

    def _snapshot_workspace_files(self) -> str:
        ignored = {".venv", "venv", ".git", "__pycache__", "node_modules", ".pytest_cache"}
        with self._fs_lock:
            py_files = sorted(
                p
                for p in self.workspace.rglob("*.py")
                if "test_" not in p.name and not (ignored & set(p.relative_to(self.workspace).parts))
            )
            if not py_files:
                return "(no source files yet)"
            blocks = []
            for p in py_files:
                rel = p.relative_to(self.workspace)
                blocks.append(f"--- {rel} ---\n{p.read_text(encoding='utf-8')}")
            return "\n\n".join(blocks)

    def run_core(self, task: CoreTask) -> CoreRunReport:
        t0 = time.perf_counter()
        coherence_cursor, _ = self.coherence.drain_since(0, exclude_core=task.core_name)

        # 1. Start an isolated Run record on the shared Disk & assemble this core's private L1 Cache
        with self._db_lock:
            store = self._open_store()
            try:
                # Snapshot read-only copy in memory for lock-free MMU Decision Model paging!
                # (So parallel cores NEVER contend on SQLite `in_ram` flags!)
                local_store = KernelStore(":memory:")
                store.conn.backup(local_store.conn)
                run = store.start_run(f"[core:{task.core_name}] {task.prompt[:120]}")
                run_id = run.run_id
            finally:
                store.close()

        dec_before = get_thread_cost_usd()
        try:
            cfg = MMUConfig(
                l1_budget_tokens=task.l1_budget_tokens,
                max_ram_items=120,
                constrains_verbatim_threshold=0.50,
                continues_verbatim_threshold=0.55,
                referenced_verbatim_threshold=0.55,
                pointer_threshold=0.25,
            )
            mmu = CognitiveMMU(store=local_store, provider=self.decision_provider, config=cfg)
            mmu.page_directory_shortlist(
                task.prompt,
                top_k_runs=task.top_k_runs,
                max_promoted_events=90,
                min_prob=0.15,
            )
            l1 = mmu.assemble_l1(task.prompt, budget_tokens=task.l1_budget_tokens)
            dec_cost = max(0.0, get_thread_cost_usd() - dec_before)
            l1_block = l1.render_prompt_block()
            l1_toks = l1.total_tokens

            # Record this core's trigger prompt verbatim on the shared Disk ($0 write cost)
            self.append_shared_event(
                run_id,
                EventKind.USER_MESSAGE,
                f"[core:{task.core_name} | trigger]\n{task.prompt}",
                epistemic=EpistemicKind.FACT,
            )

            existing_code = self._snapshot_workspace_files()
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        f"You are execution core `{task.core_name}` running inside a Multicore KerneLLM Swarm.\n"
                        "You share ONE zero-prose virtual memory Disk with all other cores — there are no lossy briefs.\n"
                        "Rules:\n"
                        "1. Strictly obey EVERY verbatim rule, contract, error code, and sibling core decision in L1.\n"
                        "2. If a relevant `[POINTER evt_X]` exists in L1, call `recall_events` before writing code.\n"
                        "3. Whenever you lock in a new public signature, class, constant, error code, or rule that "
                        "sibling/downstream cores must follow, call `publish_decision` so they see it verbatim.\n"
                        "4. Write every requested file cleanly via `write_code_file`.\n\n"
                        f"{l1_block}"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"=== CURRENT WORKSPACE FILES ===\n{existing_code}\n\n"
                        f"=== YOUR CORE TASK ({task.core_name}) ===\n{task.prompt}"
                    ),
                },
            ]

            written: list[str] = []
            extra_toks = 0
            coder_cost = 0.0
            coherence_received = 0
            published_decisions = 0
            final_msg = ""

            for step in range(task.max_steps):
                # SMP L1 Cache Coherence Snoop: inject any new verbatim decisions published by parallel sibling cores!
                coherence_cursor, peer_events = self.coherence.drain_since(
                    coherence_cursor, exclude_core=task.core_name
                )
                if peer_events:
                    coherence_received += len(peer_events)
                    coh_txt = "\n\n".join(
                        f"[COHERENCE BROADCAST from core:{pub} | VERBATIM {ev.handle}]\n{ev.content}"
                        for pub, ev in peer_events
                    )
                    extra_toks += estimate_tokens(coh_txt)
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "=== LIVE SMP CACHE COHERENCE UPDATE (sibling core just committed verbatim) ===\n"
                                f"{coh_txt}"
                            ),
                        }
                    )

                # Ensure files get written after at most 4 memory/decision steps
                active_tools = (
                    [_SWARM_CORE_TOOLS[0], _SWARM_CORE_TOOLS[1]]
                    if step >= 4 and not all(tf in written for tf in task.target_files)
                    else _SWARM_CORE_TOOLS
                )
                msg, c, _pt, _ct = self.chat_client.chat(
                    model=task.model,
                    messages=messages,
                    tools=active_tools,
                    tool_choice="auto",
                )
                coder_cost += c
                tcs = msg.get("tool_calls") or []
                if not tcs:
                    final_msg = str(msg.get("content") or "").strip()
                    if all(tf in written for tf in task.target_files):
                        break
                    messages.append({"role": "assistant", "content": final_msg})
                    missing = [tf for tf in task.target_files if tf not in written]
                    messages.append(
                        {"role": "user", "content": f"Call `write_code_file` now for remaining files: {missing}"}
                    )
                    continue

                messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
                for tc in tcs:
                    tc_id = tc.get("id", f"tc_{step}")
                    fn = tc.get("function") or {}
                    fname = fn.get("name", "")
                    try:
                        parsed_args = json.loads(fn.get("arguments") or "{}")
                        fargs = parsed_args if isinstance(parsed_args, dict) else {}
                    except Exception:  # noqa: BLE001
                        fargs = {}

                    if fname == "write_code_file":
                        rel = str(fargs.get("path") or "").lstrip("/")
                        content = str(fargs.get("content") or "")
                        ws_root = self.workspace.resolve()
                        dest = (ws_root / rel).resolve()
                        if (
                            not rel
                            or dest == ws_root
                            or not dest.is_relative_to(ws_root)
                            or ".git" in dest.relative_to(ws_root).parts
                        ):
                            out = f"Rejected unsafe path: {rel}"
                            messages.append({"role": "tool", "tool_call_id": tc_id, "name": fname, "content": out})
                            continue
                        with self._fs_lock:
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_text(content, encoding="utf-8")
                        if rel not in written:
                            written.append(rel)
                        # Persist exact verbatim file write into shared Disk
                        self.append_shared_event(
                            run_id,
                            EventKind.TOOL_UNIT,
                            f"[core:{task.core_name} | wrote {rel}]\n{content}",
                            epistemic=EpistemicKind.MUTATION,
                            authority=AuthorityKind.AGENT_UNCONFIRMED,
                            tool_name="write_code_file",
                        )
                        # Kernel-space 0ms AST auto-snooping: broadcast verbatim public Python contract
                        # to parallel sibling cores automatically (zero LLM prose, $0.00 cost).
                        auto_note = ""
                        if rel.endswith(".py"):
                            contract = extract_python_contract_verbatim(rel, content)
                            if contract:
                                self.append_shared_event(
                                    run_id,
                                    EventKind.ASSISTANT_TEXT,
                                    contract,
                                    epistemic=EpistemicKind.FACT,
                                    scope=ScopeKind.GLOBAL,
                                    broadcast_core=task.core_name,
                                )
                                auto_note = " + AST contract auto-broadcast to peers"
                        out = f"Wrote {rel} ({len(content)} chars) and committed to shared Disk{auto_note}."
                    elif fname == "publish_decision":
                        stmt = str(fargs.get("statement") or "").strip()
                        if stmt:
                            published_decisions += 1
                            ev = self.append_shared_event(
                                run_id,
                                EventKind.ASSISTANT_TEXT,
                                f"[core:{task.core_name} | DECISION]\n{stmt}",
                                epistemic=EpistemicKind.DECISION,
                                authority=AuthorityKind.AGENT_UNCONFIRMED,
                                scope=ScopeKind.GLOBAL,
                                broadcast_core=task.core_name,
                            )
                            out = f"Published verbatim decision as {ev.handle} to shared Disk & sibling cores."
                        else:
                            out = "Empty decision ignored."
                    elif fname == "recall_events":
                        raw_ids = fargs.get("event_ids")
                        ids: list[int] = []
                        if isinstance(raw_ids, list):
                            for raw_x in raw_ids[:10]:
                                s_x = str(raw_x).strip()
                                if s_x.startswith("evt_"):
                                    s_x = s_x[4:]
                                if s_x.isascii() and s_x.isdigit():
                                    ids.append(int(s_x))
                        with self._db_lock:
                            live_s = self._open_store()
                            try:
                                evs = live_s.get_events(ids)
                            finally:
                                live_s.close()
                        out = "\n\n".join(f"[RECALLED {e.handle} run_{e.run_id}]\n{e.content}" for e in evs) or "No events."
                        extra_toks += estimate_tokens(out)
                    elif fname == "search_memory_disk":
                        q = str(fargs.get("query") or "")
                        with self._db_lock:
                            live_s = self._open_store()
                            try:
                                live_mmu = CognitiveMMU(live_s, self.decision_provider, cfg)
                                ptrs = live_mmu.search_disk_pointers(q, limit=8)
                            finally:
                                live_s.close()
                        out = "\n".join(ptrs) or "No hits."
                        extra_toks += estimate_tokens(out)
                    else:
                        out = f"Unknown tool: {fname}"

                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": fname, "content": out})

            if final_msg:
                self.append_shared_event(
                    run_id,
                    EventKind.ASSISTANT_TEXT,
                    f"[core:{task.core_name} | summary]\n{final_msg}",
                    epistemic=EpistemicKind.FACT,
                )

            return CoreRunReport(
                core_name=task.core_name,
                run_id=run_id,
                model=task.model,
                written_files=written,
                l1_tokens=l1_toks,
                extra_recall_tokens=extra_toks,
                coherence_events_received=coherence_received,
                published_decisions=published_decisions,
                decisions_cost_usd=round(dec_cost, 6),
                coder_cost_usd=round(coder_cost, 6),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                final_message=final_msg,
            )
        finally:
            try:
                with self._db_lock:
                    store = self._open_store()
                    try:
                        store.finish_run(run_id)
                    finally:
                        store.close()
            finally:
                local_store.close()

    def run_wave(self, tasks: list[CoreTask]) -> list[CoreRunReport]:
        """Execute multiple cores in TRUE parallel over the same shared KerneLLM Disk."""
        if len(tasks) == 1:
            return [self.run_core(tasks[0])]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futs = [pool.submit(self.run_core, t) for t in tasks]
            return [f.result() for f in futs]
