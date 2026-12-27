"""Run-as-primitive live executors (Google GenAI native + Google Antigravity SDK).

Each Run is an isolated execution unit whose context window contains ONLY our JIT-assembled
L1 Cache (strictly VERBATIM events + deterministic POINTERs) plus explicit Disk page-fault
tools (`recall_events`, `search_memory_disk`). Zero session carryover, zero LLM compaction.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .mmu import CognitiveMMU
from .models import AuthorityKind, EpistemicKind, EventKind, IntrinsicAxes, L1Context, ScopeKind

_BASE_SYSTEM_PROMPT = """You are running inside KerneLLM.
Your context window is an L1 Cache assembled specifically for this single Run.
Every item below is either:
- [VERBATIM evt_<id>]: exact ground-truth history (never summarized), OR
- [POINTER evt_<id>]: deterministic structural metadata handle to cold Disk memory.

If you need the full verbatim content of any [POINTER evt_<id>], call `recall_events([<id>])`.
If you suspect older decisions or facts are missing from L1, call `search_memory_disk(query)`.
Never guess past decisions when a pointer or disk search can give you ground truth.
"""


@dataclass
class RunExecutionResult:
    run_id: int
    l1_context: L1Context
    response_text: str
    captured_tool_calls: int
    recalled_event_ids: list[int] | None = None


def _shortlist_pre_run(
    mmu: CognitiveMMU,
    prompt: str,
    *,
    use_page_directory: bool,
    top_k_runs: int,
    embed_fn: Callable[[list[str]], list[list[float]]] | None,
    embedding_model: str,
) -> None:
    if not (use_page_directory and mmu.store.list_runs()):
        return
    adaptive_cap = max(top_k_runs, top_k_runs * 2)
    if embed_fn is not None:
        try:
            mmu.hybrid_page_directory_shortlist(
                prompt,
                embed_fn=embed_fn,
                embedding_model=embedding_model,
                top_k_runs=top_k_runs,
                max_adaptive_runs=adaptive_cap,
                min_prob=0.15,
            )
            return
        except Exception:  # noqa: BLE001
            pass
    mmu.page_directory_shortlist(
        prompt,
        top_k_runs=top_k_runs,
        max_adaptive_runs=adaptive_cap,
        min_prob=0.15,
    )


def _persist_zero_write_run(
    mmu: CognitiveMMU,
    run_id: int,
    batch: list[tuple[EventKind, str, str | None, float | None]],
) -> None:
    """$0.00 write-time LLM persistence: append verbatim events with deterministic neutral axes."""
    if not batch:
        return
    with mmu.store.batch():
        for kind, content, tool_name, created_at in batch:
            ev = mmu.store.append_event(
                run_id,
                kind,
                content,
                tool_name=tool_name,
                created_at=created_at,
            )
            is_tool = kind == EventKind.TOOL_UNIT
            mmu.store.save_axes(
                IntrinsicAxes(
                    event_id=ev.id,
                    epistemic_kind=EpistemicKind.SCAFFOLDING if is_tool else EpistemicKind.FACT,
                    authority=AuthorityKind.USER_EXPLICIT
                    if kind == EventKind.USER_MESSAGE
                    else AuthorityKind.AGENT_UNCONFIRMED,
                    scope=ScopeKind.LOCAL if is_tool else ScopeKind.SUBSYSTEM,
                    reconstructibility=0.85 if is_tool else 0.10,
                    state_delta=0.40 if is_tool else 0.75,
                    in_ram=not is_tool,
                    last_accessed_run=run_id,
                    access_count=1,
                )
            )


class GeminiRunExecutor:
    """Executes single atomic Runs directly via `google-genai` with native recall/disk tools.

    Default path matches the benchmarked architecture: $0.00 write-time LLM cost +
    2-level Page Directory (`page_directory_shortlist` -> `assemble_l1`) on read.
    Pass `zero_write_cost=False` to enable full Layer-1/2 causal graph ingestion.
    """

    def __init__(
        self,
        mmu: CognitiveMMU,
        *,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        base_instructions: str = _BASE_SYSTEM_PROMPT,
        zero_write_cost: bool = True,
        use_page_directory: bool = True,
        top_k_runs: int = 6,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        embedding_model: str = "openai/text-embedding-3-small",
    ) -> None:
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError("GeminiRunExecutor requires GEMINI_API_KEY.")
        self.mmu = mmu
        self.model = model
        self.base_instructions = base_instructions
        self.zero_write_cost = zero_write_cost
        self.use_page_directory = use_page_directory
        self.top_k_runs = top_k_runs
        self.embed_fn = embed_fn
        self.embedding_model = embedding_model
        try:
            from google import genai
        except ImportError as err:
            raise RuntimeError(
                "GeminiRunExecutor requires `google-genai`. "
                "Install it with: pip install kernellm[gemini]"
            ) from err
        self.client = genai.Client(api_key=resolved_key)

    def execute_run(
        self,
        prompt: str,
        *,
        budget_tokens: int | None = None,
    ) -> RunExecutionResult:
        """Shortlist Page Directory -> assemble L1 -> execute isolated Run -> verbatim Disk write-back."""
        from google.genai import types as genai_types

        _shortlist_pre_run(
            self.mmu,
            prompt,
            use_page_directory=self.use_page_directory,
            top_k_runs=self.top_k_runs,
            embed_fn=self.embed_fn,
            embedding_model=self.embedding_model,
        )
        l1 = self.mmu.assemble_l1(prompt, budget_tokens=budget_tokens)
        ram_size = len(self.mmu.store.get_ram_items())
        run_rec = self.mmu.store.start_run(
            trigger_prompt=prompt,
            l1_tokens=l1.total_tokens,
            l1_verbatim_count=sum(1 for e in l1.entries if e.mode == "VERBATIM"),
            l1_pointer_count=sum(1 for e in l1.entries if e.mode == "POINTER"),
            ram_size_at_start=ram_size,
            mmu_latency_ms=l1.mmu_latency_ms,
            provider_name=self.mmu.provider.name,
        )

        recalled_ids: list[int] = []
        tool_events: list[tuple[EventKind, str, str | None, float | None]] = []

        def recall_events(event_ids: list[int]) -> str:
            """Page in exact VERBATIM content from Disk for one or more evt_<id> integer IDs."""
            recalled_ids.extend(event_ids)
            events = self.mmu.recall(event_ids)
            if not events:
                return "No events found for requested IDs."
            out = "\n\n".join(
                f"[RECALLED VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content}" for ev in events
            )
            # Do not duplicate already-on-Disk recalled verbatim payloads back to Disk
            return out

        def search_memory_disk(query: str) -> str:
            """Search cold Disk storage and return deterministic POINTER handles."""
            try:
                ptrs = self.mmu.search_disk_pointers(
                    query,
                    limit=10,
                    embed_fn=self.embed_fn,
                    embedding_model=self.embedding_model,
                )
            except Exception:  # noqa: BLE001
                ptrs = self.mmu.search_disk_pointers(query, limit=10)
            out = "\n".join(ptrs) if ptrs else "No matching events found on Disk."
            tool_events.append(
                (EventKind.TOOL_UNIT, f"TOOL search_memory_disk({query!r})\nRESULT:\n{out}", "search_memory_disk", None)
            )
            return out

        system_prompt = f"{self.base_instructions.strip()}\n\n{l1.render_prompt_block()}"
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[recall_events, search_memory_disk],
        )
        response_text = ""
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            response_text = (resp.text or "").strip()
        finally:
            batch: list[tuple[EventKind, str, str | None, float | None]] = [
                (EventKind.USER_MESSAGE, prompt, None, None),
                *tool_events,
            ]
            if response_text:
                batch.append((EventKind.ASSISTANT_TEXT, response_text, None, None))
            try:
                if self.zero_write_cost:
                    _persist_zero_write_run(self.mmu, run_rec.run_id, batch)
                else:
                    self.mmu.ingest_run_events(run_rec.run_id, batch)
            finally:
                self.mmu.store.finish_run(run_rec.run_id)

        return RunExecutionResult(
            run_id=run_rec.run_id,
            l1_context=l1,
            response_text=response_text,
            captured_tool_calls=len(tool_events),
            recalled_event_ids=recalled_ids,
        )


class AntigravityRunExecutor:
    """Executes single atomic coding Runs via `google-antigravity` SDK with zero session carryover.

    Architecture:
      1. Pre-run: CognitiveMMU assembles minimal zero-prose L1 Cache (VERBATIM + POINTER).
      2. Spawns a fresh ephemeral `Agent` scoped to `workspace` with L1 injected into
         `system_instructions` and `recall_events` / `search_memory_disk` exposed as native tools.
      3. Captures every tool call + result via SDK lifecycle hooks (`pre_tool_call_decide` +
         `post_tool_call`) and streams response tokens live.
      4. Tears down the ephemeral `Agent`, runs batched Disk/RAM write-back (`ingest_run_events`),
         and returns complete Run telemetry.
    """

    def __init__(
        self,
        mmu: CognitiveMMU,
        *,
        workspace: str | Path | None = None,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        allow_all_tools: bool = False,
        base_instructions: str = _BASE_SYSTEM_PROMPT,
        zero_write_cost: bool = True,
        use_page_directory: bool = True,
        top_k_runs: int = 6,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        embedding_model: str = "openai/text-embedding-3-small",
    ) -> None:
        self.mmu = mmu
        self.workspace = str(Path(workspace).resolve()) if workspace else str(Path.cwd().resolve())
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.allow_all_tools = allow_all_tools
        self.base_instructions = base_instructions
        self.zero_write_cost = zero_write_cost
        self.use_page_directory = use_page_directory
        self.top_k_runs = top_k_runs
        self.embed_fn = embed_fn
        self.embedding_model = embedding_model

    async def execute_run(
        self,
        prompt: str,
        *,
        budget_tokens: int | None = None,
        on_token: Callable[[str], None] | None = None,
        on_tool: Callable[[str, str], None] | None = None,
    ) -> RunExecutionResult:
        """Assemble L1 -> run ephemeral Antigravity Agent -> write back verbatim events to Disk/RAM."""
        try:
            from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig, hooks
            from google.antigravity.hooks import policy
        except ImportError as err:
            raise RuntimeError(
                "AntigravityRunExecutor requires the optional `google-antigravity` package."
            ) from err

        if not self.api_key:
            raise ValueError("AntigravityRunExecutor requires GEMINI_API_KEY (or GOOGLE_API_KEY).")

        _shortlist_pre_run(
            self.mmu,
            prompt,
            use_page_directory=self.use_page_directory,
            top_k_runs=self.top_k_runs,
            embed_fn=self.embed_fn,
            embedding_model=self.embedding_model,
        )
        l1 = self.mmu.assemble_l1(prompt, budget_tokens=budget_tokens)
        ram_size = len(self.mmu.store.get_ram_items())
        run_rec = self.mmu.store.start_run(
            trigger_prompt=prompt,
            l1_tokens=l1.total_tokens,
            l1_verbatim_count=sum(1 for e in l1.entries if e.mode == "VERBATIM"),
            l1_pointer_count=sum(1 for e in l1.entries if e.mode == "POINTER"),
            ram_size_at_start=ram_size,
            mmu_latency_ms=l1.mmu_latency_ms,
            provider_name=self.mmu.provider.name,
        )

        recalled_ids: list[int] = []
        pending_args: dict[str, str] = {}
        captured_tools: list[tuple[EventKind, str, str | None, float | None]] = []

        # 2. Custom Disk Page-Fault / Recall tools exposed to the ephemeral Agent
        def recall_events(event_ids: list[int]) -> str:
            """Page in exact VERBATIM content from cold Disk for one or more evt_<id> integer IDs."""
            clean = [int(x) for x in event_ids[:10]]
            recalled_ids.extend(clean)
            if on_tool:
                on_tool("recall_events", str(clean))
            events = self.mmu.recall(clean)
            if not events:
                return "No events found for requested IDs."
            return "\n\n".join(
                f"[RECALLED VERBATIM {ev.handle} run_{ev.run_id}]\n{ev.content}" for ev in events
            )

        def search_memory_disk(query: str) -> str:
            """Search cold Disk storage by keywords/entities and return deterministic POINTER handles."""
            if on_tool:
                on_tool("search_memory_disk", repr(query))
            try:
                ptrs = self.mmu.search_disk_pointers(
                    query,
                    limit=10,
                    embed_fn=self.embed_fn,
                    embedding_model=self.embedding_model,
                )
            except Exception:  # noqa: BLE001
                ptrs = self.mmu.search_disk_pointers(query, limit=10)
            return "\n".join(ptrs) if ptrs else "No matching events found on Disk."

        # 3. Lifecycle hooks to capture every tool invocation + result verbatim for Disk storage
        hook_list: list[object] = []
        pre_dec = getattr(hooks, "pre_tool_call", None)
        if pre_dec is not None:
            @pre_dec
            def capture_tool_args(req: object) -> None:
                tid = str(getattr(req, "id", "") or "")
                raw_args = getattr(req, "args", None) or getattr(req, "arguments", None) or ""
                if tid:
                    pending_args[tid] = str(raw_args)

            hook_list.append(capture_tool_args)

        @hooks.post_tool_call
        def capture_tool_result(res: object) -> None:
            tname = str(getattr(res, "name", "tool"))
            tid = str(getattr(res, "id", "") or "")
            targs = pending_args.pop(tid, "") or str(getattr(res, "args", "") or "")
            err = getattr(res, "error", None)
            val = getattr(res, "result", None)
            body = f"ERROR: {err}" if err else str(val if val is not None else "")
            if tname == "recall_events":
                # Recalled payloads are already persisted verbatim on Disk; avoid duplicating them
                return
            if on_tool and tname not in {"recall_events", "search_memory_disk"}:
                on_tool(tname, targs[:80])
            unit = f"TOOL {tname}({targs})\nRESULT:\n{body}"
            captured_tools.append((EventKind.TOOL_UNIT, unit, tname, None))

        hook_list.append(capture_tool_result)

        system_prompt = (
            f"{self.base_instructions.strip()}\n\n"
            f"Active workspace directory: {self.workspace}\n\n"
            f"{l1.render_prompt_block()}"
        )

        policies_list = [policy.allow_all()] if self.allow_all_tools else [policy.safe_defaults()]
        config = LocalAgentConfig(
            model=self.model,
            api_key=self.api_key,
            system_instructions=system_prompt,
            capabilities=CapabilitiesConfig(),
            tools=[recall_events, search_memory_disk],
            hooks=hook_list,
            policies=policies_list,
            workspaces=[self.workspace],
        )

        # 4. Execute ephemeral single-Run Agent and stream tokens live
        output_chunks: list[str] = []
        response_text = ""
        try:
            async with Agent(config) as agent:
                response = await agent.chat(prompt)
                async for token in response:
                    tok_str = str(token)
                    output_chunks.append(tok_str)
                    if on_token:
                        on_token(tok_str)
            response_text = "".join(output_chunks).strip()
        finally:
            # 5. Batched write-back: Disk (all verbatim events) + RAM (semantic Run nodes only)
            batch: list[tuple[EventKind, str, str | None, float | None]] = [
                (EventKind.USER_MESSAGE, prompt, None, None),
                *captured_tools,
            ]
            if response_text:
                batch.append((EventKind.ASSISTANT_TEXT, response_text, None, None))
            try:
                if self.zero_write_cost:
                    _persist_zero_write_run(self.mmu, run_rec.run_id, batch)
                else:
                    self.mmu.ingest_run_events(run_rec.run_id, batch)
            finally:
                self.mmu.store.finish_run(run_rec.run_id)

        return RunExecutionResult(
            run_id=run_rec.run_id,
            l1_context=l1,
            response_text=response_text,
            captured_tool_calls=len(captured_tools),
            recalled_event_ids=recalled_ids,
        )
