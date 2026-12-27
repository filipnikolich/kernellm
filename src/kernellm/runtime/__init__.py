"""Unified KerneLLM Runtime: Zero-Compaction Memory + Intra-Run Checkpoints + JIT Tool Linking."""

from __future__ import annotations

import time
from collections.abc import Callable

from ..decisions.base import NoulResult, NoulSpec
from ..decisions.openrouter import (
    OpenRouterChatClient,
    get_thread_cost_usd,
    get_thread_input_tokens,
)
from ..mmu import CognitiveMMU
from ..models import EventKind, L1Context
from ..os_kernel import JITLinkerAndScheduler, JITLinkPlan, ScheduleDecision, SkillEntry, ToolEntry
from ..steering import ActiveRunProfile, SelectiveRelevanceGate, SteeringCandidate
from .checkpoint import (
    CheckpointRecord,
    IntraRunContextManager,
    _message_to_events,
    _persist_batch_zero_write,
)
from .config import ChatFn, RuntimeConfig, ToolHandler, UnifiedRunResult
from .loop import run_step_loop
from .tools import (
    _KERNEL_MEMORY_TOOLS,
    _REQUEST_TOOLS_SPEC,
    _UNIFIED_SYSTEM_PROMPT,
    KERNEL_TOOL_NAMES,
    EmbedFn,
)

__all__ = [
    "ChatFn",
    "CheckpointRecord",
    "EmbedFn",
    "IntraRunContextManager",
    "KernelRuntime",
    "RuntimeConfig",
    "ToolHandler",
    "UnifiedRunResult",
    "_KERNEL_MEMORY_TOOLS",
    "_REQUEST_TOOLS_SPEC",
    "_UNIFIED_SYSTEM_PROMPT",
    "_message_to_events",
    "_persist_batch_zero_write",
]


class KernelRuntime:
    """Unified KerneLLM harness: memory paging + intra-run checkpoints + JIT tool linking."""

    def __init__(
        self,
        mmu: CognitiveMMU,
        *,
        chat_fn: ChatFn | None = None,
        chat_client: OpenRouterChatClient | None = None,
        embed_fn: EmbedFn | None = None,
        tools: list[tuple[ToolEntry, ToolHandler]] | None = None,
        skills: list[SkillEntry] | None = None,
        config: RuntimeConfig | None = None,
    ) -> None:
        self.mmu = mmu
        self.config = config or RuntimeConfig()
        self._owned_client: OpenRouterChatClient | None = None
        if chat_fn is not None:
            self._chat_fn = chat_fn
        elif chat_client is not None:
            self._chat_fn = chat_client.chat
        else:
            self._owned_client = OpenRouterChatClient()
            self._chat_fn = self._owned_client.chat

        self.embed_fn = embed_fn
        if self.embed_fn is None and self.config.auto_embed:
            client = chat_client or self._owned_client
            if client is not None:
                emb_model = self.config.embedding_model

                def _default_embed(texts: list[str]) -> list[list[float]]:
                    vecs, _c, _p = client.embed(texts, model=emb_model)
                    return vecs

                self.embed_fn = _default_embed

        for t, _ in tools or []:
            if t.name in KERNEL_TOOL_NAMES:
                raise ValueError(f"User tool name '{t.name}' conflicts with reserved KerneLLM tool.")
        self.tool_entries: list[ToolEntry] = [t for t, _ in (tools or [])]
        self.tool_handlers: dict[str, ToolHandler] = {t.name: h for t, h in (tools or [])}
        self.tool_by_name: dict[str, ToolEntry] = {t.name: t for t in self.tool_entries}
        self.skills: list[SkillEntry] = list(skills or [])
        self.linker: JITLinkerAndScheduler | None = (
            JITLinkerAndScheduler(self.mmu.provider, self.tool_entries, self.skills)
            if (self.tool_entries or self.skills)
            else None
        )

    def close(self) -> None:
        if self._owned_client is not None:
            self._owned_client.close()
            self._owned_client = None

    def __enter__(self) -> KernelRuntime:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _shortlist_pre_run(self, prompt: str) -> None:
        cfg = self.config
        if not self.mmu.store.list_runs():
            return
        if self.embed_fn is not None:
            try:
                self.mmu.hybrid_page_directory_shortlist(
                    prompt,
                    embed_fn=self.embed_fn,
                    embedding_model=cfg.embedding_model,
                    dense_top_k=cfg.dense_top_k,
                    fts_top_k=cfg.fts_top_k,
                    top_k_runs=cfg.top_k_runs,
                    max_adaptive_runs=cfg.max_adaptive_runs,
                    adaptive_high_prob=cfg.adaptive_high_prob,
                    min_prob=0.15,
                    mutate_ram=False,
                )
                return
            except Exception:  # noqa: BLE001
                pass
        self.mmu.page_directory_shortlist(
            prompt,
            top_k_runs=cfg.top_k_runs,
            max_adaptive_runs=cfg.max_adaptive_runs,
            adaptive_high_prob=cfg.adaptive_high_prob,
            min_prob=0.15,
            mutate_ram=False,
        )

    def _build_steering_scorer(
        self,
    ) -> Callable[[ActiveRunProfile, SteeringCandidate], float | None] | None:
        if not self.config.steering_use_decision_model:
            return None

        def _score(prof: ActiveRunProfile, cand: SteeringCandidate) -> float | None:
            shared_input = (
                f"=== ACTIVE RUN (core={prof.core_name}) ===\n"
                f"Task: {prof.prompt[:400]}\n"
                f"Touched files: {', '.join(prof.file_paths[:8])}\n\n"
                f"=== NEW SHARED-BRAIN EVENT evt_{cand.event_id} ({cand.epistemic_kind}) ===\n"
                f"{cand.content[:500]}"
            )
            answers = self.mmu.provider.evaluate(
                shared_input,
                {
                    "steer": NoulSpec(
                        instructions=(
                            "Should this new shared-brain event be actively injected mid-run "
                            "into THIS specific core's L1 Cache?"
                        ),
                        true_criteria=(
                            "Directly impacts, constrains, or alters this core's active task or files."
                        ),
                        false_criteria="Unrelated to this core's active task and files.",
                        metadata={"layer": "steering", "event_id": str(cand.event_id)},
                    )
                },
            )
            ans = answers.get("steer")
            return float(ans.probability) if isinstance(ans, NoulResult) else None

        return _score

    def execute_run(self, prompt: str, *, budget_tokens: int | None = None) -> UnifiedRunResult:
        """Execute one run with automatic scaling memory, JIT tool linking, and intra-run checkpoints."""
        t0 = time.perf_counter()
        prompt = prompt.encode("utf-8", errors="replace").decode("utf-8")
        cfg = self.config
        l1_budget = budget_tokens or cfg.l1_budget_tokens
        max_tool_inline = (
            cfg.max_tool_inline_tokens
            if cfg.max_tool_inline_tokens is not None
            else min(4_000, max(512, cfg.max_working_tokens // 3))
        )
        dec_cost_0 = get_thread_cost_usd()
        dec_tok_0 = get_thread_input_tokens()

        head_row_pre = self.mmu.store.conn.execute(
            "SELECT COALESCE(MAX(id), 0) AS max_id FROM events"
        ).fetchone()
        initial_head_id = int(head_row_pre["max_id"]) if head_row_pre else 0

        self._shortlist_pre_run(prompt)
        l1 = self.mmu.assemble_l1(prompt, budget_tokens=l1_budget, mutate_ram=False)

        link_plan: JITLinkPlan | None = None
        sched: ScheduleDecision | None = None
        active_user_tools: dict[str, ToolEntry] = {}
        if self.linker is not None:
            link_plan, sched = self.linker.plan_run(prompt)
            for t in link_plan.active_tools:
                active_user_tools[t.name] = t

        run_rec = self.mmu.store.start_run(
            trigger_prompt=prompt[:240],
            l1_tokens=l1.total_tokens,
            l1_verbatim_count=sum(1 for e in l1.entries if e.mode == "VERBATIM"),
            l1_pointer_count=sum(1 for e in l1.entries if e.mode == "POINTER"),
            ram_size_at_start=len(self.mmu.store.get_ram_items()),
            mmu_latency_ms=l1.mmu_latency_ms,
            provider_name=self.mmu.provider.name,
        )
        _persist_batch_zero_write(self.mmu, run_rec.run_id, [(EventKind.USER_MESSAGE, prompt, None)])

        steering_gate: SelectiveRelevanceGate | None = None
        run_profile_to_register: ActiveRunProfile | None = None
        if cfg.enable_mid_run_steering:
            steering_gate = SelectiveRelevanceGate(
                threshold=cfg.steering_threshold,
                decision_scorer=self._build_steering_scorer(),
            )
            run_profile_to_register = ActiveRunProfile.from_run(
                run_id=run_rec.run_id,
                core_name=cfg.core_name,
                prompt=prompt,
                cursor_event_id=initial_head_id,
                loaded_l1_event_ids=[e.event_id for e in l1.entries],
                workstream=cfg.workstream,
                max_steering_tokens=cfg.steering_max_tokens,
            )

        executed_tool_ledger: list[str] = []
        ckpt_mgr = IntraRunContextManager(
            self.mmu,
            max_working_tokens=cfg.max_working_tokens,
            checkpoint_threshold_ratio=cfg.checkpoint_threshold_ratio,
            keep_recent_messages=cfg.keep_recent_messages,
            l1_budget_tokens=l1_budget,
            top_k_runs=cfg.top_k_runs,
            max_adaptive_runs=cfg.max_adaptive_runs,
            dense_top_k=cfg.dense_top_k,
            fts_top_k=cfg.fts_top_k,
            embed_fn=self.embed_fn,
            embedding_model=cfg.embedding_model,
        )

        def _build_system(cur_l1: L1Context) -> str:
            sections = [cfg.base_instructions.strip()]
            if sched is not None:
                sections.append(sched.render_topology_header(run_id=run_rec.run_id))
            if link_plan is not None:
                for sk in link_plan.active_skills:
                    sections.append(f"=== LINKED SKILL: {sk.name} ===\n{sk.verbatim_body}")
                ptr_footer = link_plan.render_pointer_footer()
                if ptr_footer:
                    sections.append(ptr_footer)
            if ckpt_mgr.flushed_turn_count > 0 and executed_tool_ledger:
                if len(executed_tool_ledger) <= 80:
                    ledger_body = "\n".join(executed_tool_ledger)
                else:
                    omitted = len(executed_tool_ledger) - 80
                    ledger_body = "\n".join(
                        executed_tool_ledger[:20]
                        + [f"... ({omitted} intermediate calls omitted; query Disk via search_memory_disk) ..."]
                        + executed_tool_ledger[-60:]
                    )
                sections.append(
                    "=== EXECUTED USER TOOLS IN THIS RUN (DETERMINISTIC CALL LEDGER — DO NOT RE-RUN COMPLETED SIDE EFFECTS) ===\n"
                    + ledger_body
                )
            sections.append(cur_l1.render_prompt_block())
            return "\n\n".join(sections)

        outcome = run_step_loop(
            self,
            run_id=run_rec.run_id,
            prompt=prompt,
            initial_l1=l1,
            active_user_tools=active_user_tools,
            executed_tool_ledger=executed_tool_ledger,
            ckpt_mgr=ckpt_mgr,
            build_system=_build_system,
            steering_gate=steering_gate,
            run_profile_to_register=run_profile_to_register,
            max_tool_inline=max_tool_inline,
        )

        return UnifiedRunResult(
            run_id=run_rec.run_id,
            response_text=outcome.final_answer,
            l1_context=outcome.current_l1,
            steps_executed=outcome.steps,
            checkpoints=ckpt_mgr.checkpoints,
            linked_tools=sorted(active_user_tools.keys()),
            linked_skills=[s.name for s in (link_plan.active_skills if link_plan else [])],
            schedule_mode=sched.mode if sched is not None else "SINGLE_CORE",
            recalled_event_ids=outcome.recalled_ids,
            disk_queries=outcome.disk_queries,
            billed_prompt_tokens=outcome.billed_pt,
            completion_tokens=outcome.billed_ct,
            mmu_input_tokens=get_thread_input_tokens() - dec_tok_0,
            reader_cost_usd=outcome.reader_cost,
            mmu_cost_usd=get_thread_cost_usd() - dec_cost_0,
            wall_ms=(time.perf_counter() - t0) * 1000.0,
            steering_injections=outcome.steering_injections,
            steering_filtered_count=outcome.steering_filtered_count,
        )
