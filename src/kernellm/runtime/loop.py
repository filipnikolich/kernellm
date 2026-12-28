"""Execution loop for KernelRuntime: steering polls, checkpointing, chat calls, and tool dispatch."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..entities import estimate_tokens
from ..models import EventKind, L1Context
from ..os_kernel import ToolEntry
from ..steering import (
    ActiveRunProfile,
    SelectiveRelevanceGate,
    poll_and_gate_for_run,
    register_active_run,
    render_steering_injection_block,
    unregister_active_run,
    update_active_run_focus,
)
from .checkpoint import (
    IntraRunContextManager,
    _message_to_events,
    _persist_batch_zero_write,
    persist_run_embeddings,
)
from .guard import MemoryToolGuard
from .tools import (
    _KERNEL_MEMORY_TOOLS,
    _REQUEST_TOOLS_SPEC,
    KERNEL_TOOL_NAMES,
    clean_messages_for_api,
    parse_tool_arguments,
    sanitize_obj,
)

if TYPE_CHECKING:
    from . import KernelRuntime


@dataclass
class LoopOutcome:
    final_answer: str
    current_l1: L1Context
    steps: int
    recalled_ids: list[int]
    disk_queries: list[str]
    billed_pt: int
    billed_ct: int
    reader_cost: float
    steering_injections: list[dict[str, Any]]
    steering_filtered_count: int


def run_step_loop(
    runtime: KernelRuntime,
    *,
    run_id: int,
    prompt: str,
    initial_l1: L1Context,
    active_user_tools: dict[str, ToolEntry],
    executed_tool_ledger: list[str],
    ckpt_mgr: IntraRunContextManager,
    build_system: Callable[[L1Context], str],
    steering_gate: SelectiveRelevanceGate | None,
    run_profile_to_register: ActiveRunProfile | None,
    max_tool_inline: int,
) -> LoopOutcome:
    """Run the bounded multi-step tool loop with mid-run steering, checkpoints, and loop guard."""
    cfg = runtime.config
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_system(initial_l1)},
        {"role": "user", "content": prompt},
    ]

    recalled_ids: list[int] = []
    disk_queries: list[str] = []
    guard = MemoryToolGuard()
    steering_injections: list[dict[str, Any]] = []
    steering_filtered_count = 0
    billed_pt = 0
    billed_ct = 0
    reader_cost = 0.0
    steps = 0
    final_answer = ""
    current_l1 = initial_l1

    def _active_tool_schemas(*, include_memory_tools: bool = True) -> list[dict[str, Any]]:
        schemas = list(_KERNEL_MEMORY_TOOLS) if include_memory_tools else []
        if runtime.tool_entries:
            schemas.append(_REQUEST_TOOLS_SPEC)
        schemas.extend(t.json_schema for t in active_user_tools.values())
        return schemas

    try:
        if run_profile_to_register is not None:
            register_active_run(runtime.mmu.store.db_path, run_profile_to_register)

        for step_idx in range(cfg.max_steps):
            steps += 1
            messages, refreshed, _flushed_n = ckpt_mgr.maybe_checkpoint(
                parent_run_id=run_id,
                goal_prompt=prompt,
                messages=messages,
                build_system_prompt=build_system,
            )
            if refreshed is not None:
                current_l1 = refreshed
                if cfg.enable_mid_run_steering:
                    update_active_run_focus(
                        runtime.mmu.store.db_path,
                        run_id,
                        loaded_l1_event_ids=[e.event_id for e in refreshed.entries],
                    )

            if cfg.enable_mid_run_steering and step_idx >= 1 and steering_gate is not None:
                inj_verdicts, filt_verdicts = poll_and_gate_for_run(
                    runtime.mmu.store,
                    runtime.mmu.store.db_path,
                    run_id,
                    gate=steering_gate,
                    delivery_channel="runtime_messages",
                    commit_delivery=True,
                )
                steering_filtered_count += sum(
                    1
                    for fv in filt_verdicts
                    if fv.filter_reason not in {"self_originated", "already_delivered"}
                )
                if inj_verdicts:
                    messages.append(
                        {
                            "role": "user",
                            "content": render_steering_injection_block(inj_verdicts),
                            "_persisted_on_disk": True,
                            "_steering_injection": True,
                        }
                    )
                    steering_injections.extend(v.to_dict(include_content=False) for v in inj_verdicts)

            is_final = step_idx == cfg.max_steps - 1
            api_msgs = clean_messages_for_api(messages)
            if is_final:
                api_msgs = [
                    *api_msgs,
                    {
                        "role": "user",
                        "content": (
                            "Tool calls are no longer available on this final step. "
                            "Provide your final answer now based on all gathered evidence."
                        ),
                    },
                ]
            allow_memory_tools = not guard.suppress_memory_tools_next
            guard.suppress_memory_tools_next = False
            active_tools = _active_tool_schemas(include_memory_tools=allow_memory_tools)
            chat_kwargs: dict[str, Any] = {
                "model": cfg.reader_model,
                "messages": api_msgs,
                "tools": active_tools if active_tools else None,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
            }
            if is_final and active_tools:
                chat_kwargs["tool_choice"] = "none"
            try:
                msg, c_usd, pt, ct = runtime._chat_fn(**chat_kwargs)
            except TypeError:
                chat_kwargs.pop("tool_choice", None)
                if is_final:
                    chat_kwargs["tools"] = None
                msg, c_usd, pt, ct = runtime._chat_fn(**chat_kwargs)
            reader_cost += c_usd
            billed_pt += pt
            billed_ct += ct

            raw_tool_calls = [] if is_final else msg.get("tool_calls")
            valid_tool_calls = (
                [tc for tc in raw_tool_calls if isinstance(tc, dict)]
                if isinstance(raw_tool_calls, list)
                else []
            )
            content = str(msg.get("content") or "").encode("utf-8", errors="replace").decode("utf-8").strip()
            if not valid_tool_calls:
                final_answer = content
                if final_answer:
                    messages.append({"role": "assistant", "content": final_answer})
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": str(msg.get("content") or "").encode("utf-8", errors="replace").decode("utf-8"),
                    "tool_calls": valid_tool_calls,
                }
            )

            per_tool_cap, per_recall_max_chars = _compute_turn_tool_caps(
                valid_tool_calls,
                max_tool_inline=max_tool_inline,
                max_working_tokens=cfg.max_working_tokens,
                checkpoint_threshold_ratio=cfg.checkpoint_threshold_ratio,
            )
            active_recall_keys, active_search_keys = guard.collect_active_keys(messages)
            step_memory_only = True
            step_made_progress = False

            for tc_idx, tc in enumerate(valid_tool_calls):
                tc_id = str(tc.get("id") or f"call_{step_idx}_{tc_idx}")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fname = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                if fname not in {"recall_events", "search_memory_disk"}:
                    step_memory_only = False
                tool_out, msg_meta, made_progress = _dispatch_tool_call(
                    runtime,
                    run_id=run_id,
                    step_idx=step_idx,
                    fname=fname,
                    raw_args=raw_args,
                    prompt=prompt,
                    messages=messages,
                    active_user_tools=active_user_tools,
                    executed_tool_ledger=executed_tool_ledger,
                    per_recall_max_chars=per_recall_max_chars,
                    recalled_ids=recalled_ids,
                    disk_queries=disk_queries,
                    guard=guard,
                    active_recall_keys=active_recall_keys,
                    active_search_keys=active_search_keys,
                )
                if made_progress:
                    step_made_progress = True
                tool_out = tool_out.encode("utf-8", errors="replace").decode("utf-8")

                persisted_now = False
                inline_content = tool_out
                tok_sz = estimate_tokens(tool_out)
                if fname not in KERNEL_TOOL_NAMES and tok_sz > per_tool_cap:
                    saved_ids = _persist_batch_zero_write(
                        runtime.mmu,
                        run_id,
                        [(EventKind.TOOL_UNIT, f"TOOL {fname}({raw_args})\nRESULT:\n{tool_out}", fname)],
                    )
                    persisted_now = True
                    ev_ref = f"evt_{saved_ids[0]}" if saved_ids else "evt_?"
                    preview_chars = max(200, min(1200, per_tool_cap * 3))
                    inline_content = (
                        f"[TOOL_RESULT_PAGED_TO_DISK {ev_ref} (~{tok_sz:,} tok) — "
                        f"full output stored verbatim on Disk; call recall_events([{saved_ids[0] if saved_ids else 0}]) "
                        f"or search_memory_disk(...) if needed]\n"
                        f"{tool_out[:preview_chars]}"
                    )

                tool_msg: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fname,
                    "content": inline_content,
                    "_persisted_on_disk": persisted_now or fname in {"recall_events", "search_memory_disk"},
                }
                tool_msg.update(msg_meta)
                messages.append(tool_msg)

            nudge = guard.record_step_outcome(
                memory_only=step_memory_only,
                made_progress=step_made_progress,
            )
            if nudge is not None:
                messages.append(nudge)
    finally:
        try:
            remaining_batch: list[tuple[EventKind, str, str | None]] = []
            for m in messages[2:]:
                remaining_batch.extend(_message_to_events(m))
            _persist_batch_zero_write(runtime.mmu, run_id, remaining_batch)
            persist_run_embeddings(
                runtime.mmu,
                run_id,
                embed_fn=runtime.embed_fn,
                embedding_model=cfg.embedding_model,
                fallback_text=prompt[:650],
            )
        finally:
            if cfg.enable_mid_run_steering:
                unregister_active_run(runtime.mmu.store.db_path, run_id, status="FINISHED")
            runtime.mmu.store.finish_run(run_id)

    return LoopOutcome(
        final_answer=final_answer,
        current_l1=current_l1,
        steps=steps,
        recalled_ids=recalled_ids,
        disk_queries=disk_queries,
        billed_pt=billed_pt,
        billed_ct=billed_ct,
        reader_cost=reader_cost,
        steering_injections=steering_injections,
        steering_filtered_count=steering_filtered_count,
    )


def _compute_turn_tool_caps(
    valid_tool_calls: list[dict[str, Any]],
    *,
    max_tool_inline: int,
    max_working_tokens: int,
    checkpoint_threshold_ratio: float,
) -> tuple[int, int]:
    n_user_tcs = sum(
        1
        for tc in valid_tool_calls
        if str((tc.get("function") if isinstance(tc.get("function"), dict) else {}).get("name") or "")
        not in KERNEL_TOOL_NAMES
    )
    if n_user_tcs > 1:
        turn_tool_budget = max(
            512,
            min(
                max_tool_inline * n_user_tcs,
                int(max_working_tokens * checkpoint_threshold_ratio * 0.55),
            ),
        )
        per_tool_cap = max(256, min(max_tool_inline, turn_tool_budget // n_user_tcs))
    else:
        per_tool_cap = max_tool_inline

    n_recall_tcs = sum(
        1
        for tc in valid_tool_calls
        if str((tc.get("function") if isinstance(tc.get("function"), dict) else {}).get("name") or "")
        == "recall_events"
    )
    recall_turn_chars = max(4_000, int(max_working_tokens * checkpoint_threshold_ratio * 0.60 * 4))
    per_recall_max_chars = (
        max(512, min(24_000, recall_turn_chars // n_recall_tcs))
        if n_recall_tcs > 1
        else max(4_000, min(24_000, recall_turn_chars))
    )
    return per_tool_cap, per_recall_max_chars


def _dispatch_tool_call(
    runtime: KernelRuntime,
    *,
    run_id: int,
    step_idx: int,
    fname: str,
    raw_args: Any,
    prompt: str,
    messages: list[dict[str, Any]],
    active_user_tools: dict[str, ToolEntry],
    executed_tool_ledger: list[str],
    per_recall_max_chars: int,
    recalled_ids: list[int],
    disk_queries: list[str],
    guard: MemoryToolGuard,
    active_recall_keys: set[tuple[int, int]],
    active_search_keys: set[tuple[str, str | None, str | None, bool]],
) -> tuple[str, dict[str, Any], bool]:
    args, parse_err = parse_tool_arguments(raw_args)
    if parse_err is not None:
        return f"ERROR: {parse_err}", {}, False
    if fname == "recall_events":
        return guard.dispatch_recall(
            runtime.mmu,
            args,
            per_recall_max_chars=per_recall_max_chars,
            recalled_ids=recalled_ids,
            active_recall_keys=active_recall_keys,
        )
    if fname == "search_memory_disk":
        return guard.dispatch_search(
            runtime.mmu,
            args,
            fallback_query=prompt,
            messages=messages,
            embed_fn=runtime.embed_fn,
            embedding_model=runtime.config.embedding_model,
            disk_queries=disk_queries,
            active_search_keys=active_search_keys,
        )
    if fname == "request_tools":
        raw_names = args.get("tool_names")
        if not isinstance(raw_names, list):
            return "ERROR: tool_names must be a list of tool name strings.", {}, False
        wanted = [str(x) for x in raw_names]
        linked_now = [w for w in wanted if w in runtime.tool_by_name]
        for w in linked_now:
            active_user_tools[w] = runtime.tool_by_name[w]
        return (
            (
                f"JIT-linked tools now active: {linked_now}"
                if linked_now
                else f"No matching cold tools found for {wanted}"
            ),
            {},
            bool(linked_now),
        )
    if fname in active_user_tools and fname in runtime.tool_handlers:
        safe_keys = [
            re.sub(r"[^A-Za-z0-9_.-]", "_", str(k))[:24] for k in sorted(args.keys(), key=str)[:8]
        ]
        try:
            args_canon = json.dumps(sanitize_obj(args), sort_keys=True, ensure_ascii=True)
        except (TypeError, ValueError, RecursionError):
            args_canon = raw_args if isinstance(raw_args, str) else "<uncanonicalizable-args>"
        args_sha = hashlib.sha256(args_canon.encode("utf-8", errors="replace")).hexdigest()[:8]

        tool_ok = True
        try:
            tool_out = str(runtime.tool_handlers[fname](args))
        except Exception as exc:  # noqa: BLE001
            tool_ok = False
            tool_out = f"ERROR executing {fname}: {type(exc).__name__}: {exc}"
        executed_tool_ledger.append(
            f"- step {step_idx + 1}: {fname}({','.join(safe_keys)}) "
            f"[args_sha={args_sha}] -> COMPLETED [{'OK' if tool_ok else 'ERROR'}]"
        )
        if runtime.config.enable_mid_run_steering:
            arg_vals = " ".join(str(v)[:160] for v in args.values() if isinstance(v, (str, int, float)))
            update_active_run_focus(runtime.mmu.store.db_path, run_id, touched_text=arg_vals[:320])
        return tool_out, {}, True
    if fname in runtime.tool_handlers:
        return f"ERROR: Tool '{fname}' is cold/unlinked. Call request_tools(['{fname}']) first.", {}, False
    return f"ERROR: Unknown tool '{fname}'.", {}, False
