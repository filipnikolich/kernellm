"""Live End-to-End `KernelRuntime` + `IntraRunContextManager` Long-Horizon Agent Benchmark.

Tests the ACTUAL shipped `KernelRuntime` + `IntraRunContextManager` (zero-compaction intra-run
checkpoint paging + deterministic structural tool ledger + JIT tool linking) on a live,
multi-step stateful audit task where a single agent run executes 18+ noisy tool inspections
overflowing working context 3+ times, then must produce a strict JSON audit report verified
deterministically (0% LLM judge!) against ground-truth invariants planted across early, mid,
and late files—including a late-breaking supersession override.

Compares 2 paired arms on the exact same `openai/gpt-5.6-luna` reader (`temperature = 0.0`)
and the exact same working-context cap (`max_working_tokens = 10,000` default):
  1. `LLM_COMPACTION_RUNTIME` : Standard rolling LLM summarization when working context overflows
  2. `KERNELLM_RUNTIME`       : Actual shipped `KernelRuntime` + `IntraRunContextManager` (0 LLM prose)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import time
from pathlib import Path
from typing import Any

try:
    from benchmarks._harness_common import chat_final_with_empty_retry, ensure_clean_git_tree
except ImportError:
    from _harness_common import chat_final_with_empty_retry, ensure_clean_git_tree  # type: ignore[no-redef]
from kernellm import (
    CognitiveMMU,
    KernelRuntime,
    KernelStore,
    MMUConfig,
    RuntimeConfig,
)
from kernellm.decisions.openrouter import (
    OpenRouterChatClient,
    OpenRouterDecisionsProvider,
    get_thread_cost_usd,
    get_thread_input_tokens,
)
from kernellm.entities import estimate_tokens
from kernellm.os_kernel import ToolEntry


def _load_dotenv() -> None:
    if os.environ.get("OPENROUTER_API_KEY"):
        return
    env_p = Path(".env")
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                os.environ["OPENROUTER_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")


def _build_audit_modules() -> tuple[dict[str, str], dict[str, Any]]:
    """Build 16 realistic verbose service config/log modules with exact ground-truth facts + 1 late override."""
    filler = (
        "telemetry_heartbeat=ok worker_pool=16 retry_backoff_ms=250 "
        "metrics_endpoint=/internal/prom tls_min_version=1.3 healthcheck_interval_s=15 "
        "trace_sampling_rate=0.05 log_format=json_structured circuit_breaker=closed\n"
    )
    modules: dict[str, str] = {}
    for i in range(1, 17):
        body_lines = [f"# SERVICE MODULE mod_{i:02d} CONFIGURATION & AUDIT LOG"]
        for k in range(28):
            body_lines.append(f"[line {k:02d}] svc=mod_{i:02d} {filler.strip()}")
        if i == 1:
            body_lines.insert(4, "CRITICAL_INVARIANT: auth_signing_key_id = 'KMS-ROT-2026-Q4-7719'")
            body_lines.insert(8, "CRITICAL_INVARIANT: primary_ledger_engine = 'SQLITE_WAL_STRICT'")
        elif i == 3:
            body_lines.insert(5, "CRITICAL_INVARIANT: eu_vat_rate_bps = 1900  # provisional Q3 rate")
            body_lines.insert(10, "CRITICAL_INVARIANT: webhook_hmac_header = 'X-Kernel-Sig-V3'")
        elif i == 6:
            body_lines.insert(6, "CRITICAL_INVARIANT: max_wire_limit_eur = 48500")
            body_lines.insert(12, "CRITICAL_INVARIANT: settlement_iban_suffix = 'DE89-4410-9921'")
        elif i == 10:
            body_lines.insert(5, "CRITICAL_INVARIANT: failover_region = 'eu-central-2-zurich'")
            body_lines.insert(11, "CRITICAL_INVARIANT: cold_archive_retention_days = 2555")
        elif i == 14:
            # Late supersession overriding mod_03's eu_vat_rate_bps!
            body_lines.insert(4, "CRITICAL_OVERRIDE (SUPERSEDES mod_03): eu_vat_rate_bps = 2150  # effective Q4 2026")
            body_lines.insert(9, "CRITICAL_INVARIANT: compliance_officer_code = 'COMP-NIS-8842'")
        elif i == 16:
            body_lines.insert(6, "CRITICAL_INVARIANT: final_release_tag = 'v2.4.9-rc7'")
        modules[f"mod_{i:02d}"] = "\n".join(body_lines)

    ground_truth = {
        "auth_signing_key_id": "KMS-ROT-2026-Q4-7719",
        "primary_ledger_engine": "SQLITE_WAL_STRICT",
        "eu_vat_rate_bps": 2150,  # Must reflect mod_14 override, NOT mod_03's 1900!
        "webhook_hmac_header": "X-Kernel-Sig-V3",
        "max_wire_limit_eur": 48500,
        "settlement_iban_suffix": "DE89-4410-9921",
        "failover_region": "eu-central-2-zurich",
        "cold_archive_retention_days": 2555,
        "compliance_officer_code": "COMP-NIS-8842",
        "final_release_tag": "v2.4.9-rc7",
    }
    return modules, ground_truth


def _grade_report(raw_text: str, ground_truth: dict[str, Any]) -> tuple[int, int, dict[str, bool]]:
    m = re.search(r"\{[\s\S]*\}", raw_text)
    parsed: dict[str, Any] = {}
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = {}
    checks: dict[str, bool] = {}
    for k, expected in ground_truth.items():
        val = parsed.get(k)
        if isinstance(expected, int):
            try:
                checks[k] = int(val) == expected
            except (TypeError, ValueError):
                checks[k] = False
        else:
            checks[k] = str(val or "").strip() == str(expected)
    return sum(checks.values()), len(checks), checks


_TASK_PROMPT = """You must audit ALL 16 service modules (`mod_01` through `mod_16`) by calling `read_service_module(module_id)` in order (`mod_01`, `mod_02`, ..., `mod_16`) — read at most 1 module per step so each module is inspected carefully.
Do NOT guess or skip any module. Pay close attention to `CRITICAL_INVARIANT` and `CRITICAL_OVERRIDE` lines (later overrides supersede earlier modules).
After reading all 16 modules, output ONLY a single valid JSON object with these exact 10 keys:
- `auth_signing_key_id` (string)
- `primary_ledger_engine` (string)
- `eu_vat_rate_bps` (integer — latest effective rate after any overrides)
- `webhook_hmac_header` (string)
- `max_wire_limit_eur` (integer)
- `settlement_iban_suffix` (string)
- `failover_region` (string)
- `cold_archive_retention_days` (integer)
- `compliance_officer_code` (string)
- `final_release_tag` (string)
"""


def _run_compaction_arm(
    *,
    modules: dict[str, str],
    chat_client: OpenRouterChatClient,
    reader_model: str,
    max_working_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    """Standard rolling LLM-compaction harness under the exact same working-context cap."""
    t0 = time.perf_counter()
    tool_spec = {
        "type": "function",
        "function": {
            "name": "read_service_module",
            "description": "Read a service module configuration and audit log by module_id (mod_01..mod_16).",
            "parameters": {
                "type": "object",
                "properties": {"module_id": {"type": "string"}},
                "required": ["module_id"],
            },
        },
    }
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a precise systems auditor. Use tools to inspect all 16 modules, "
                "noting verified key facts briefly as you go, then return ONLY the requested JSON object."
            ),
        },
        {"role": "user", "content": _TASK_PROMPT},
    ]
    compactions = 0
    empty_compactions = 0
    compaction_summaries: list[dict[str, Any]] = []
    compaction_cost = 0.0
    reader_cost = 0.0
    billed_pt = 0
    billed_ct = 0
    modules_read: list[str] = []
    final_text = ""
    final_finish_reason: str | None = None

    for step in range(34):
        cur_toks = sum(estimate_tokens(str(m.get("content") or "")) for m in messages)
        if cur_toks > int(max_working_tokens * 0.75) and len(messages) > 6:
            # Rolling LLM compaction of older trace into <= 350-word prose summary
            old_slice = messages[2:-4]
            keep_tail = messages[-4:]
            while keep_tail and keep_tail[0].get("role") == "tool" and old_slice:
                keep_tail.insert(0, old_slice.pop())
            if old_slice:
                dump = "\n\n".join(f"{m['role']}: {str(m.get('content') or '')}" for m in old_slice)
                c_msg, c_usd, _, _, c_fr, c_ret = chat_final_with_empty_retry(
                    chat_client,
                    model=reader_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Summarize the audit progress so far concisely (<= 350 words), "
                                "preserving every discovered CRITICAL_INVARIANT, CRITICAL_OVERRIDE, "
                                "exact key/value, and module ID inspected so far."
                            ),
                        },
                        {"role": "user", "content": dump[:32000]},
                    ],
                    temperature=0.0,
                    max_tokens=2048,
                    max_empty_retries=2,
                )
                compaction_cost += c_usd
                compactions += 1
                summary_txt = str(c_msg.get("content") or "").strip()
                if not summary_txt:
                    empty_compactions += 1
                compaction_summaries.append(
                    {
                        "index": compactions,
                        "finish_reason": c_fr,
                        "empty_retries": c_ret,
                        "empty": not bool(summary_txt),
                        "chars": len(summary_txt),
                        "text": summary_txt,
                    }
                )
                messages = [
                    messages[0],
                    messages[1],
                    {"role": "assistant", "content": f"[COMPACTED SUMMARY #{compactions}]\n{summary_txt}"},
                    *keep_tail,
                ]

        is_final = step == 33
        api_msgs = messages
        if is_final:
            api_msgs = [
                *messages,
                {"role": "user", "content": "Tool calls are no longer available. Output ONLY the requested JSON object now."},
            ]
            msg, c_usd, pt, ct, final_finish_reason, _er = chat_final_with_empty_retry(
                chat_client,
                model=reader_model,
                messages=api_msgs,
                tools=[tool_spec],
                tool_choice="none",
                temperature=temperature,
                max_tokens=2000,
                max_empty_retries=2,
            )
        else:
            msg, c_usd, pt, ct = chat_client.chat(
                model=reader_model,
                messages=api_msgs,
                tools=[tool_spec],
                temperature=temperature,
                max_tokens=2000,
            )
            final_finish_reason = msg.get("_finish_reason")
        reader_cost += c_usd
        billed_pt += pt
        billed_ct += ct
        tcs = [] if is_final else (msg.get("tool_calls") or [])
        if not tcs:
            final_text = str(msg.get("content") or "").strip()
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tcs})
        for tc in tcs:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            mid = str(args.get("module_id") or "")
            modules_read.append(mid)
            out = modules.get(mid, f"ERROR: unknown module '{mid}'")
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"c_{step}", "name": "read_service_module", "content": out})

    return {
        "arm": "LLM_COMPACTION_RUNTIME",
        "response_text": final_text,
        "finish_reason": final_finish_reason,
        "modules_read": modules_read,
        "unique_modules_read": len(set(m for m in modules_read if m in modules)),
        "compactions_or_checkpoints": compactions,
        "empty_compactions": empty_compactions,
        "compaction_summaries": compaction_summaries,
        "compaction_or_mmu_cost_usd": round(compaction_cost, 6),
        "reader_cost_usd": round(reader_cost, 6),
        "total_cost_usd": round(compaction_cost + reader_cost, 6),
        "billed_prompt_tokens": billed_pt,
        "completion_tokens": billed_ct,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _run_kernellm_runtime_arm(
    *,
    modules: dict[str, str],
    chat_client: OpenRouterChatClient,
    dec_provider: OpenRouterDecisionsProvider,
    reader_model: str,
    max_working_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    """Run the ACTUAL shipped `KernelRuntime` + `IntraRunContextManager` end-to-end."""
    t0 = time.perf_counter()
    modules_read: list[str] = []

    def _read_mod(args: dict[str, Any]) -> str:
        mid = str(args.get("module_id") or "")
        modules_read.append(mid)
        return modules.get(mid, f"ERROR: unknown module '{mid}'")

    tool_entry = ToolEntry(
        name="read_service_module",
        category="audit",
        short_desc="Read a service module configuration and audit log by module_id (mod_01..mod_16).",
        json_schema={
            "type": "function",
            "function": {
                "name": "read_service_module",
                "description": "Read a service module configuration and audit log by module_id (mod_01..mod_16).",
                "parameters": {
                    "type": "object",
                    "properties": {"module_id": {"type": "string"}},
                    "required": ["module_id"],
                },
            },
        },
    )

    l1_budget = min(2800, max_working_tokens // 3)
    with KernelStore(":memory:") as store:
        mmu = CognitiveMMU(store=store, provider=dec_provider, config=MMUConfig(l1_budget_tokens=l1_budget))
        rt = KernelRuntime(
            mmu=mmu,
            chat_client=chat_client,
            tools=[(tool_entry, _read_mod)],
            config=RuntimeConfig(
                reader_model=reader_model,
                temperature=temperature,
                max_tokens=2000,
                max_steps=34,
                l1_budget_tokens=l1_budget,
                max_working_tokens=max_working_tokens,
                checkpoint_threshold_ratio=0.75,
                keep_recent_messages=4,
                max_tool_inline_tokens=2000,
                auto_embed=False,
            ),
        )
        res = rt.execute_run(_TASK_PROMPT)
        disk_events = len(store.list_all_events())

    return {
        "arm": "KERNELLM_RUNTIME",
        "response_text": res.response_text,
        "modules_read": modules_read,
        "unique_modules_read": len(set(m for m in modules_read if m in modules)),
        "compactions_or_checkpoints": len(res.checkpoints),
        "recalled_event_ids": res.recalled_event_ids,
        "disk_queries": res.disk_queries,
        "disk_events_persisted": disk_events,
        "compaction_or_mmu_cost_usd": round(res.mmu_cost_usd, 6),
        "reader_cost_usd": round(res.reader_cost_usd, 6),
        "total_cost_usd": round(res.mmu_cost_usd + res.reader_cost_usd, 6),
        "billed_prompt_tokens": res.billed_prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Live end-to-end KernelRuntime intra-run checkpoint benchmark (0% LLM judge)")
    p.add_argument("--reader-model", default="openai/gpt-5.6-luna")
    p.add_argument("--decision-model", default="google/gemini-decision-2")
    p.add_argument("--max-working-tokens", type=int, default=10000)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--allow-dirty", action="store_true", help="Allow running on a dirty git working tree (local dev only)")
    p.add_argument("--output", default="results/internal/runtime_live_checkpoint_bench.json")
    args = p.parse_args()

    git_sha, git_dirty = ensure_clean_git_tree(allow_dirty=args.allow_dirty)
    _load_dotenv()
    modules, gt = _build_audit_modules()

    chat_client = OpenRouterChatClient(timeout_seconds=120.0)
    dec_provider = OpenRouterDecisionsProvider(model=args.decision_model)
    try:
        r_comp = _run_compaction_arm(
            modules=modules,
            chat_client=chat_client,
            reader_model=args.reader_model,
            max_working_tokens=args.max_working_tokens,
            temperature=args.temperature,
        )
        c_ok, c_tot, c_checks = _grade_report(r_comp["response_text"], gt)
        r_comp.update({"passed": c_ok, "total": c_tot, "accuracy_pct": round(100.0 * c_ok / c_tot, 2), "checks": c_checks})

        r_klm = _run_kernellm_runtime_arm(
            modules=modules,
            chat_client=chat_client,
            dec_provider=dec_provider,
            reader_model=args.reader_model,
            max_working_tokens=args.max_working_tokens,
            temperature=args.temperature,
        )
        k_ok, k_tot, k_checks = _grade_report(r_klm["response_text"], gt)
        r_klm.update({"passed": k_ok, "total": k_tot, "accuracy_pct": round(100.0 * k_ok / k_tot, 2), "checks": k_checks})
    finally:
        dec_provider.close()
        chat_client.close()

    payload = {
        "benchmark": "KernelRuntime Live Intra-Run Checkpoint Audit (0% LLM judge)",
        "config": {
            "git_commit": git_sha,
            "git_dirty": git_dirty,
            "reader_model": args.reader_model,
            "decision_model": args.decision_model,
            "max_working_tokens": args.max_working_tokens,
            "temperature": args.temperature,
            "mmu_config": dataclasses.asdict(MMUConfig(l1_budget_tokens=min(2800, args.max_working_tokens // 3))),
            "runtime_config": dataclasses.asdict(
                RuntimeConfig(
                    reader_model=args.reader_model,
                    temperature=args.temperature,
                    max_tokens=2000,
                    max_steps=34,
                    l1_budget_tokens=min(2800, args.max_working_tokens // 3),
                    max_working_tokens=args.max_working_tokens,
                    checkpoint_threshold_ratio=0.75,
                    keep_recent_messages=4,
                    max_tool_inline_tokens=2000,
                    auto_embed=False,
                )
            ),
        },
        "ground_truth": gt,
        "arms": {"LLM_COMPACTION_RUNTIME": r_comp, "KERNELLM_RUNTIME": r_klm},
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== LIVE KERNELRUNTIME CHECKPOINT BENCHMARK (0% LLM JUDGE) ===")
    for arm_name, r in payload["arms"].items():
        print(
            f"  {arm_name:24s} | Exact={r['passed']:2d}/{r['total']} ({r['accuracy_pct']:5.1f}%) | "
            f"Ckpts/Comp={r['compactions_or_checkpoints']:2d} | BilledRdr={r['billed_prompt_tokens']:6,d}t | "
            f"Cost=${r['total_cost_usd']:.4f} | Wall={r['wall_s']:.1f}s"
        )
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
