"""KerneLLM OS Layer: JIT Dynamic Linker (Tools & Skills) + System-1 Execution Scheduler.

Core Principle — 100% Kernel-Space Transparency:
  The user-space agent does NOT need to call special memory/coordination tools in normal operation:
    1. `JITLinker` (Decision Model `dlopen`): before each Run, scores the full Tool & Skill
       Registry in ONE parallel System-1 forward pass, loading ONLY needed tool JSON schemas and
       verbatim skill docs into L1 (`VERBATIM`), demoting borderline ones to 1-line `POINTER`s
       (loadable via rare `request_tools` page-fault), and keeping irrelevant ones cold on Disk.
    2. `KernelScheduler` (System-1 `ChoiceSpec` + `NoulSpec`): before each Run, classifies whether
       the task should run `SINGLE_CORE`, `MULTICORE_PARALLEL`, or `MULTICORE_STAGED` — and emits
       a deterministic 1-line `[TOPOLOGY: ...]` header with zero LLM-generated prose.
    3. `extract_python_contract_verbatim`: 0ms deterministic AST extractor that automatically
       broadcasts public class/function/constant signatures to the SMP `CacheCoherenceBus` when
       a core writes a Python file — so cores need ZERO custom `publish_decision` tool calls!
"""

from __future__ import annotations

import ast
import json
import time
from dataclasses import dataclass
from typing import Any

from .decisions.base import ChoiceResult, ChoiceSpec, DecisionProvider, NoulResult, NoulSpec, QuestionSpec
from .entities import estimate_tokens


@dataclass(frozen=True)
class ToolEntry:
    name: str
    category: str
    short_desc: str
    json_schema: dict[str, Any]

    @property
    def schema_tokens(self) -> int:
        return estimate_tokens(json.dumps(self.json_schema))


@dataclass(frozen=True)
class SkillEntry:
    name: str
    short_desc: str
    verbatim_body: str

    @property
    def body_tokens(self) -> int:
        return estimate_tokens(self.verbatim_body)


@dataclass
class JITLinkPlan:
    active_tools: list[ToolEntry]
    pointer_tools: list[ToolEntry]
    active_skills: list[SkillEntry]
    pointer_skills: list[SkillEntry]
    tool_probs: dict[str, float]
    skill_probs: dict[str, float]
    full_registry_tokens: int
    linked_tokens: int
    savings_ratio: float
    latency_ms: float

    def render_pointer_footer(self) -> str:
        lines: list[str] = []
        if self.pointer_tools:
            lines.append("=== COLD TOOL POINTERS (unlinked tools available on demand) ===")
            for t in self.pointer_tools:
                lines.append(f"[tool_ptr:{t.name} | cat:{t.category} | {t.short_desc[:80]}]")
        if self.pointer_skills:
            lines.append("=== COLD SKILL POINTERS (unlinked skills available on demand) ===")
            for s in self.pointer_skills:
                lines.append(f"[skill_ptr:{s.name} | {s.short_desc[:80]}]")
        return "\n".join(lines)


@dataclass
class ScheduleDecision:
    mode: str  # "SINGLE_CORE" | "MULTICORE_PARALLEL" | "MULTICORE_STAGED"
    mode_probabilities: dict[str, float]
    is_decomposable_prob: float
    needs_contract_first_prob: float
    fork_available: bool
    latency_ms: float

    def render_topology_header(
        self,
        *,
        run_id: int,
        core_name: str = "main",
        wave: str = "1/1",
        peers: list[str] | None = None,
        owned_files: list[str] | None = None,
    ) -> str:
        """100% deterministic runtime topology header (zero LLM prose)."""
        if self.mode == "SINGLE_CORE":
            fork_flag = "available" if self.fork_available else "off"
            return f"[TOPOLOGY: SINGLE_CORE | run_{run_id} | core:{core_name} | fork_cores:{fork_flag}]"
        peer_str = ",".join(peers or [])
        own_str = ",".join(owned_files or [])
        return (
            f"[TOPOLOGY: {self.mode} | run_{run_id} | wave:{wave} | core:{core_name} | "
            f"peers:[{peer_str}] | owned_files:[{own_str}] | coherence_bus:LIVE]"
        )


class JITLinkerAndScheduler:
    """Evaluates Tool/Skill JIT linking AND Execution Scheduling in ONE combined Decision Model pass."""

    def __init__(
        self,
        provider: DecisionProvider,
        tools: list[ToolEntry],
        skills: list[SkillEntry],
        *,
        tool_active_threshold: float = 0.45,
        tool_pointer_threshold: float = 0.15,
        skill_active_threshold: float = 0.50,
        skill_pointer_threshold: float = 0.18,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.skills = skills
        self.tool_active_threshold = tool_active_threshold
        self.tool_pointer_threshold = tool_pointer_threshold
        self.skill_active_threshold = skill_active_threshold
        self.skill_pointer_threshold = skill_pointer_threshold

    def plan_run(
        self,
        prompt: str,
        *,
        repo_context: str = "",
    ) -> tuple[JITLinkPlan, ScheduleDecision]:
        """ONE single non-autoregressive Decision Model forward pass performs:
        1. JIT Tool selection (VERBATIM schema vs POINTER vs cold)
        2. JIT Skill selection (VERBATIM SKILL.md vs POINTER vs cold)
        3. Execution Topology Scheduling (SINGLE_CORE vs MULTICORE_PARALLEL vs MULTICORE_STAGED)
        """
        t0 = time.perf_counter()
        lines = [
            "=== INCOMING USER TASK / PROMPT ===",
            prompt[:2500],
        ]
        if repo_context:
            lines.extend(["\n=== REPO / WORKSPACE SNAPSHOT ===", repo_context[:1500]])

        lines.append("\n=== REGISTERED TOOLS ===")
        for t in self.tools:
            lines.append(f"- tool `{t.name}` [{t.category}]: {t.short_desc}")

        lines.append("\n=== REGISTERED SKILLS ===")
        for s in self.skills:
            lines.append(f"- skill `{s.name}`: {s.short_desc}")

        shared_input = "\n".join(lines)

        questions: dict[str, QuestionSpec] = {}
        tool_qids: list[tuple[str, ToolEntry]] = []
        for idx, t in enumerate(self.tools):
            qid = f"t_{idx}"
            tool_qids.append((qid, t))
            questions[qid] = NoulSpec(
                instructions=f"Will the agent likely need tool `{t.name}` ({t.short_desc}) to complete INCOMING USER TASK / PROMPT?",
                true_criteria="Directly useful or required for executing or verifying this task.",
                false_criteria="Unrelated capability not needed for this task.",
            )
        skill_qids: list[tuple[str, SkillEntry]] = []
        for idx, s in enumerate(self.skills):
            qid = f"s_{idx}"
            skill_qids.append((qid, s))
            questions[qid] = NoulSpec(
                instructions=f"Does skill `{s.name}` ({s.short_desc}) apply to INCOMING USER TASK / PROMPT?",
                true_criteria="This task directly involves the domain or workflow of this skill.",
                false_criteria="Unrelated domain or workflow.",
            )

        # System-1 Execution Scheduler questions in the EXACT SAME forward pass!
        questions["sched_mode"] = ChoiceSpec(
            instructions=(
                "Choose the optimal execution topology for INCOMING USER TASK / PROMPT."
            ),
            criteria={
                "SINGLE_CORE": (
                    "Single focused question, small bugfix, single-file edit, sequential debugging, "
                    "or tightly coupled task where spawning parallel workers adds overhead."
                ),
                "MULTICORE_PARALLEL": (
                    "Task naturally splits into 2+ independent subtasks touching disjoint files or domains "
                    "that can execute concurrently right away without a shared contract step first."
                ),
                "MULTICORE_STAGED": (
                    "Large multi-module system build or cross-cutting architecture refactor where shared "
                    "contracts/interfaces/schemas must be locked first (Wave 1), then multiple independent "
                    "modules built in parallel (Wave 2), then integrated/verified (Wave 3)."
                ),
            },
        )
        questions["sched_decomposable"] = NoulSpec(
            instructions="Can INCOMING USER TASK / PROMPT be cleanly split into 2+ parallel subtasks on disjoint files/modules?",
            true_criteria="Clearly benefits from parallel workers on distinct components.",
            false_criteria="Single small, sequential, or tightly coupled task.",
        )
        questions["sched_contract_first"] = NoulSpec(
            instructions=(
                "If parallelized, do the subtasks share new interfaces, types, schemas, or API contracts "
                "that must be defined BEFORE parallel workers implement their modules?"
            ),
            true_criteria="Requires a contract/types/schema wave before parallel implementation.",
            false_criteria="Subtasks are fully independent or single-core.",
        )

        answers = self.provider.evaluate(shared_input, questions)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        tool_probs: dict[str, float] = {}
        active_tools: list[ToolEntry] = []
        pointer_tools: list[ToolEntry] = []
        for qid, t in tool_qids:
            res = answers[qid]
            if not isinstance(res, NoulResult):
                raise TypeError(f"Expected NoulResult for tool {t.name}, got {type(res).__name__}")
            tool_probs[t.name] = round(res.probability, 4)
            if res.probability >= self.tool_active_threshold:
                active_tools.append(t)
            elif res.probability >= self.tool_pointer_threshold:
                pointer_tools.append(t)

        skill_probs: dict[str, float] = {}
        active_skills: list[SkillEntry] = []
        pointer_skills: list[SkillEntry] = []
        for qid, s in skill_qids:
            res = answers[qid]
            if not isinstance(res, NoulResult):
                raise TypeError(f"Expected NoulResult for skill {s.name}, got {type(res).__name__}")
            skill_probs[s.name] = round(res.probability, 4)
            if res.probability >= self.skill_active_threshold:
                active_skills.append(s)
            elif res.probability >= self.skill_pointer_threshold:
                pointer_skills.append(s)

        full_tok = sum(t.schema_tokens for t in self.tools) + sum(s.body_tokens for s in self.skills)
        linked_tok = (
            sum(t.schema_tokens for t in active_tools)
            + sum(s.body_tokens for s in active_skills)
            + estimate_tokens(
                "\n".join(
                    [*(f"[tool_ptr:{t.name}|{t.short_desc[:80]}]" for t in pointer_tools),
                     *(f"[skill_ptr:{s.name}|{s.short_desc[:80]}]" for s in pointer_skills)]
                )
            )
        )

        link_plan = JITLinkPlan(
            active_tools=active_tools,
            pointer_tools=pointer_tools,
            active_skills=active_skills,
            pointer_skills=pointer_skills,
            tool_probs=tool_probs,
            skill_probs=skill_probs,
            full_registry_tokens=full_tok,
            linked_tokens=linked_tok,
            savings_ratio=round(full_tok / max(1, linked_tok), 1),
            latency_ms=round(dt_ms, 1),
        )

        mode_ans = answers["sched_mode"]
        decomp_ans = answers["sched_decomposable"]
        contract_ans = answers["sched_contract_first"]
        if not (
            isinstance(mode_ans, ChoiceResult)
            and isinstance(decomp_ans, NoulResult)
            and isinstance(contract_ans, NoulResult)
        ):
            raise TypeError("Unexpected decision result types for schedule decision")

        sched = ScheduleDecision(
            mode=mode_ans.choice,
            mode_probabilities={k: round(v, 4) for k, v in mode_ans.probabilities.items()},
            is_decomposable_prob=round(decomp_ans.probability, 4),
            needs_contract_first_prob=round(contract_ans.probability, 4),
            fork_available=decomp_ans.probability >= 0.35,
            latency_ms=round(dt_ms, 1),
        )
        return link_plan, sched


def extract_python_contract_verbatim(rel_path: str, source_code: str) -> str | None:
    """0ms deterministic AST extractor for kernel-level auto-snooping on `write_code_file`.

    Zero LLM calls, zero LLM prose: extracts exact public constants, classes, dataclass fields,
    and function signatures verbatim from Python source so parallel sibling cores automatically
    receive live CacheCoherenceBus broadcasts WITHOUT the agent calling any custom publish tool!
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return None

    lines = [f"[AUTO-CONTRACT {rel_path}]"]
    found = 0
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id.isupper():
                    seg = ast.get_source_segment(source_code, node)
                    if seg:
                        lines.append(f"  {seg.splitlines()[0][:140]}")
                        found += 1
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id.isupper():
            seg = ast.get_source_segment(source_code, node)
            if seg:
                lines.append(f"  {seg.splitlines()[0][:140]}")
                found += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                sig = _format_def_header(node)
                lines.append(f"  {sig}")
                found += 1
        elif isinstance(node, ast.ClassDef):
            if not node.name.startswith("_"):
                bases = [ast.unparse(b) for b in node.bases]
                base_str = f"({', '.join(bases)})" if bases else ""
                lines.append(f"  class {node.name}{base_str}:")
                found += 1
                for item in node.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        seg = ast.get_source_segment(source_code, item)
                        if seg:
                            lines.append(f"    {seg.splitlines()[0][:120]}")
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if not item.name.startswith("_") or item.name == "__init__":
                            lines.append(f"    {_format_def_header(item)}")
    return "\n".join(lines) if found > 0 else None


def _format_def_header(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = ast.unparse(node.args)
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({args}){ret}"
