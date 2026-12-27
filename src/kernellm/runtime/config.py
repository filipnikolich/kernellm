"""Configuration and result dataclasses for the unified KerneLLM runtime."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..models import L1Context
from ..steering import DEFAULT_MAX_STEERING_TOKENS, DEFAULT_STEERING_THRESHOLD
from .checkpoint import CheckpointRecord
from .tools import _UNIFIED_SYSTEM_PROMPT

ChatFn = Callable[..., tuple[dict[str, Any], float, int, int]]
ToolHandler = Callable[[dict[str, Any]], str]


@dataclass
class RuntimeConfig:
    """Configuration for the unified KerneLLM runtime."""

    reader_model: str = "openai/gpt-5.6-luna"
    temperature: float | None = 0.0
    max_tokens: int = 1500
    max_steps: int = 32
    l1_budget_tokens: int = 6_000
    top_k_runs: int = 6
    max_adaptive_runs: int = 12
    adaptive_high_prob: float = 0.55
    dense_top_k: int = 40
    fts_top_k: int = 15
    auto_embed: bool = False
    embedding_model: str = "openai/text-embedding-3-small"
    max_working_tokens: int = 24_000
    checkpoint_threshold_ratio: float = 0.75
    keep_recent_messages: int = 4
    max_tool_inline_tokens: int | None = None
    base_instructions: str = _UNIFIED_SYSTEM_PROMPT
    enable_mid_run_steering: bool = True
    steering_threshold: float = DEFAULT_STEERING_THRESHOLD
    steering_max_tokens: int = DEFAULT_MAX_STEERING_TOKENS
    steering_use_decision_model: bool = False
    core_name: str = "central"
    workstream: str | None = None


@dataclass
class UnifiedRunResult:
    run_id: int
    response_text: str
    l1_context: L1Context
    steps_executed: int
    checkpoints: list[CheckpointRecord] = field(default_factory=list)
    linked_tools: list[str] = field(default_factory=list)
    linked_skills: list[str] = field(default_factory=list)
    schedule_mode: str = "SINGLE_CORE"
    recalled_event_ids: list[int] = field(default_factory=list)
    disk_queries: list[str] = field(default_factory=list)
    billed_prompt_tokens: int = 0
    completion_tokens: int = 0
    mmu_input_tokens: int = 0
    reader_cost_usd: float = 0.0
    mmu_cost_usd: float = 0.0
    wall_ms: float = 0.0
    steering_injections: list[dict[str, Any]] = field(default_factory=list)
    steering_filtered_count: int = 0
