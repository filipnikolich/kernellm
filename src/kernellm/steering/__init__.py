"""Selective Relevance-Gated Mid-Run L1 Steering Engine for KerneLLM."""

from __future__ import annotations

from ..store.schema import is_pid_alive as _is_pid_alive  # noqa: F401
from .gate import SelectiveRelevanceGate, render_steering_injection_block
from .hooks import ensure_workspace_hooks_config, handle_agy_hook_steer
from .models import (
    DEFAULT_MAX_STEERING_TOKENS,
    DEFAULT_STEERING_THRESHOLD,
    ActiveRunProfile,
    SteeringCandidate,
    SteeringVerdict,
    extract_domain_keywords,
    extract_file_paths,
    extract_focus_symbols,
    format_steering_content,
    parse_steering_metadata,
)
from .models import HUMAN_STEER_SOURCES as _HUMAN_STEER_SOURCES  # noqa: F401
from .models import normalize_path as _normalize_path  # noqa: F401
from .pipeline import (
    fetch_steering_candidates,
    poll_and_gate_for_run,
    publish_steering_directive,
    simulate_steering_against_active,
)
from .registry import (
    append_steering_verdicts,
    get_active_run_profile,
    get_steering_log_totals,
    list_active_runs,
    load_steering_log,
    read_steering_log_since,
    register_active_run,
    steering_log_path,
    steering_registry_path,
    unregister_active_run,
    update_active_run_focus,
)
from .registry import locked_registry as _locked_registry  # noqa: F401

__all__ = [
    "DEFAULT_MAX_STEERING_TOKENS",
    "DEFAULT_STEERING_THRESHOLD",
    "ActiveRunProfile",
    "SelectiveRelevanceGate",
    "SteeringCandidate",
    "SteeringVerdict",
    "append_steering_verdicts",
    "ensure_workspace_hooks_config",
    "extract_domain_keywords",
    "extract_file_paths",
    "extract_focus_symbols",
    "fetch_steering_candidates",
    "format_steering_content",
    "get_active_run_profile",
    "get_steering_log_totals",
    "handle_agy_hook_steer",
    "list_active_runs",
    "load_steering_log",
    "parse_steering_metadata",
    "poll_and_gate_for_run",
    "publish_steering_directive",
    "read_steering_log_since",
    "register_active_run",
    "render_steering_injection_block",
    "simulate_steering_against_active",
    "steering_log_path",
    "steering_registry_path",
    "unregister_active_run",
    "update_active_run_focus",
]
