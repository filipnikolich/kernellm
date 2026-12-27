"""Shared provenance, git cleanliness, resume validation, neutral prompts, and empty-answer guards."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from kernellm.decisions.openrouter import OpenRouterChatClient

# Single neutral, domain-agnostic memory reader prompt shared across ALL benchmarks and arms.
# Zero benchmark-specific category hints or test-set tuning.
GENERIC_MEMORY_READER_SYSTEM = """You are a helpful assistant answering questions using verbatim records from past conversations and memory search tools.
Your context contains exact VERBATIM turns and deterministic POINTER handles to stored history.
Guidelines:
1. Answer accurately, concisely, and strictly from the provided evidence.
2. Respect chronological timestamps and later updates when facts or preferences change over time.
3. If records conflict or the requested detail is not present in the stored history, state that clearly rather than guessing.
4. If relevant records appear only as [POINTER evt_<id>] or additional context is needed, call `recall_events([id, ...])` or `search_memory_disk(query)` before answering."""

GENERIC_FULLCTX_SYSTEM = """You are a helpful assistant answering questions using the verbatim conversation history provided below.
Guidelines:
1. Answer accurately, concisely, and strictly from the provided evidence.
2. Respect chronological timestamps and later updates when facts or preferences change over time.
3. If records conflict or the requested detail is not present in the conversation history, state that clearly rather than guessing."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def strip_json_suffix(out_prefix: Path) -> Path:
    """Strip a single trailing `.json` if present while preserving dots in version/model names."""
    s = str(out_prefix)
    return Path(s[:-5]) if s.endswith(".json") else out_prefix


def json_path_for_prefix(out_prefix: Path) -> Path:
    """Return `<prefix>.json` safely without `.with_suffix()` clobbering dotted prefixes (e.g. `v0.3.0`)."""
    base = strip_json_suffix(out_prefix)
    return Path(f"{base}.json")


def sha256_files(paths: list[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in paths:
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        out[p.name] = h.hexdigest()
    return out


def ensure_clean_git_tree(*, allow_dirty: bool = False) -> tuple[str, bool]:
    """Return `(full_git_sha, is_dirty)` for this repo.

    Inspects the repository containing this module (independent of cwd) and ignores `results/`
    so recording official outputs and resuming runs do not dirty code provenance, while any
    change to `src/`, `benchmarks/`, `tests/`, `scripts/`, or `pyproject.toml` is still rejected.
    """
    repo_root = str(Path(__file__).resolve().parents[1])
    try:
        sha = subprocess.check_output(["git", "-C", repo_root, "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(
            ["git", "-C", repo_root, "status", "--porcelain", "--", ".", ":(exclude)results"],
            text=True,
        ).strip()
        is_dirty = bool(status)
    except Exception as exc:  # noqa: BLE001
        if not allow_dirty:
            raise RuntimeError(
                "Unable to verify git repository state. Run inside a clean git commit or pass --allow-dirty."
            ) from exc
        return "unknown", True

    if is_dirty and not allow_dirty:
        raise RuntimeError(
            "Refusing to run official benchmark on a dirty git working tree. "
            "Commit all changes first so provenance SHA matches exact executed code "
            "(or pass --allow-dirty for non-official local development runs)."
        )
    return sha, is_dirty


def validate_resume_config(
    existing_cfg: Any,
    current_cfg: dict[str, Any],
    *,
    checked_keys: tuple[str, ...],
    out_path: Path,
) -> None:
    """Refuse to resume an existing output JSON if any critical config or provenance key differs."""
    if not isinstance(existing_cfg, dict):
        raise ValueError(
            f"Refusing to resume {out_path}: existing file lacks a valid 'config' block. "
            "Use a fresh output path."
        )
    if existing_cfg.get("git_dirty") is True and not current_cfg.get("git_dirty"):
        raise ValueError(
            f"Refusing to resume {out_path}: existing file was produced on a dirty git tree "
            "(git_dirty=True) and cannot be resumed into a clean run. Use a fresh output path."
        )
    for k in checked_keys:
        if k not in existing_cfg or existing_cfg[k] != current_cfg.get(k):
            raise ValueError(
                f"Refusing to resume {out_path}: config mismatch on '{k}' "
                f"(existing={existing_cfg.get(k)!r} vs current={current_cfg.get(k)!r}). "
                "Use a fresh output path to avoid mixing incompatible runs."
            )


def chat_final_with_empty_retry(
    chat_client: OpenRouterChatClient,
    *,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | None = None,
    max_empty_retries: int = 2,
) -> tuple[dict[str, Any], float, int, int, str | None, int]:
    """Call `chat_client.chat` and retry up to `max_empty_retries` if a non-tool reply is empty.

    Returns `(msg, total_cost_usd, total_ptok, total_ctok, finish_reason, empty_retries_used)`.
    """
    tot_cost = 0.0
    tot_pt = 0
    tot_ct = 0
    retries_used = 0
    cur_msgs = list(messages)
    cur_max_tokens = max_tokens

    for attempt in range(max_empty_retries + 1):
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": cur_msgs,
            "temperature": temperature,
            "max_tokens": cur_max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        msg, c_usd, pt, ct = chat_client.chat(**kwargs)
        tot_cost += c_usd
        tot_pt += pt
        tot_ct += ct
        finish_reason = msg.get("_finish_reason")
        content = str(msg.get("content") or "").strip()
        tcs = msg.get("tool_calls") or []
        if content or (tcs and tool_choice != "none"):
            return msg, tot_cost, tot_pt, tot_ct, finish_reason, retries_used

        if attempt >= max_empty_retries:
            return msg, tot_cost, tot_pt, tot_ct, finish_reason, retries_used

        retries_used += 1
        # If truncated on thinking/output length, give more headroom on retry; otherwise prompt concisely.
        if finish_reason == "length":
            cur_max_tokens = max(cur_max_tokens * 2, 4096)
        else:
            cur_msgs = [
                *messages,
                {
                    "role": "user",
                    "content": "Your previous response was empty. Provide your concise final answer now based on the evidence above.",
                },
            ]
    return {}, tot_cost, tot_pt, tot_ct, None, retries_used
