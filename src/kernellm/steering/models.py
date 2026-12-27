"""Data models, token extractors, and metadata parsers for mid-run L1 steering."""

from __future__ import annotations

import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..entities import extract_entities

DEFAULT_STEERING_THRESHOLD = 0.48
DEFAULT_MAX_STEERING_TOKENS = 1_200
MAX_INJECT_ITEMS_PER_STEP = 3
MAX_SINGLE_ITEM_CHARS = 900

HUMAN_STEER_SOURCES = frozenset({"user", "owner", "human", "ui", "cli-steer"})
BRAIN_CONTROL_SOURCES = frozenset(
    {"user", "owner", "human", "ui", "cli-steer", "brain", "central-brain", "swarm-arbiter"}
)

STEERING_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has", "had",
        "what", "when", "where", "which", "who", "how", "did", "does", "can", "could", "would", "should",
        "about", "into", "your", "you", "our", "their", "they", "them", "been", "being", "will", "shall",
        "not", "but", "all", "any", "some", "more", "most", "very", "just", "only", "also", "then", "than",
        "here", "there", "now", "use", "using", "used", "make", "made", "need", "needs", "want", "must",
        "please", "ensure", "always", "never", "keep", "don", "dont", "cant", "wont", "its", "it",
        "fix", "bug", "bugs", "code", "file", "files", "change", "changes", "update", "updated", "check",
        "test", "tests", "run", "runs", "running", "core", "cores", "agent", "task", "work", "step",
        "decision", "correction", "rejection", "rule", "rules", "note", "notes", "important", "urgent",
        "critical", "steer", "steering", "global", "local", "subsystem", "system", "issue", "issues",
        "error", "errors", "problem", "audit", "review", "clean", "add", "remove", "new", "old", "current",
        "data", "state", "value", "values", "item", "items", "list", "info", "status", "result", "results",
        "return", "returns", "call", "calls", "line", "lines", "path", "paths", "read", "write", "edit",
        "read_file", "write_file", "edit_file", "run_command", "view_file", "call_mcp_tool", "update_steps",
        "grep_search", "find_by_name", "list_dir", "list_resources", "read_resource", "manage_task",
        "invoke_subagent", "send_message", "commandline", "startline", "endline", "waitmsbeforeasync",
        "toolsummary", "servername", "toolname", "arguments", "target", "replacement", "overwrite",
    }
)

GENERIC_BASENAMES = frozenset(
    {
        "__init__.py",
        "main.py",
        "cli.py",
        "utils.py",
        "helpers.py",
        "config.py",
        "models.py",
        "types.py",
        "constants.py",
        "readme.md",
        "index.ts",
        "index.tsx",
        "index.js",
        "package.json",
        "pyproject.toml",
    }
)

NON_WORKSTREAM_TAGS = frozenset(
    {
        "all", "define", "include", "pragma", "ifdef", "ifndef", "endif", "else", "elif", "undef",
        "region", "endregion", "todo", "fixme", "note", "hack", "xxx", "utf8", "utf-8", "http",
        "https", "p0", "p1", "p2", "l1", "l2", "id", "pr", "mr", "ok", "no",
    }
)

_STEER_HEADER_RE = re.compile(r"^\[steer:(?P<source>[^|\]]+)(?P<meta>[^\]]*)\]\s*", flags=re.IGNORECASE)
_CORE_HEADER_RE = re.compile(r"^\[(?:core|coherence|supersede):(?P<core>[A-Za-z0-9_.-]+)\b", flags=re.IGNORECASE)
_FILE_EXT_RE = re.compile(
    r"(?:^|[\s`\"'(,])((?:[./~]?[\w.-]+/)*[\w.-]+\.(?:py|swift|ts|tsx|js|jsx|json|yaml|yml|md|toml|sql|sh|rs|go|c|h|cpp|hpp|html|css))\b"
)
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")


def normalize_path(raw: str) -> str:
    cleaned = raw.strip("`'\"(),;:[]").replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def extract_file_paths(text: str, limit: int = 24) -> list[str]:
    """Extract normalized file paths (e.g. `src/kernellm/runtime.py`, `api/router.ts`)."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _FILE_EXT_RE.finditer(text):
        norm = normalize_path(m.group(1))
        if not norm or len(norm) > 160:
            continue
        low = norm.lower()
        if low not in seen:
            seen.add(low)
            out.append(norm)
            if len(out) >= limit:
                break
    return out


def extract_domain_keywords(text: str, limit: int = 40) -> list[str]:
    """Extract high-signal technical/domain keywords (splitting camelCase & snake_case)."""
    seen: set[str] = set()
    out: list[str] = []

    def _add(tok: str) -> None:
        low = tok.lower().strip("._-/")
        if not low or low in STEERING_STOPWORDS:
            return
        if len(low) < 3 and not (len(low) == 2 and (any(c.isdigit() for c in low) or tok.isupper())):
            return
        if low not in seen:
            seen.add(low)
            out.append(low)

    for raw in re.findall(r"[A-Za-z0-9_.-]{2,64}", text, flags=re.UNICODE):
        raw_low = raw.lower().strip("._-/")
        if raw_low in STEERING_STOPWORDS or raw.lower() in GENERIC_BASENAMES:
            continue
        if "/" not in raw and not raw.isdigit():
            _add(raw)
        for part in re.split(r"[._-]+", raw):
            if not part or part.isdigit():
                continue
            _add(part)
            for sub in _CAMEL_SPLIT_RE.findall(part):
                if not sub.isdigit():
                    _add(sub)
        if len(out) >= limit:
            break
    return out[:limit]


def extract_focus_symbols(text: str, limit: int = 24) -> list[str]:
    """Extract high-signal code identifiers (CamelCase, snake_case, evt_N, backticks, entities)."""
    seen: set[str] = set()
    out: list[str] = []
    generic_dunders = frozenset({"__init__", "__main__", "__all__", "__file__", "__name__", "__dict__"})

    def _add(val: str) -> None:
        s = val.strip("`'\"(),;:[]")
        if not s or len(s) < 3 or len(s) > 80:
            return
        low = s.lower()
        if low in STEERING_STOPWORDS or low in GENERIC_BASENAMES or low in generic_dunders:
            return
        if "/" in s and Path(s).name.lower() in GENERIC_BASENAMES:
            return
        if low not in seen:
            seen.add(low)
            out.append(s)

    for ent in extract_entities(text, limit=limit):
        _add(ent)
    for m in re.finditer(r"\b[A-Za-z_][A-Za-z0-9]*_[A-Za-z0-9_]+\b", text):
        _add(m.group(0))
    for m in re.finditer(r"\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b", text):
        _add(m.group(0))
    return out[:limit]


@dataclass
class ActiveRunProfile:
    """Live focus profile of one active running core/run registered with the steering registry."""

    run_id: int
    core_name: str
    prompt: str
    workstream: str | None = None
    wave_id: str | None = None
    pid: int = 0
    entities: list[str] = field(default_factory=list)
    file_paths: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    loaded_l1_event_ids: list[int] = field(default_factory=list)
    cursor_event_id: int = 0
    pending_event_ids: list[int] = field(default_factory=list)
    delivered_event_ids: list[int] = field(default_factory=list)
    evaluated_event_ids: list[int] = field(default_factory=list)
    injected_tokens: int = 0
    max_steering_tokens: int = DEFAULT_MAX_STEERING_TOKENS
    steering_count: int = 0
    filtered_count: int = 0
    status: str = "RUNNING"
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @classmethod
    def from_run(
        cls,
        *,
        run_id: int,
        core_name: str,
        prompt: str,
        cursor_event_id: int,
        loaded_l1_event_ids: list[int] | None = None,
        workstream: str | None = None,
        wave_id: str | None = None,
        pid: int | None = None,
        max_steering_tokens: int = DEFAULT_MAX_STEERING_TOKENS,
    ) -> ActiveRunProfile:
        ws = (workstream or "").strip().lstrip("#").lower() or None
        if ws == "all":
            ws = None
        return cls(
            run_id=run_id,
            core_name=core_name.strip() or "central",
            prompt=prompt[:1200],
            workstream=ws,
            wave_id=wave_id,
            pid=int(pid) if pid is not None else os.getpid(),
            entities=extract_focus_symbols(prompt),
            file_paths=extract_file_paths(prompt),
            keywords=extract_domain_keywords(prompt),
            loaded_l1_event_ids=sorted(set(loaded_l1_event_ids or [])),
            cursor_event_id=max(0, int(cursor_event_id)),
            max_steering_tokens=max(200, int(max_steering_tokens)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActiveRunProfile:
        return cls(
            run_id=int(data.get("run_id", 0)),
            core_name=str(data.get("core_name") or "central"),
            prompt=str(data.get("prompt") or ""),
            workstream=data.get("workstream"),
            wave_id=data.get("wave_id"),
            pid=int(data.get("pid") or 0),
            entities=list(data.get("entities") or []),
            file_paths=list(data.get("file_paths") or []),
            keywords=list(data.get("keywords") or []),
            loaded_l1_event_ids=[int(x) for x in (data.get("loaded_l1_event_ids") or [])],
            cursor_event_id=int(data.get("cursor_event_id") or 0),
            pending_event_ids=[int(x) for x in (data.get("pending_event_ids") or [])],
            delivered_event_ids=[int(x) for x in (data.get("delivered_event_ids") or [])],
            evaluated_event_ids=[int(x) for x in (data.get("evaluated_event_ids") or [])],
            injected_tokens=int(data.get("injected_tokens") or 0),
            max_steering_tokens=int(data.get("max_steering_tokens") or DEFAULT_MAX_STEERING_TOKENS),
            steering_count=int(data.get("steering_count") or 0),
            filtered_count=int(data.get("filtered_count") or 0),
            status=str(data.get("status") or "RUNNING"),
            started_at=float(data.get("started_at") or time.time()),
            updated_at=float(data.get("updated_at") or time.time()),
        )


@dataclass
class SteeringCandidate:
    """Candidate shared-brain event evaluated by the Selective Relevance Gate."""

    event_id: int
    source_run_id: int
    content: str
    epistemic_kind: str = "DECISION"
    scope: str = "global"
    authority: str = "WORLD_VERIFIED"
    source_core: str = ""
    target_core: str | None = None
    target_run_id: int | None = None
    workstream: str | None = None
    priority: str = "normal"
    force_broadcast: bool = False
    entities: list[str] = field(default_factory=list)
    token_count: int = 0
    created_at: float = field(default_factory=time.time)
    supersedes_ids: list[int] = field(default_factory=list)
    contradicts_ids: list[int] = field(default_factory=list)
    related_edge_ids: list[int] = field(default_factory=list)
    event_kind: str = ""
    tool_name: str = ""


@dataclass
class SteeringVerdict:
    """Auditable gate decision (INJECT or FILTER) for one candidate against one run."""

    event_id: int
    source_run_id: int
    target_run_id: int
    target_core: str
    decision: str
    score: float
    threshold: float
    priority: str
    epistemic_kind: str
    scope: str
    matched_signals: list[str] = field(default_factory=list)
    filter_reason: str | None = None
    preview: str = ""
    content: str = ""
    token_count: int = 0
    delivery_channel: str = "pre_invocation_hook"
    evaluated_at: float = field(default_factory=time.time)
    authority: str = ""
    source_core: str = ""
    event_kind: str = ""
    tool_name: str = ""

    def to_dict(self, *, include_content: bool = False) -> dict[str, Any]:
        d = {
            "event_id": self.event_id,
            "handle": f"evt_{self.event_id}",
            "source_run_id": self.source_run_id,
            "target_run_id": self.target_run_id,
            "target_core": self.target_core,
            "decision": self.decision,
            "score": round(self.score, 3),
            "threshold": round(self.threshold, 3),
            "priority": self.priority,
            "epistemic_kind": self.epistemic_kind,
            "scope": self.scope,
            "matched_signals": self.matched_signals,
            "filter_reason": self.filter_reason,
            "preview": self.preview,
            "token_count": self.token_count,
            "delivery_channel": self.delivery_channel,
            "evaluated_at": round(self.evaluated_at, 3),
        }
        if include_content:
            d["content"] = self.content
        return d


def parse_steering_metadata(content: str) -> dict[str, Any]:
    """Parse structured `[steer:...]` or `[core:...]` tags from verbatim Disk event content."""
    meta: dict[str, Any] = {
        "source_core": "",
        "target_core": None,
        "target_run_id": None,
        "priority": "normal",
        "workstream": None,
        "force_broadcast": False,
        "is_explicit_steer": False,
        "body": content,
    }
    m_steer = _STEER_HEADER_RE.match(content)
    if m_steer:
        meta["is_explicit_steer"] = True
        meta["source_core"] = m_steer.group("source").strip()
        meta["body"] = content[m_steer.end() :].strip()
        for part in (m_steer.group("meta") or "").split("|"):
            part = part.strip()
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            k, v = k.strip().lower(), v.strip()
            if k == "target":
                if v.startswith("core:"):
                    tc = v[5:].strip()
                    if tc and tc.lower() != "auto":
                        meta["target_core"] = tc
                elif v.startswith("run:") and v[4:].strip().isdigit():
                    meta["target_run_id"] = int(v[4:].strip())
                elif v.lower() == "broadcast":
                    meta["force_broadcast"] = True
            elif k == "priority" and v.lower() in {"normal", "high", "critical"}:
                meta["priority"] = v.lower()
            elif k in {"ws", "workstream"}:
                ws = v.lstrip("#").lower()
                if ws and ws != "all":
                    meta["workstream"] = ws
            elif k == "broadcast" and v.lower() in {"1", "true", "yes"}:
                meta["force_broadcast"] = True
        return meta

    m_core = _CORE_HEADER_RE.match(content)
    if m_core:
        meta["source_core"] = m_core.group("core").strip()
        first_nl = content.find("\n")
        if first_nl != -1:
            meta["body"] = content[first_nl + 1 :].strip()
    m_ws = re.search(r"(?:^|\s)#([A-Za-z][A-Za-z0-9_-]{1,24})\b", content[:220])
    if m_ws:
        ws = m_ws.group(1).lower()
        if ws not in NON_WORKSTREAM_TAGS:
            meta["workstream"] = ws
    return meta


def format_steering_content(
    statement: str,
    *,
    source: str = "user",
    target_core: str | None = None,
    target_run_id: int | None = None,
    priority: str = "high",
    workstream: str | None = None,
    force_broadcast: bool = False,
) -> str:
    """Format a verbatim steering directive with deterministic parseable metadata header."""
    src = re.sub(r"[^A-Za-z0-9_.-]+", "-", source.strip() or "user")[:32]
    prio = priority.lower() if priority.lower() in {"normal", "high", "critical"} else "high"
    parts = [f"steer:{src}", f"priority={prio}"]
    if force_broadcast:
        parts.extend(["target=broadcast", "broadcast=true"])
    elif target_run_id is not None and target_run_id > 0:
        parts.append(f"target=run:{target_run_id}")
    elif target_core and target_core.strip().lower() not in {"", "auto", "all"}:
        clean_tc = re.sub(r"[^A-Za-z0-9_.-]+", "-", target_core.strip())[:40]
        parts.append(f"target=core:{clean_tc}")
    else:
        parts.append("target=auto")
    ws = (workstream or "").strip().lstrip("#").lower()
    if ws and ws != "all":
        parts.append(f"ws={ws}")
    return f"[{' | '.join(parts)}]\n{statement.strip()}"
