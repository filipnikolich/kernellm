"""Lifecycle hook integration (`PreInvocation` and `Stop`) for external CLI harnesses."""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

from ..models import EventKind
from ..store import KernelStore
from .gate import render_steering_injection_block
from .models import HUMAN_STEER_SOURCES, SteeringVerdict
from .pipeline import poll_and_gate_for_run

_UNSAFE_HIDDEN_ENV_CHARS = frozenset(
    {"*", "?", "[", "{", "}", "$", "'", '"', "`", ";", "|", "&", "<", ">", "(", ")", "!", "~", ":", "\n", "\r", "\t"}
)


def ensure_workspace_hooks_config(workspace: Path, db_path: Path) -> Path:
    """Wire KerneLLM's selective mid-run steering hook into `<workspace>/.agents/hooks.json`."""
    agents_dir = workspace / ".agents"
    if agents_dir.is_symlink():
        raise PermissionError(f"Refusing to follow symlinked .agents directory: {agents_dir}")
    agents_dir.mkdir(parents=True, exist_ok=True)
    hooks_path = agents_dir / "hooks.json"
    if hooks_path.is_symlink():
        raise PermissionError(f"Refusing to follow symlinked hooks.json: {hooks_path}")

    data: dict[str, Any] = {}
    existing_mode: int | None = None
    if hooks_path.is_file():
        existing_mode = hooks_path.stat().st_mode & 0o777
        try:
            loaded = json.loads(hooks_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Refusing to overwrite malformed hooks.json ({hooks_path}): {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"Refusing to overwrite non-object hooks.json ({hooks_path}).")
        data = loaded

    py_bin = shlex.quote(sys.executable)
    db_str = shlex.quote(str(db_path.resolve()))
    pre_cmd = f"{py_bin} -P -m kernellm.cli hook-steer --event pre_invocation --db {db_str}"
    stop_cmd = f"{py_bin} -P -m kernellm.cli hook-steer --event stop --db {db_str}"

    existing_section = data.get("kernellm-steering")
    prev_enabled = (
        existing_section.get("enabled")
        if isinstance(existing_section, dict) and isinstance(existing_section.get("enabled"), bool)
        else True
    )

    data["kernellm-steering"] = {
        "enabled": prev_enabled,
        "PreInvocation": [{"type": "command", "command": pre_cmd, "timeout": 5}],
        "Stop": [{"type": "command", "command": stop_cmd, "timeout": 5}],
    }
    rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if hooks_path.is_file():
        try:
            if hooks_path.read_text(encoding="utf-8") == rendered:
                return hooks_path
        except OSError:
            pass

    fd, tmp_name = tempfile.mkstemp(dir=str(agents_dir), prefix=".hooks.", suffix=".tmp")
    try:
        os.chmod(tmp_name, existing_mode if existing_mode is not None else 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, hooks_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return hooks_path


def _parse_hidden_path_prefixes(raw_hidden: str, db_resolved: str | Path) -> tuple[str, ...] | None:
    """Parse `KERNELLM_HIDDEN_PATHS` into normalized prefixes; returns None to fail closed."""
    db_parent = db_resolved.parent.resolve() if isinstance(db_resolved, Path) else None
    rel_roots: list[Path] = []
    if db_parent is not None:
        rel_roots.append(db_parent)
        if db_parent.name.startswith(".") and db_parent.parent != db_parent:
            rel_roots.append(db_parent.parent)
    try:
        cwd_p = Path.cwd().resolve()
        if cwd_p not in rel_roots:
            rel_roots.append(cwd_p)
    except OSError:
        pass

    prefs_acc: list[str] = []
    for x in raw_hidden.split(","):
        s = x.strip().replace("\\", "/")
        if not s:
            continue
        if any(c in s for c in _UNSAFE_HIDDEN_ENV_CHARS):
            return None
        p = posixpath.normpath(s).strip("/").lower()
        if not p or p in {".", ".."} or p.startswith("../"):
            return None
        if Path(s).is_absolute():
            try:
                resolved_s = Path(s).resolve()
            except (OSError, RuntimeError, ValueError):
                return None
            relativized = False
            for root_p in rel_roots:
                if root_p == resolved_s or root_p.is_relative_to(resolved_s):
                    return None
                try:
                    rel = resolved_s.relative_to(root_p).as_posix().strip("/").lower()
                    if not rel or rel == ".":
                        return None
                    prefs_acc.append(rel)
                    relativized = True
                except ValueError:
                    pass
            if not relativized and len(p.rsplit("/", 1)[-1]) < 5:
                return None
        prefs_acc.append(p)
    return tuple(dict.fromkeys(prefs_acc)) if prefs_acc else None


def handle_agy_hook_steer(
    *,
    event_type: str,
    hook_input: dict[str, Any],
    db_path: str | Path,
    run_id: int | None = None,
) -> dict[str, Any]:
    """Execute one `PreInvocation` or `Stop` lifecycle hook invocation and return protojson dict."""
    blank_env = os.environ.get("KERNELLM_BLANK_CONTEXT", "").strip().lower()
    if blank_env and blank_env not in {"0", "false", "no", "off"}:
        return {}
    rid = run_id
    if rid is None:
        env_rid = os.environ.get("KERNELLM_RUN_ID", "").strip()
        if env_rid.isascii() and env_rid.isdigit():
            rid = int(env_rid)
    if not rid or rid <= 0:
        return {}

    evt = event_type.strip().lower()
    if evt == "pre_invocation":
        try:
            if int(hook_input.get("invocationNum", 1)) <= 0:
                return {}
        except (TypeError, ValueError, OverflowError):
            pass
    elif evt == "stop":
        if bool(hook_input.get("continuationActive", False)):
            return {}
        if str(hook_input.get("terminationReason") or "NO_TOOL_CALL") != "NO_TOOL_CALL":
            return {}
    else:
        return {}

    db_resolved = Path(db_path).expanduser().resolve() if str(db_path) != ":memory:" else db_path
    if isinstance(db_resolved, Path) and not db_resolved.is_file():
        return {}

    verdict_filter = None
    raw_hidden = os.environ.get("KERNELLM_HIDDEN_PATHS", "").strip()
    if raw_hidden:
        hidden_prefs = _parse_hidden_path_prefixes(raw_hidden, db_resolved)
        if hidden_prefs is None:
            return {}

        def _allow_hidden_verdict(v: SteeringVerdict) -> bool:
            if v.authority != "USER_EXPLICIT":
                return False
            is_user_msg = v.event_kind == EventKind.USER_MESSAGE.value
            is_human_steer = v.tool_name == "steer" and v.source_core.lower() in HUMAN_STEER_SOURCES
            if not (is_user_msg or is_human_steer):
                return False
            raw_txt = f"{v.content or ''}\n{v.preview or ''}"
            norm_txt = re.sub(r"/(?:\./)+", "/", re.sub(r"/+", "/", raw_txt.replace("\\", "/").lower()))
            for hp in hidden_prefs:
                dotted = hp.replace("/", ".")
                base = hp.rsplit("/", 1)[-1]
                if hp in norm_txt or dotted in norm_txt:
                    return False
                if len(base) >= 5 and re.search(rf"(?<![a-z0-9_]){re.escape(base)}(?![a-z0-9_])", norm_txt):
                    return False
            return True

        verdict_filter = _allow_hidden_verdict

    try:
        with KernelStore(db_resolved, read_only=True) as store:
            store.conn.execute("PRAGMA busy_timeout = 3000")
            injected, _filtered = poll_and_gate_for_run(
                store,
                db_resolved,
                rid,
                delivery_channel="stop_hook" if evt == "stop" else "pre_invocation_hook",
                high_priority_only=(evt == "stop"),
                commit_delivery=True,
                verdict_filter=verdict_filter,
            )
    except Exception:  # noqa: BLE001
        return {}

    if not injected:
        return {}

    steering_text = render_steering_injection_block(injected)
    if evt == "stop":
        return {"decision": "continue", "reason": steering_text}
    return {
        "injectSteps": [{"systemMessage": {"systemMessage": steering_text}}],
        "terminationBehavior": "",
    }
