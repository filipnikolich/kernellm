"""Reproducible provenance and SHA-256 verifier for KerneLLM v0.3.0 benchmark artifacts.

Usage:
    uv run python scripts/verify_results.py

Verifies SHA-256 checksums in `results/SHA256SUMS.txt` (when present) and strictly audits
provenance (`git_commit`, `git_dirty == False`, `complete == True`, `empty_count == 0`,
`failed_count == 0`, actual row count >= `expected_questions`, and paired `.meta.json` for
list-format LongMemEval outputs) for every JSON artifact under `results/`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _verify_checksums(manifest: Path) -> set[str]:
    seen: set[str] = set()
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        rel_clean = rel.strip()
        if rel_clean in seen:
            print(f"[ERROR] Duplicate manifest entry: {rel_clean}", file=sys.stderr)
            sys.exit(1)
        seen.add(rel_clean)
        fp = RESULTS / rel_clean
        if not fp.is_file():
            print(f"[ERROR] Missing artifact listed in manifest: {fp}", file=sys.stderr)
            sys.exit(1)
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        if actual != expected:
            print(f"[ERROR] Checksum mismatch for {rel_clean}: {actual} != {expected}", file=sys.stderr)
            sys.exit(1)
    return seen


def _valid_sha(val: Any) -> bool:
    return isinstance(val, str) and bool(_SHA_RE.match(val))


def _audit_artifact(fp: Path) -> bool:
    """Print summary and return True only if schema, provenance, and completeness checks pass."""
    rel = fp.relative_to(RESULTS)
    data: Any = json.loads(fp.read_text(encoding="utf-8"))
    ok = True

    if isinstance(data, list):
        # LongMemEval / chunk-dense result array: MUST have a paired `.meta.json`
        meta_fp = fp.with_name(f"{fp.stem}.meta.json")
        if not meta_fp.is_file():
            print(f"  [ERROR] {rel}: list-format result JSON is missing paired {meta_fp.name}", file=sys.stderr)
            return False
        meta = json.loads(meta_fp.read_text(encoding="utf-8"))
        exp = int(meta.get("expected_questions") or 0)
        emp = sum(
            1
            for r in data
            if isinstance(r, dict)
            and (
                r.get("empty_error")
                or not str(r.get("hypothesis") if "hypothesis" in r else r.get("raw_output", "")).strip()
            )
        )
        if len(data) < exp or exp <= 0 or emp > 0:
            print(f"  [ERROR] {rel}: rows={len(data)}/{exp}, empty={emp}", file=sys.stderr)
            return False
        return True

    if isinstance(data, dict) and "arms" in data and isinstance(data.get("config"), dict):
        cfg = data["config"]
        sha_full = cfg.get("git_commit")
        dirty = cfg.get("git_dirty")
        if not _valid_sha(sha_full) or dirty is not False:
            print(f"  [ERROR] {rel}: invalid provenance git_commit={sha_full!r}, git_dirty={dirty!r}", file=sys.stderr)
            ok = False
        sha = str(sha_full or "missing")[:10]
        for arm_name, arm_val in data["arms"].items():
            if isinstance(arm_val, dict) and "summary" in arm_val and isinstance(arm_val.get("results"), list):
                s = arm_val["summary"]
                rows = arm_val["results"]
                n = len(rows)
                exp = int(s.get("expected_questions") or 0)
                if rows and "empty_steps" in rows[0]:
                    emp = sum(int(r.get("empty_steps") or 0) for r in rows)
                else:
                    emp = sum(1 for r in rows if r.get("empty_error") or not str(r.get("answer") or "").strip())
                fail = int(s.get("failed_count") or 0)
                comp = bool(s.get("complete"))
                emp_comp = int(s.get("empty_compactions") or 0)
                if not comp or fail > 0 or exp <= 0 or n < exp or emp > 0 or emp_comp > 0:
                    ok = False
                print(
                    f"  {rel} [{arm_name}] sha={sha} dirty={dirty} | "
                    f"N={n}/{exp} complete={comp} empty={emp} failed={fail}"
                )
            elif isinstance(arm_val, dict) and "passed" in arm_val and "total" in arm_val:
                emp_comp = int(arm_val.get("empty_compactions") or 0)
                if emp_comp > 0 or not str(arm_val.get("response_text") or "").strip():
                    ok = False
                print(
                    f"  {rel} [{arm_name}] sha={sha} dirty={dirty} | "
                    f"Exact={arm_val['passed']}/{arm_val['total']} ({arm_val.get('accuracy_pct', 0):.1f}%) "
                    f"empty_compactions={emp_comp}"
                )
            else:
                print(f"  [ERROR] {rel} [{arm_name}]: unrecognized arm schema", file=sys.stderr)
                ok = False
        return ok

    if isinstance(data, dict) and "expected_questions" in data and "git_commit" in data:
        sha_full = data.get("git_commit")
        dirty = data.get("git_dirty")
        comp = bool(data.get("complete"))
        n = int(data.get("completed_questions") or 0)
        exp = int(data.get("expected_questions") or 0)
        emp = int(data.get("empty_count") or 0)
        fail = int(data.get("failed_count") or 0)
        if not _valid_sha(sha_full) or dirty is not False or not comp or fail > 0 or exp <= 0 or n < exp or emp > 0:
            ok = False
        print(
            f"  {rel} [{data.get('mode', 'meta')}] sha={str(sha_full or 'missing')[:10]} dirty={dirty} | "
            f"N={n}/{exp} complete={comp} empty={emp} failed={fail}"
        )
        return ok

    print(f"  [ERROR] {rel}: unrecognized JSON artifact schema", file=sys.stderr)
    return False


def main() -> None:
    if not RESULTS.exists():
        print("[OK] No committed results/ directory yet (clean pre-benchmark code lock).")
        return

    json_files = sorted(RESULTS.rglob("*.json"))
    manifest = RESULTS / "SHA256SUMS.txt"
    if manifest.is_file():
        manifest_entries = _verify_checksums(manifest)
        uncovered = [str(fp.relative_to(RESULTS)) for fp in json_files if str(fp.relative_to(RESULTS)) not in manifest_entries]
        if uncovered:
            print(f"[ERROR] JSON artifacts missing from SHA256SUMS.txt: {uncovered}", file=sys.stderr)
            sys.exit(1)
        print(f"[OK] Verified SHA-256 checksums for {len(manifest_entries)} committed artifact file(s).")

    if not json_files:
        print("[OK] No JSON benchmark artifacts found under results/ yet.")
        return

    all_ok = True
    for fp in json_files:
        if not _audit_artifact(fp):
            all_ok = False
    if not all_ok:
        print("[ERROR] One or more artifacts failed provenance/completeness checks.", file=sys.stderr)
        sys.exit(1)
    print(f"[OK] Audited {len(json_files)} JSON artifact file(s).")


if __name__ == "__main__":
    main()
