"""Code-version provenance for formal runs (v6.14).

Formal (non-smoke) runs must call ``require_clean_tree()`` before any computation and store the returned
record in their output JSON. It refuses to run when the git working tree has uncommitted changes to tracked
files, so every formal result maps to one commit SHA. Untracked files (e.g. new result folders) are ignored.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout.strip()


def code_version() -> dict:
    if not (ROOT / ".git").exists():
        # Remote copy synced by rsync from a clean local commit; the sync step exports CSP_CODE_SHA.
        sha = os.environ.get("CSP_CODE_SHA")
        if not sha:
            raise RuntimeError("Not a git checkout and CSP_CODE_SHA unset: sync from a clean local commit first.")
        return {"git_sha": sha, "git_dirty": False, "git_dirty_files": [], "source": "rsync_from_clean_commit"}
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    return {"git_sha": _git("rev-parse", "HEAD"), "git_dirty": bool(dirty), "git_dirty_files": dirty.splitlines()}


def require_clean_tree(formal: bool = True) -> dict:
    """Return the code-version record; raise if ``formal`` and tracked files are modified."""
    v = code_version()
    if formal and v["git_dirty"]:
        raise RuntimeError(
            "Refusing formal run: uncommitted changes to tracked files:\n  "
            + "\n  ".join(v["git_dirty_files"])
            + "\nCommit (and sync the remote checkout) first, or use --smoke."
        )
    return v
