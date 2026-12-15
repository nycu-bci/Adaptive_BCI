"""
Per-session record of the settings a session ran with: sub{S}/ses{N}/run_config.json.

Holds the command-line options, the loaded config.json, the git commit (and whether tracked files had uncommitted
changes), the start time, the first run number and the A/B start checkpoints.
A restart with the same options, config and commit overwrites the file. If any of those changed, the old file is kept
as run_config_<its start time>.json and the changed keys are returned so the caller can warn.
"""
import json
import os
import subprocess
from datetime import datetime

FILENAME = "run_config.json"
COMPARED = ("args", "config", "git")


def git_info(repo_dir):
    """-> {"commit": sha or None, "dirty": bool or None}; never raises (git missing, not a repo, timeout)."""
    try:
        commit = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=5, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=5, check=True).stdout
        return {"commit": commit or None, "dirty": bool(status.strip())}
    except Exception:
        return {"commit": None, "dirty": None}


def build_record(args, config_dict, config_path, git, first_run, checkpoints, started=None):
    return {
        "started": (started or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"),
        "first_run": first_run,
        "args": dict(args),
        "checkpoints": dict(checkpoints),
        "git": dict(git),
        "config_file": config_path,
        "config": config_dict,
    }


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def changed_keys(old, new):
    """Dotted keys under args / config / git whose values differ between two records."""
    a = _flatten({k: old.get(k, {}) for k in COMPARED})
    b = _flatten({k: new.get(k, {}) for k in COMPARED})
    return sorted(k for k in a.keys() | b.keys() if a.get(k, "<missing>") != b.get(k, "<missing>"))


def write_run_config(session_dir, record):
    """Write record to session_dir/run_config.json. -> (path, changed keys, archived path or None)."""
    path = os.path.join(session_dir, FILENAME)
    changed, archived = [], None
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                old = json.load(f)
        except (OSError, ValueError):
            old = {}
        changed = changed_keys(old, record) if old else ["<unreadable run_config.json>"]
        if changed:
            stamp = str(old.get("started", "")).replace("-", "").replace(":", "").replace(" ", "_") or "unknown"
            archived = os.path.join(session_dir, f"run_config_{stamp}.json")
            n = 1
            while os.path.exists(archived):
                n += 1
                archived = os.path.join(session_dir, f"run_config_{stamp}_{n}.json")
            os.replace(path, archived)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    return path, changed, archived
