# C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_run_config.py
"""
Tests for main.Utils.run_config (sub{S}/ses{N}/run_config.json) and its hook in main_start.record_run_config.
"""
import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from main.Utils import run_config as rc

ARGS = {"live_model": "A", "start_model": "A", "start_from": "base", "subject": "06", "session": "1"}
CFG = {"online_adaptation": {"finetune_gate": "sprt", "sprt_p0": 0.65, "sprt_p1": 0.85}, "game_settings": {"trial_train_interval": 4}}
GIT = {"commit": "abc123", "dirty": False}


def record(args=ARGS, cfg=CFG, git=GIT, first_run=1, ckpt="cA_000.pth", started=datetime(2026, 11, 30, 10, 0, 0)):
    return rc.build_record(args, copy.deepcopy(cfg), "python/config.json", git, first_run,
                           {"A": ckpt, "B": "cB_000.pth"}, started)


def files(d):
    return sorted(f for f in os.listdir(d) if f.startswith("run_config"))


def with_tmp(fn):
    def wrapper():
        d = tempfile.mkdtemp()
        try:
            fn(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    wrapper.__name__ = fn.__name__
    return wrapper


@with_tmp
def test_first_write(d):
    path, changed, archived = rc.write_run_config(d, record())
    assert files(d) == ["run_config.json"] and changed == [] and archived is None
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["args"] == ARGS and saved["config"] == CFG and saved["git"] == GIT
    assert saved["first_run"] == 1 and saved["started"] == "2026-11-30 10:00:00" and saved["checkpoints"]["A"] == "cA_000.pth"


@with_tmp
def test_identical_restart_overwrites(d):
    rc.write_run_config(d, record())
    # start time, first run and checkpoints differ on every restart and are not compared
    path, changed, archived = rc.write_run_config(d, record(first_run=8, ckpt="cA_017.pth", started=datetime(2026, 11, 30, 11, 0, 0)))
    assert files(d) == ["run_config.json"] and changed == [] and archived is None
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["first_run"] == 8 and saved["checkpoints"]["A"] == "cA_017.pth"


@with_tmp
def test_changed_setting_keeps_old_copy(d):
    rc.write_run_config(d, record())
    cfg = copy.deepcopy(CFG)
    cfg["online_adaptation"]["finetune_gate"] = "block"
    path, changed, archived = rc.write_run_config(d, record(cfg=cfg, first_run=5, started=datetime(2026, 11, 30, 11, 0, 0)))
    assert changed == ["config.online_adaptation.finetune_gate"], changed
    assert os.path.basename(archived) == "run_config_20261130_100000.json"
    assert files(d) == ["run_config.json", "run_config_20261130_100000.json"]
    with open(archived, encoding="utf-8") as f:
        assert json.load(f)["config"]["online_adaptation"]["finetune_gate"] == "sprt"
    with open(path, encoding="utf-8") as f:
        new = json.load(f)
    assert new["config"]["online_adaptation"]["finetune_gate"] == "block" and new["first_run"] == 5


@with_tmp
def test_changed_args_git_and_added_key(d):
    rc.write_run_config(d, record())
    cfg = copy.deepcopy(CFG)
    cfg["online_adaptation"]["sprt_beta"] = 0.1
    _, changed, _ = rc.write_run_config(d, record(args=dict(ARGS, live_model="auto"), cfg=cfg,
                                                  git={"commit": "def456", "dirty": True}))
    assert changed == ["args.live_model", "config.online_adaptation.sprt_beta", "git.commit", "git.dirty"], changed


@with_tmp
def test_archive_name_collision(d):
    rc.write_run_config(d, record())
    rc.write_run_config(d, record(args=dict(ARGS, live_model="B")))              # same start time as the first
    rc.write_run_config(d, record(args=dict(ARGS, live_model="auto")))
    assert files(d) == ["run_config.json", "run_config_20261130_100000.json", "run_config_20261130_100000_2.json"], files(d)


@with_tmp
def test_unreadable_existing_file_is_kept(d):
    with open(os.path.join(d, "run_config.json"), "w", encoding="utf-8") as f:
        f.write("{not json")
    _, changed, archived = rc.write_run_config(d, record())
    assert changed == ["<unreadable run_config.json>"] and os.path.basename(archived) == "run_config_unknown.json"
    with open(archived, encoding="utf-8") as f:
        assert f.read() == "{not json"


def test_git_info_real_repo_and_missing():
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    info = rc.git_info(repo)
    assert info["commit"] and len(info["commit"]) == 40 and isinstance(info["dirty"], bool), info
    d = tempfile.mkdtemp()
    try:
        assert rc.git_info(d) == {"commit": None, "dirty": None}
    finally:
        shutil.rmtree(d, ignore_errors=True)
    old_path = os.environ.get("PATH", "")
    os.environ["PATH"] = ""
    try:
        assert rc.git_info(repo) == {"commit": None, "dirty": None}               # git not found
    finally:
        os.environ["PATH"] = old_path


def test_main_start_hook_writes_and_warns():
    import io
    import contextlib
    import main_start
    import main.Utils.config as config
    import main.Utils.global_value as gv

    d = tempfile.mkdtemp()
    saved = (gv.runCount, gv.A_CHECKPOINT, gv.B_CHECKPOINT, config.getSessionDir)
    try:
        gv.runCount, gv.A_CHECKPOINT, gv.B_CHECKPOINT = 0, "cA_000.pth", "cB_000.pth"
        config.getSessionDir = lambda: d
        args = argparse.Namespace(**ARGS)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main_start.record_run_config(args)
        with open(os.path.join(d, "run_config.json"), encoding="utf-8") as f:
            first = json.load(f)
        assert first["args"] == ARGS and first["first_run"] == 1 and first["config"] == config.JSON_CONFIG
        assert "WARNING" not in out.getvalue()

        gv.runCount = 3
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main_start.record_run_config(argparse.Namespace(**dict(ARGS, live_model="auto")))
        assert "run4" in out.getvalue() and "args.live_model" in out.getvalue(), out.getvalue()
        assert len(files(d)) == 2
    finally:
        gv.runCount, gv.A_CHECKPOINT, gv.B_CHECKPOINT, config.getSessionDir = saved
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        t = time.perf_counter()
        try:
            fn()
            print(f"PASS {name} ({time.perf_counter() - t:.1f}s)")
        except Exception as e:
            import traceback
            failed += 1
            print(f"FAIL {name}: {e!r}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
