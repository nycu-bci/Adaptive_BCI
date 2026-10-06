"""
run_procedure 的規則與切分測試 (不需要 GPU、不跑訓練)。

用法：python python/else/pretraining/test_procedure.py   (或 pytest 這個檔案)
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_procedure as rp
import make_protocol as mp

KEYS = [(k, f"s{k}{i}") for k in range(1, 6) for i in range(3)]          # 15 個驗證位置


def fake(name, accs):
    val = dict(zip(KEYS, accs))
    return dict(tag=name, setting={}, val=val, val_mean=sum(accs) / len(accs),
                test={}, test_mean=0.5, test_trial_mean=0.5, epochs=[1] * 5)


def test_rule_passes():
    inc = fake("inc", [0.60] * 15)
    cand = fake("c", [0.61] * 15)                      # +1.0 點，15/15 贏
    assert rp.compare(cand, inc)[2]


def test_rule_fails_on_gain():
    inc = fake("inc", [0.60] * 15)
    cand = fake("c", [0.604] * 15)                     # +0.4 點 < 0.5
    assert not rp.compare(cand, inc)[2]


def test_rule_fails_on_wins():
    inc = fake("inc", [0.60] * 15)
    cand = fake("c", [0.66] * 9 + [0.59] * 6)          # 平均 +3.2 點但只贏 9/15
    diff, wins, ok = rp.compare(cand, inc)
    assert wins == 9 and diff > 0.005 and not ok


def test_rule_boundary():
    inc = fake("inc", [0.60] * 15)
    cand = fake("c", [0.6075 + 1e-9] * 10 + [0.60] * 5)   # 剛好 10/15，平均 +0.5 點
    assert rp.compare(cand, inc)[2]


def test_decide_keeps_incumbent_when_none_pass():
    inc = fake("inc", [0.60] * 15)
    winner, rows = rp.decide(inc, [fake("a", [0.601] * 15), fake("b", [0.59] * 15)])
    assert winner["tag"] == "inc" and not any(r["passed"] for r in rows)


def test_decide_picks_best_passing():
    inc = fake("inc", [0.60] * 15)
    winner, _ = rp.decide(inc, [fake("a", [0.62] * 15), fake("b", [0.63] * 15), fake("big_but_few", [0.80] * 5 + [0.5] * 10)])
    assert winner["tag"] == "b"


def test_protocol_file_matches_builder():
    proto = json.load(open(os.path.join(rp.EXP, "protocol.json")))
    assert proto["folds"] == mp.build() and proto["seed"] == mp.SEED
    mp.check(proto["folds"])


def test_fold_command():
    proto = json.load(open(os.path.join(rp.EXP, "protocol.json")))
    f = proto["folds"][0]
    cmd = rp.fold_cmd(rp.variant(rp.BASE, dropout=0.7), f, proto["subjects"], "/x")
    s = " ".join(cmd)
    assert f"--val_subjects {','.join(f['val'])}" in s and f"--test_subjects {','.join(f['test'])}" in s
    assert "--patience 15" in s and "--dropout 0.7" in s and "--lr 1e-3" in s and "--batch_size 64" in s
    assert "--dropout" not in " ".join(rp.fold_cmd(rp.BASE, f, proto["subjects"], "/x"))


def test_setting_from_tag_roundtrip():
    for s in [rp.BASE, rp.variant(rp.BASE, model="EEGNetv4", lr="3e-4", bs=128, dropout=0.5, wd="1e-3", stride=50, seed=43)]:
        assert rp.setting_from_tag(rp.tag(s)) == s


def test_regs_per_model():
    assert rp.regs_for("SCCNet")[0] == dict(dropout=0.7) and rp.regs_for("EEGNetv4")[0] == dict(dropout=0.5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
