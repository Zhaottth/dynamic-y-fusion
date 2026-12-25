"""在全部模型独立停止后，复核选模、重载权重、评估测试集并汇总配对结果。"""
import json
import math
import statistics as stats
import sys
from pathlib import Path

import torch

import compare_sequence as seq
from budget_model import build, restore, weight_bytes
from summarize_time import read


def verify(trace, meta):
    phase = 0
    quiet = 0
    ref_a, ref_l = -math.inf, math.inf
    total = meta["windows"][1]*meta["config"]["length"]
    assert trace and trace[-1]["action"] == "stop"
    for i, row in enumerate(trace):
        assert i+1 == int(row["epoch"]) <= meta["limit"]
        assert float(row["lr"]) == meta["rates"][phase]
        a, l = float(row["val_accuracy"]), float(row["val_loss"])
        assert math.isclose(a, 100*int(row["val_hits"])/total)
        assert math.isfinite(l)
        acc_better = a >= ref_a + meta["step_pp"]
        loss_better = l <= ref_l - meta["step_loss"]
        ref_a = a if acc_better else ref_a
        ref_l = l if loss_better else ref_l
        quiet = 0 if acc_better or loss_better else quiet+1
        expected = "continue"
        if quiet == meta["patience"][phase]:
            phase += 1
            quiet = 0
            expected = "stop" if phase == len(meta["rates"]) else "reduce"
        assert row["action"] == expected
        if expected == "stop":
            assert i+1 == len(trace)
    best = max(trace, key=lambda r: (int(r["val_hits"]), -float(r["val_loss"])))
    least = min(trace, key=lambda r: float(r["val_loss"]))
    assert best["epoch"] == trace[-1]["best_acc_epoch"]
    assert least["epoch"] == trace[-1]["best_loss_epoch"]
    return {"acc": best, "loss": least}


def score(folder, meta, *, factory=build):
    assert seq.DIGEST == meta["sha256"]
    checked = []
    for arch in meta["archs"]:
        for seed in meta["seeds"]:
            for variant in meta["variants"]:
                stem = f"{arch}_{variant}_{seed}"
                trace = read(folder / f"{stem}.csv")
                for pick, row in verify(trace, meta).items():
                    path = folder / f"{stem}_{pick}.f32"
                    size = meta.get("bytes_by_variant",{}).get(variant,meta["bytes"][arch])
                    assert path.stat().st_size == size
                    checked.append((arch, seed, variant, pick, trace, row, path))
    _, valid, test = seq.corpus("cuda")[0]
    total = len(test)*meta["config"]["length"]
    results = []
    for arch, seed, variant, pick, trace, row, path in checked:
        net = restore(factory(arch, variant, meta["config"], 0), path).cuda()
        loss, hits = seq.evaluate(net, valid, True)
        assert hits == int(row["val_hits"]) and abs(loss-float(row["val_loss"])) < 1e-5, path
        test_loss, test_hits = seq.evaluate(net, test, True)
        results.append(dict(arch=arch, seed=seed, variant=variant, selection=pick,
                            weight_bytes=weight_bytes(net), stop_epoch=len(trace), best_epoch=row["epoch"],
                            seconds=float(trace[-1]["elapsed"]), val_accuracy=row["val_accuracy"],
                            val_loss=loss, hits=test_hits, total=total, accuracy=100*test_hits/total,
                            test_loss=test_loss, ppl=math.exp(test_loss), file=path.name))
    seq.write_csv(folder/"scores.csv", results)
    return results


def summarize(folder, meta, scores):
    idx = {(r["arch"],r["seed"],r["variant"],r["selection"]):r for r in scores}
    summary = []
    for arch in meta["archs"]:
        for pick in ("acc", "loss"):
            a, b = ([idx[arch,s,v,pick] for s in meta["seeds"]] for v in meta["variants"])
            assert all(p["weight_bytes"] == c["weight_bytes"] for p,c in zip(a,b))
            delta = [100*(c["hits"]-p["hits"])/p["total"] for p,c in zip(a,b)]
            result = dict(arch=arch, selection=pick, bytes=meta["bytes"][arch],
                          diff_pp=stats.mean(delta), paired_sd=stats.stdev(delta),
                          wins=sum(x>0 for x in delta), ties=delta.count(0),
                          by_seed_pp=" / ".join(f"{x:+.4f}" for x in delta))
            for name, group in (("plain",a),("compact",b)):
                for col in ("accuracy","ppl","test_loss","seconds","best_epoch","stop_epoch"):
                    result[f"{name}_{col}"] = stats.mean(float(r[col]) for r in group)
            print(result)
            summary.append(result)
    seq.write_csv(folder/"summary.csv", summary)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else max((seq.ROOT / "results").glob("converge_*"))
    meta = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    summarize(folder, meta, score(folder, meta))
