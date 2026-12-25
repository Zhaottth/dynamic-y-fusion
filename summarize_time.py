"""使用方法：先运行 compare_time.py，再执行 python summarize_time.py。
默认检查 results 下最新的原始对照和同参数量对照。也可加一个或多个结果目录作为参数。
每个结果目录中生成 summary.csv，差值统一为动态双权重减对照，单位为百分点。
"""
import csv
import json
import math
import statistics as stats
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def check(folder):
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    seeds, sizes = meta["seeds"], meta["sizes"]
    batch, epochs = meta["batch"], meta["epochs"]
    base = "affine" if folder.name.startswith("matched_") else "plain"
    budgets = [f"{t}s" for t in meta["seconds"]] + [f"{epochs}epochs"]
    runs = read(folder / "runs.csv")
    indexed = {(int(r["size"]), int(r["seed"]), r["mode"], r["budget"]): r for r in runs}
    # 验证所有模型、样本量、种子和预算组合都恰好出现一次。
    assert len(runs) == len(indexed) == 2 * len(seeds) * len(sizes) * len(budgets)
    summary = []
    for n in sizes:
        per_epoch = math.ceil(n / batch)
        for seed in seeds:
            for model in [base, "dynamic"]:
                trace = read(folder / f"{n}_{seed}_{model}.csv")
                # 从所有验证记录独立找一次最佳模型，检查是否存在超时或使用了未来信息。
                assert float(trace[-1]["seconds"]) >= max(meta["seconds"])
                for budget in budgets:
                    row = indexed[n, seed, model, budget]
                    if budget.endswith("epochs"):
                        valid = [t for t in trace if int(t["step"]) % per_epoch == 0 and
                                 int(t["step"]) <= per_epoch * epochs]
                        assert int(row["steps"]) == per_epoch * epochs
                        assert int(row["samples_seen"]) == n * epochs
                    else:
                        valid = [t for t in trace if float(t["seconds"]) <= float(budget[:-1])]
                    best = min(valid, key=lambda v: float(v["val_loss"]))
                    assert row["steps"] == valid[-1]["step"]
                    assert row["elapsed"] == valid[-1]["seconds"]
                    assert row["samples_seen"] == valid[-1]["samples_seen"]
                    assert row["best_step"] == best["step"] and row["val_loss"] == best["val_loss"]
                    assert row["best_time"] == best["seconds"]
                    assert int(row["total"]) == 2668
                    assert abs(float(row["accuracy_pct"]) - 100*int(row["hits"])/2668) < 1e-9
        for budget in budgets:
            a = [indexed[n, seed, base, budget] for seed in seeds]
            b = [indexed[n, seed, "dynamic", budget] for seed in seeds]
            assert all(x["position"] != y["position"] for x, y in zip(a, b))
            assert abs(sum(x["position"] == "1" for x in a) - len(seeds)/2) <= 0.5

            def avg(group, key):
                return stats.mean(float(x[key]) for x in group)

            # 同一个种子内先相减，再对配对差求平均。不要把同一条训练轨迹的不同时间当成独立重复。
            diffs = [100*(int(y["hits"])-int(x["hits"]))/2668 for x, y in zip(a, b)]
            summary.append(dict(budget=budget, size=n, baseline=base, seeds=len(seeds),
                                base_pct=avg(a, "accuracy_pct"), dual_pct=avg(b, "accuracy_pct"),
                                diff_pp=stats.mean(diffs), paired_sd_pp=stats.stdev(diffs),
                                wins=sum(v>0 for v in diffs), ties=sum(v==0 for v in diffs),
                                base_steps=avg(a, "steps"), dual_steps=avg(b, "steps"),
                                base_seconds=avg(a, "elapsed"), dual_seconds=avg(b, "elapsed"),
                                base_loss=avg(a, "test_loss"), dual_loss=avg(b, "test_loss"),
                                per_seed_diff_pp=" / ".join(f"{v:+.3f}" for v in diffs)))
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(folder.name, "逐条复核通过，共", len(runs), "个读数")
    for row in summary:
        print("{budget:9} {size:5}   {base_pct:6.2f}%  {dual_pct:6.2f}%  {diff_pp:+5.2f} 个百分点  "
              "双权重胜 {wins}/{seeds}  平均更新 {base_steps:.1f}/{dual_steps:.1f}  "
              "用时 {base_seconds:.3f}/{dual_seconds:.3f} 秒".format(**row))


if __name__ == "__main__":
    folders = [Path(p) for p in sys.argv[1:]]
    if not folders:
        for pattern in ("time_*", "matched_*"):
            choices = sorted((ROOT / "results").glob(pattern))
            if choices:
                folders.append(choices[-1])
    if not folders:
        raise SystemExit("请先运行 compare_time.py 生成记录。")
    for folder in folders:
        check(folder)
