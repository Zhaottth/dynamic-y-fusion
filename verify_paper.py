"""Read-only checks for the published experiment. Only --rescore needs PyTorch and the corpus."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parent
HYBRID = ROOT / "results/hybrid_20261225_120328_846425"
SPEED = ROOT / "results/speed_20261225_121620_845466"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, what):
    if not ok:
        raise ValueError(f"Verification failed: {what}")


def near(x, y, what, tol=1e-8):
    require(abs(float(x) - float(y)) <= tol, f"{what} ({x} vs {y})")


def verify():
    meta = load(HYBRID / "config.json")
    prior = HYBRID.parent / meta["prior"]
    seeds = meta["seeds"]
    variants = meta["baselines"] + meta["variants"]
    catalog = load(HYBRID / "models/models.json")["models"]
    records = read(HYBRID / "scores.csv")
    idx = {(r["variant"], int(r["seed"])): r for r in records}
    require(len(records) == len(idx) == 44 and len(catalog) == 11, "model count")
    base = load(prior / "config.json")
    for k in ("batch", "seeds", "windows", "sha256", "size", "rates", "patience", "step_loss", "dropout"):
        require(meta[k] == base[k], k)
    summary = {r["variant"]: r for r in read(HYBRID / "summary.csv")}
    for v in variants:
        rows = [idx[v, seed] for seed in seeds]
        for r in rows:
            path = (prior if v in meta["baselines"] else HYBRID) / r["file"]
            require(path.stat().st_size == meta["size"] == 251681 * 4, path)
            trace = read(path.with_name(path.name.removesuffix("_loss.f32") + ".csv"))
            best = min(trace, key=lambda t: float(t["val_loss"]))
            require(best["epoch"] == r["epoch"] and trace[-1]["action"] == "stop", path.name)
            require(len(trace) == int(r["stopped"]) and int(r["total"]) == 111488, path.name)
            near(best["val_loss"], r["checkpoint_loss"], "best validation loss")
            near(100 * int(r["hits"]) / int(r["total"]), r["accuracy"], "accuracy")
            for prefix in ("", "adjusted_"):
                near(math.exp(float(r[prefix+"loss"])), r[prefix+"ppl"], "perplexity")
        pick = min(rows, key=lambda r: float(r["val_adjusted"]))
        require(catalog[v]["source"] == pick["file"], v)
        require((HYBRID / "models" / catalog[v]["file"]).stat().st_size == meta["size"], v)
        for key in ("accuracy", "ppl", "adjusted_ppl", "seconds", "stopped"):
            near(st.mean(float(r[key]) for r in rows), summary[v][key], v + " " + key)
        print(f"{v:12}  {float(summary[v]['accuracy']):.3f}%  PPL {float(summary[v]['adjusted_ppl']):.3f}")
    pairs = read(HYBRID / "pairs.csv")
    require(len(pairs) == 90, "pair count")
    for r in pairs:
        v, ref = r["variant"], r["reference"]
        for key in ("accuracy", "ppl", "adjusted_ppl"):
            gap = [float(idx[v, s][key]) - float(idx[ref, s][key]) for s in seeds]
            near(st.mean(gap), r[key + "_diff"], v + " - " + ref)
            near(st.stdev(gap), r[key + "_std"], "paired sample SD")
            wins = sum((x > 0 if key == "accuracy" else x < 0) for x in gap)
            require(wins == int(r[key + "_wins"]), "win count")
            if v == "dynamic" and key == "accuracy" and ref in ("lstm", "half", "static", "plain_drop"):
                print(f"dynamic - {ref:10} {st.mean(gap):+.3f} pp, SD {st.stdev(gap):.3f}, {wins}/4")
    gates = [r for r in read(HYBRID / "gates.csv") if r["variant"] == "dynamic"]
    for layer, value in (("1", .7130), ("2", .7128)):
        subset = [r for r in gates if r["layer"] == layer]
        require(len(subset) == 4, "gate count")
        near(st.mean(float(r["lstm_mean"]) for r in subset), value, "gate mean", .00005)
    for k, expected in (("mean_drop_pp", .804), ("half_drop_pp", 7.344)):
        near(st.mean(float(r[k]) for r in gates if r["layer"] == "1"), expected, k, .0005)
    context = read(HYBRID / "context.csv")
    require(len(context) == 84, "prefix tests")
    for r in context:
        require(int(r["total"]) == 55744, "prefix target count")
        near(int(r["hits"]) * 100 / 55744, r["accuracy"], "prefix accuracy")
    timings = read(SPEED / "timings.csv")
    for r in read(SPEED / "summary.csv"):
        parts = [t for t in timings if all(t[k] == r[k] for k in ("model", "batch", "scope"))]
        require(len(parts) == 7, "speed repeats")
        for key in ("graph_us", "eager_us"):
            near(st.median(float(t[key]) for t in parts), r[key], key)
    checks = read(SPEED / "checks.csv")
    require(len(checks) == 10 and all(int(q["positions"]) == 111488 and
            int(q["different"]) == 0 and float(q["max_error"]) == 0 for q in checks), "CUDA graph")
    for line in (ROOT / "paper/weights.sha256").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    print("OK: 44 training records, 11 inference models, paired scores, gates, context and timings.")
    return records, meta, prior


def rescore(records, meta, prior, device):
    import torch
    import compare_sequence as seq
    from budget_model import restore
    from calibrate_ppl import validation, logits, metrics
    from hybrid_y import build_hybrid
    from score_ppl import verify as check_trace
    require(meta["sha256"] == seq.DIGEST, "corpus")
    _, valid, test = seq.corpus(device)[0]
    max_delta = 0.
    for row in records:
        v, seed = row["variant"], int(row["seed"])
        root, family = (prior, "duel") if v in meta["baselines"] else (HYBRID, "hybrid")
        trace = check_trace(root, meta, v, seed, arch=family)
        net = restore(build_hybrid("hybrid", v, meta["config"], 0), root / trace["file"]).to(device).eval()
        val = validation(net, valid)
        data = metrics(*logits(net, test), val["temperature"])
        for rec, keys in ((val, ("val_loss", "temperature")), (data, ("ppl", "adjusted_ppl"))):
            for key in keys:
                delta = abs(rec[key] - float(row[key]))
                max_delta = max(max_delta, delta)
                near(rec[key], row[key], f"{v}/{seed} {key}", 1e-5)
        require(data["hits"] == int(row["hits"]), f"{v}/{seed} test hits")
    print(f"OK: 44 checkpoints rescored. All hit counts matched. Max absolute metric error {max_delta:.2g}.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rescore", action="store_true", help="Re-evaluate all 44 files without training")
    cli.add_argument("--device", default="cuda", help="PyTorch device for --rescore (original run: cuda)")
    args = cli.parse_args()
    results = verify()
    if args.rescore:
        rescore(*results, args.device)
