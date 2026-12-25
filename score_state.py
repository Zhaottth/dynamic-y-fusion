"""逐次复核收敛和测试成绩，按相同种子同时对照原版和固定 Y。"""
import gc
import json
import statistics as stats
import sys
from pathlib import Path

import torch

import compare_sequence as seq
from budget_model import restore
from converge import TrainStep
from profile_sequence import CALLS, measure
from score_convergence import score
from state_neuron import StateLinear, build_state


def summarize(meta, records):
    seeds = meta["seeds"]
    idx = {(r["variant"], r["selection"], r["seed"]): r for r in records}
    assert len(idx) == len(records) == len(meta["variants"])*len(seeds)*2
    summary = []
    for selection in ("acc", "loss"):
        for variant in meta["variants"]:
            rows = [idx[variant, selection, seed] for seed in seeds]
            fields = ("accuracy", "ppl", "seconds", "best_epoch", "stop_epoch", "test_loss")
            result = dict(variant=variant, selection=selection)
            result.update({field: stats.mean(float(r[field]) for r in rows) for field in fields})
            for base in ("plain", "unit"):
                diffs = []
                for r in rows:
                    ref = idx[base, selection, r["seed"]]
                    assert r["weight_bytes"] == ref["weight_bytes"] and r["total"] == ref["total"]
                    diffs.append(100*(r["hits"]-ref["hits"])/ref["total"])
                result[base+"_pp"] = stats.mean(diffs)
                result[base+"_sd_pp"] = stats.stdev(diffs)
                result[base+"_wins"] = sum(d>0 for d in diffs)
                result[base+"_ties"] = diffs.count(0)
                result[base+"_by_seed"] = " / ".join(f"{d:+.4f}" for d in diffs)
            summary.append(result)
    return summary


@torch.no_grad()
def inspect_gains(net, valid, label):
    """观察前 64 个验证窗口的内部 Y。排除不再传给下游的分类层 Y。"""
    layers = {m: name for name,m in net.named_modules() if isinstance(m,StateLinear)}
    records = []
    def capture(module, args, output):
        z, y = output
        assert torch.isfinite(y).all() and torch.isfinite(z).all()
        assert y.min() >= -1e-6 and y.max() <= 2.000001
        if module is net.projections[-1]:
            return
        chunks = zip(("Q","K","V"), y.chunk(3,-1)) if module.groups==3 else [("",y)]
        for suffix, part in chunks:
            records.append(dict(**label, layer=layers[module]+suffix, count=part.numel(),
                                min_y=part.min().item(), max_y=part.max().item(),
                                mean_y=part.mean().item(), mean_abs_from_one=(part-1).abs().mean().item(),
                                low=int((part<=0.05).sum()), high=int((part>=1.95).sum()),
                                exact_zero=int((part==0).sum()), exact_two=int((part==2).sum())))
    handles = [m.register_forward_hook(capture) for m in layers]
    try:
        net(valid[:64,:-1])
    finally:
        for h in handles:
            h.remove()
    assert len(records)==13
    return records


def diagnostics(folder, meta, scores):
    _, valid, _ = seq.corpus("cuda")[0]
    timing, gates, ablation = [], [], []
    main = {(r["variant"], r["seed"]):r for r in scores if r["selection"]=="acc"}
    for i, seed in enumerate(meta["seeds"]):
        order = meta["variants"]
        k = 2*(i//2)
        order = order[k:] + order[:k]
        for variant in (order if i%2==0 else order[::-1]):
            label = dict(variant=variant,seed=seed)
            r = main[variant,seed]
            model = build_state("transformer",variant,meta["config"],0)
            restore(model,folder/r["file"]).cuda().eval()
            for batch in (1,64):
                x = valid[:batch,:-1].contiguous()
                us, peak = measure(model,x)
                timing.append(dict(**label,batch=batch,calls=CALLS,us_per_batch=us,extra_bytes=peak))
            if variant == "plain":
                continue
            gates.extend(inspect_gains(model,valid,label))
            # 只在验证集临时关掉 Y，绝不把这个结果用于挑选训练权重。
            for layer in model.modules():
                if isinstance(layer,StateLinear):
                    layer.rule = "unit"
            _, hits = seq.evaluate(model,valid,True)
            off = 100*hits/(len(valid)*meta["config"]["length"])
            delta = float(r["val_accuracy"])-off
            if variant=="unit":
                assert abs(delta) < 1e-9
            ablation.append(dict(**label,val_on=float(r["val_accuracy"]),val_off=off,drop_pp=delta))
    seq.write_csv(folder/"inference.csv",timing)
    seq.write_csv(folder/"gains.csv",gates)
    seq.write_csv(folder/"ablation.csv",ablation)


def probe_memory(folder, meta, *, factory=build_state):
    """单独复跑两轮相同训练批次，测量训练步骤峰值。排除语料、验证与驱动缓存。"""
    train = seq.corpus("cuda")[0][0]
    seed = meta["seeds"][0]
    rows = []
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        for v in meta["variants"]:
            gc.collect()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            net = factory("transformer", v, meta["config"], seed).cuda().train()
            trainer = TrainStep(net)
            random = torch.Generator(device="cuda").manual_seed(seed)
            for epoch in (1,2):
                torch.cuda.reset_peak_memory_stats()
                order = torch.randperm(len(train),device="cuda",generator=random)
                for ids in order.split(meta["batch"]):
                    trainer(train[ids])
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated() - base
                rows.append(dict(variant=v,seed=seed,batch=meta["batch"],epoch=epoch,
                                 extra_bytes=peak))
                if epoch == 1:
                    trainer.save()
                del order, ids
            del trainer, net
    seq.write_csv(folder/"train_memory.csv",rows)


def main(folder):
    meta = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    records = score(folder,meta,factory=build_state)
    summary = summarize(meta,records)
    seq.write_csv(folder/"summary.csv",summary)
    for r in summary:
        print("{selection} {variant:10s} {accuracy:.3f}%  PPL {ppl:.3f}  "
              "相对普通版 {plain_pp:+.3f}  相对固定 Y {unit_pp:+.3f}  "
              "平均 {seconds:.1f} 秒".format(**r),flush=True)
    diagnostics(folder,meta,records)
    probe_memory(folder,meta)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max((seq.ROOT/"results").glob("state_*")))
