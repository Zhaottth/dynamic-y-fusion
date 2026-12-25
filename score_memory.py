"""冻结训练结果后，复核各检查点，并在验证集测量 Y、历史贡献和计算开销。"""
import json
import statistics as stats
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

import compare_sequence as seq
from budget_model import restore
from memory_neuron import build_memory
from profile_sequence import CALLS,measure
from score_convergence import score
from score_state import probe_memory


def summarize(meta,scores):
    variants,seeds = meta["variants"],meta["seeds"]
    idx = {(r["selection"],r["variant"],r["seed"]):r for r in scores}
    assert len(idx)==len(scores)==len(variants)*len(seeds)*2
    summary = []
    for selection in ("acc","loss"):
        for v in variants:
            rows = [idx[selection,v,s] for s in seeds]
            assert all(r["weight_bytes"]==meta["bytes_by_variant"][v] for r in rows)
            result = dict(selection=selection,variant=v,parameters=rows[0]["weight_bytes"]//4)
            for field in ("accuracy","ppl","test_loss","stop_epoch","best_epoch","seconds"):
                result[field]=stats.mean(float(r[field]) for r in rows)
            for name in ("plain","lag","fixed"):
                ref = ("match_" if name!="plain" and v.startswith("match_") else "")+name
                diffs = []
                for r in rows:
                    base = idx[selection,ref,r["seed"]]
                    assert r["total"]==base["total"]
                    diffs.append(100*(r["hits"]-base["hits"])/base["total"])
                result[name+"_pp"]=stats.mean(diffs)
                result[name+"_sd"]=stats.stdev(diffs)
                result[name+"_wins"]=sum(d>0 for d in diffs)
                result[name+"_paired"]=" / ".join(f"{d:+.4f}" for d in diffs)
            summary.append(result)
    return summary


@torch.no_grad()
def inspect(net,valid,label):
    names = [f"block{i}.{s}" for i in (1,2) for s in ("qkv","norm1","gelu","norm2")]+["bridge"]
    records = []
    def observe(name):
        def hook(gate,inputs,y):
            x=inputs[0]
            assert torch.isfinite(y).all() and y.min()>=0 and y.max()<=2
            if gate.rule!="current":
                assert (y[:,0]==1).all()
            r = dict(**label,layer=name,channels=len(gate.u),count=y.numel(),
                     u_abs=gate.u.abs().mean().item(),y_abs=(y-1).abs().mean().item(),
                     near_bounds=int(((y<=.05)|(y>=1.95)).sum()),
                     v_abs="",v_min="",v_max="",v_over_half="",history_abs="")
            if gate.rule in ("recurrent","fixed"):
                lag = 1+F.pad(torch.tanh(x[:,:-1]*gate.u),(0,0,1,0))
                r.update(v_abs=gate.v.abs().mean().item(),v_min=gate.v.min().item(),
                         v_max=gate.v.max().item(),v_over_half=int((gate.v.abs()>.5).sum()),
                         history_abs=(y-lag).abs().mean().item())
            records.append(r)
        return hook
    handles = [m.register_forward_hook(observe(name)) for name,m in zip(names,net.gains,strict=True)]
    try:
        net(valid[:64,:-1])
    finally:
        for handle in handles:
            handle.remove()
    assert len(records)==9 and sum(r["channels"] for r in records)==19*seq.CONFIG["width"]
    return records


@torch.no_grad()
def by_location(net,valid,on,label):
    """只在指定位置将 Y 固定为 1。两层一起关，其他位置按正常前向重新计算。"""
    groups={"qkv":(0,4),"ff":(1,2,5,6),"projections":(3,7,8)}
    assert sorted(i for ids in groups.values() for i in ids)==list(range(len(net.gains)))
    out=[]
    for site,ids in groups.items():
        prev = [net.gains[i].rule for i in ids]
        try:
            for i in ids:
                net.gains[i].rule="off"
            loss,hits = seq.evaluate(net,valid,True)
            off=100*hits/(len(valid)*(valid.shape[1]-1))
            out.append(dict(**label,site=site,val_on=on,val_off=off,drop_pp=on-off,loss_off=loss))
        finally:
            for i,old in zip(ids,prev):
                net.gains[i].rule=old
    return out


def diagnostics(folder,meta,records):
    valid = seq.corpus("cuda")[0][1]
    results={(r["variant"],r["seed"]):r for r in records if r["selection"]=="acc"}
    n=valid.shape[0]*meta["config"]["length"]
    speed,activities,ablations,locations=[],[],[],[]
    for i,seed in enumerate(meta["seeds"]):
        variants = meta["variants"]
        k = 4*(i//2)
        order = variants[k:]+variants[:k]
        for v in order if i%2==0 else order[::-1]:
            row = results[v,seed]
            label = dict(variant=v,seed=seed)
            net = build_memory("transformer",v,meta["config"],0)
            restore(net,folder/row["file"]).cuda().eval()
            for batch in (1,64):
                x = valid[:batch,:-1].contiguous()
                us,peak = measure(net,x)
                speed.append(dict(**label,batch=batch,calls=CALLS,us_per_batch=us,extra_bytes=peak))
            if v=="plain":
                continue
            activities.extend(inspect(net,valid,label))
            on = float(row["val_accuracy"])
            locations.extend(by_location(net,valid,on,label))
            ab = dict(**label,val_on=on,val_lag_only="",history_pp="",val_off="",all_pp="")
            if net.gains[0].rule in ("recurrent","fixed"):
                # 只去掉 V 项，相同的 U 仍从上一位置生成 Y。V=0 的退化式恰好等于 B。
                for g in net.gains:
                    g.rule="lag"
                loss,hits = seq.evaluate(net,valid,True)
                lag_only = 100*hits/n
                ab.update(val_lag_only=lag_only,history_pp=on-lag_only)
            for g in net.gains:
                g.rule="off"
            loss,hits=seq.evaluate(net,valid,True)
            off=100*hits/n
            ab.update(val_off=off,all_pp=on-off)
            ablations.append(ab)
        print("验证集检查完成",seed,flush=True)
    seq.write_csv(folder/"inference.csv",speed)
    seq.write_csv(folder/"gains.csv",activities)
    seq.write_csv(folder/"ablation.csv",ablations)
    seq.write_csv(folder/"locations.csv",locations)


def main(folder):
    meta=json.loads((folder/"config.json").read_text(encoding="utf-8"))
    scores=score(folder,meta,factory=build_memory)
    out=summarize(meta,scores)
    seq.write_csv(folder/"summary.csv",out)
    for r in out:
        print("{selection} {variant:17s} {accuracy:.4f}% PPL {ppl:.3f} Δ {plain_pp:+.4f} "
              "胜 {plain_wins}/4 {seconds:.2f} 秒".format(**r),flush=True)
    diagnostics(folder,meta,scores)
    probe_memory(folder,meta,factory=build_memory)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max((seq.ROOT/"results").glob("memory_*")))
