"""先核验两批配对实验，重评所有模型，再到验证集检验 Y 的动态性。"""
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

import compare_sequence as seq
from hybrid_y import build_hybrid,HYBRIDS,BASELINES,SHAPE
from score_duel import evaluate_models
from score_ppl import verify
from summarize_time import read


@torch.no_grad()
def inspect_mix(net,valid,r):
    parts=[[],[]]
    for batch in valid.split(256):
        _,ys=net(batch[:,:-1],inspect=True)
        for store,y in zip(parts,ys,strict=True):
            store.append(y)
    alphas=[torch.cat(a,0)/2 for a in parts]
    for a in alphas:
        assert torch.isfinite(a).all() and a.min()>=0 and a.max()<=1
    # 每层每组取自己的均值。只在验证集做干预，测试预测不使用这些均值。
    def assess(values):
        hits=0
        loss=0.
        for batch in valid.split(256):
            z=net(batch[:,:-1],overrides=values).flatten(0,1)
            y=batch[:,1:].reshape(-1)
            hits+=int((z.argmax(-1)==y).sum())
            loss+=F.cross_entropy(z,y,reduction="sum").item()
        return loss/valid[:,:-1].numel()-r["val_loss"],100*(r["val_hits"]-hits)/valid[:,:-1].numel()
    fixed=[a[:1,:1] if r["variant"] in ("static","half") else a.mean((0,1),keepdim=True) for a in alphas]
    loss,drop=assess([a*2 for a in fixed])
    half,halfdrop=assess([torch.ones_like(a) for a in fixed])
    if r["variant"] in ("static","half"):
        assert abs(loss)<1e-5 and abs(drop)<1e-6
    out=[]
    for i,a in enumerate(alphas,1):
        for k in range(a.shape[-1]):
            w=a[:,:,k]
            out.append(dict(variant=r["variant"],seed=r["seed"],layer=i,group=k+1,
                            lstm_mean=w.mean().item(),lstm_sd=w.std(unbiased=False).item(),
                            lstm_early=w[:,:8].mean().item(),lstm_late=w[:,32:].mean().item(),
                            mean_loss_increase=loss,mean_drop_pp=drop,half_loss_increase=half,half_drop_pp=halfdrop))
    return out


def main(folder):
    m=json.loads((folder/"config.json").read_text(encoding="utf8"))
    prior=folder.parent/m["prior"]
    old=json.loads((prior/"config.json").read_text(encoding="utf8"))
    for key in ("seeds","config","batch","rates","patience","step_loss","size","windows","sha256","gpu","dropout","primary"):
        assert m[key]==old[key],key
    assert m["shape"]==SHAPE and m["sha256"]==seq.DIGEST and m["config"]==seq.CONFIG
    assert list(BASELINES)==m["baselines"] and list(HYBRIDS)==m["variants"]
    meta=dict(m,variants=(*BASELINES,*HYBRIDS),references=(*BASELINES,"half","static"))
    rows=[]
    for s in m["seeds"]:
        for v in meta["variants"]:
            reuse=v in BASELINES
            row=verify(prior if reuse else folder,old if reuse else m,v,s,arch="duel" if reuse else "hybrid")
            rows.append(dict(**row,reused=reuse))
    evaluate_models(folder,meta,rows,family="hybrid",factory=build_hybrid,gate_variants=HYBRIDS,
                    inspect=inspect_mix,baseline_folder=prior)
    oldresults={(r["variant"],r["seed"]):r for r in read(prior/"scores.csv")}
    for r in rows:
        if r["reused"]:
            p=oldresults[r["variant"],str(r["seed"])]
            assert r["hits"]==int(p["hits"]) and abs(r["adjusted_ppl"]-float(p["adjusted_ppl"]))<1e-5
    print("复核通过，七组基准的 28 份测试命中数与先前记录一致。")


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max((seq.ROOT/"results").glob("hybrid_*")))
