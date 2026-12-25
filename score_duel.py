"""28 次训练全部停止后再评分。保留原始和校准后指标、配对差值和门控诊断。"""
import json
import math
from pathlib import Path
import statistics as st
import sys

import torch

from budget_model import restore,export
from calibrate_ppl import validation,logits,metrics,fold_temperature
import compare_sequence as seq
from lstm_gain import build_duel,LSTMS,TRANSFORMERS,slope,DIMS
from profile_sequence import measure
from score_state import probe_memory
from score_ppl import verify


def summarize(rows,meta):
    idx={(r["variant"],r["seed"]):r for r in rows}
    assert len(idx)==len(rows)==len(meta["variants"])*len(meta["seeds"])
    summary=[]
    pairs=[]
    for v in meta["variants"]:
        group=[idx[v,s] for s in meta["seeds"]]
        sm=dict(variant=v)
        for key in ("accuracy","ppl","adjusted_ppl","temperature","loss","adjusted_loss","val_loss",
                    "val_adjusted","epoch","stopped","seconds"):
            sm[key]=st.mean(k[key] for k in group)
        summary.append(sm)
        for ref in meta.get("references",(*TRANSFORMERS,"lstm")):
            if v==ref:
                continue
            pair=dict(variant=v,reference=ref)
            for metric in ("accuracy","ppl","adjusted_ppl"):
                vals=[k[metric]-idx[ref,k["seed"]][metric] for k in group]
                pair[metric+"_diff"]=st.mean(vals)
                pair[metric+"_std"]=st.stdev(vals)
                pair[metric+"_wins"]=sum((a>0 if metric=="accuracy" else a<0) for a in vals)
                pair[metric+"_by_seed"]=" / ".join(f"{a:+.5f}" for a in vals)
            pairs.append(pair)
    return summary,pairs


@torch.no_grad()
def check_gains(net,valid,r):
    out,ys=net.run(valid[:64,:-1],True)
    assert len(ys)==2
    old=net.rule
    try:
        net.rule="lstm"
        off_loss,off_hits=seq.evaluate(net,valid,True)
    finally:
        net.rule=old
    if old=="lstm":
        assert r["val_hits"]==off_hits
    records=[]
    for i,(y,b) in enumerate(zip(ys,net.blocks)):
        assert torch.isfinite(y).all() and y.min()>=0 and y.max()<=2
        records.append(dict(variant=r["variant"],seed=r["seed"],layer=i+1,
                            mean_abs_u=slope(b).abs().mean().item(),mean_y=y.mean().item(),
                            mean_distance=(y-1).abs().mean().item(),
                            near_limit_fraction=((y>=1.95)|(y<=.05)).float().mean().item(),
                            off_loss_increase=off_loss-r["val_loss"],
                            off_drop_pp=100*(r["val_hits"]-off_hits)/valid[:,:-1].numel()))
    return records


def main(folder):
    meta=json.loads((folder/"config.json").read_text(encoding="utf8"))
    assert meta["sha256"]==seq.DIGEST and meta["config"]==seq.CONFIG
    assert tuple(meta["lstm_dims"])==DIMS
    rows=[verify(folder,meta,v,s,arch="duel") for s in meta["seeds"] for v in meta["variants"]]
    evaluate_models(folder,meta,rows)


def evaluate_models(folder,meta,rows,*,family="duel",factory=build_duel,gate_variants=LSTMS,
                    inspect=check_gains,baseline_folder=None):
    data,alphabet,_=seq.corpus("cuda")
    _,valid,test=data
    def get(r):
        net=factory(family,r["variant"],meta["config"],0)
        source=baseline_folder if r.get("reused",False) else folder
        return restore(net,source/r["file"]).cuda().eval()

    for r in rows:
        r.update(validation(get(r),valid))
        assert r["checkpoint_hits"]==r["val_hits"] and abs(r["checkpoint_loss"]-r["val_loss"])<1e-5
    release=folder/"models"
    release.mkdir(exist_ok=True)
    catalog={}
    for v in meta["variants"]:
        r=min((q for q in rows if q["variant"]==v),key=lambda q:q["val_adjusted"])
        catalog[v]=dict(variant=v,file=v+".f32",seed=r["seed"],temperature=r["temperature"],
                        val_adjusted=r["val_adjusted"],source=r["file"])
        export(fold_temperature(get(r),r["temperature"]),release/(v+".f32"))
    default=min(catalog,key=lambda v:catalog[v]["val_adjusted"])
    manifest=dict(family=family,config=meta["config"],default=default,alphabet=alphabet,models=catalog,folded=True)
    (release/"models.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    print("按验证损失选出的默认模型",default,flush=True)

    bins=[]
    for r in rows:
        net=get(r)
        z,y=logits(net,test)
        r.update(metrics(z,y,r["temperature"]))
        z=z.reshape(len(test),-1,z.shape[-1])
        y=y.reshape(len(test),-1)
        hits=0
        for left,right in ((0,8),(8,16),(16,32),(32,64)):
            section=metrics(z[:,left:right].flatten(0,1),y[:,left:right].flatten(),r["temperature"])
            bins.append(dict(variant=r["variant"],seed=r["seed"],start=left+1,end=right,**section))
            hits+=section["hits"]
        assert hits==r["hits"]
        if r["seed"]==catalog[r["variant"]]["seed"]:
            restore(net,release/catalog[r["variant"]]["file"])
        else:
            fold_temperature(net,r["temperature"])
        loss,new_hits=seq.evaluate(net,test,True)
        assert abs(loss-r["adjusted_loss"])<1e-5
        r.update(folded_ppl=math.exp(loss),hit_difference=new_hits-hits)
    sm,pairs=summarize(rows,meta)
    for file,group in (("summary",sm),("pairs",pairs),("scores",rows),("positions",bins)):
        seq.write_csv(folder/f"{file}.csv",group)
    for r in sm:
        print("{variant:13s} acc {accuracy:.4f}% PPL {ppl:.5f} → {adjusted_ppl:.5f} "
              "T {temperature:.4f} epoch {stopped:.2f} seconds {seconds:.2f}".format(**r),flush=True)
    timing=[]
    gates=[]
    for r in rows:
        model=get(r)
        for b in (1,64):
            us,peak=measure(model,valid[:b,:-1].contiguous())
            timing.append(dict(variant=r["variant"],seed=r["seed"],batch=b,us_per_batch=us,extra_bytes=peak))
        if r["variant"] in gate_variants:
            gates.extend(inspect(model,valid,r))
    seq.write_csv(folder/"gates.csv",gates)
    seq.write_csv(folder/"inference.csv",timing)
    probe_memory(folder,meta,factory=factory)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max((seq.ROOT/"results").glob("duel_*")))
