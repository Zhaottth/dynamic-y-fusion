"""复核最低验证损失、校准、保存推理权重，最后计算测试集指标。"""
import json
import math
from pathlib import Path
import statistics as st
import sys

import torch

from budget_model import restore,export,weight_bytes
from calibrate_ppl import previous,validation,logits,metrics,fold_temperature
import compare_sequence as seq
from context_head import build_context,ContextBlock
from profile_sequence import measure
from score_state import probe_memory
from summarize_time import read


def verify(folder,meta,v,seed,*,arch="transformer"):
    stem=f"{arch}_{v}_{seed}"
    rows=read(folder/f"{stem}.csv")
    assert rows[-1]["action"]=="stop" and len(rows)<=meta["limit"]
    stage=stale=0
    ref=best=math.inf
    for i,r in enumerate(rows,1):
        assert int(r["epoch"])==i and float(r["lr"])==meta["rates"][stage]
        loss=float(r["val_loss"])
        assert math.isfinite(loss)
        if loss<best:
            best=loss
            choice=i
        assert choice==int(r["best_epoch"])
        if loss<=ref-meta["step_loss"]:
            ref=loss
            stale=0
        else:
            stale+=1
        act="continue"
        if stale==meta["patience"][stage]:
            stage+=1
            stale=0
            act="stop" if stage==len(meta["rates"]) else "reduce"
        assert act==r["action"]
    file=stem+"_loss.f32"
    assert (folder/file).stat().st_size==meta["size"]
    return dict(variant=v,seed=seed,file=file,epoch=choice,stopped=len(rows),seconds=float(rows[-1]["elapsed"]),
                checkpoint_loss=best,checkpoint_hits=int(rows[choice-1]["val_hits"]))


def summaries(rows,meta):
    by={(r["variant"],r["seed"]):r for r in rows}
    assert len(by)==len(rows)==len(meta["variants"])*len(meta["seeds"])
    out=[]
    for v in meta["variants"]:
        ref="plain_drop" if v.endswith("_drop") else "plain"
        part=[by[v,s] for s in meta["seeds"]]
        r=dict(variant=v,reference=ref)
        for k in ("epoch","stopped","seconds","accuracy","ppl","temperature","adjusted_ppl",
                  "val_loss","val_adjusted","loss","adjusted_loss","folded_ppl","folded_accuracy"):
            r[k]=st.mean(q[k] for q in part)
        for k in ("ppl","adjusted_ppl","accuracy"):
            diff=[q[k]-by[ref,q["seed"]][k] for q in part]
            r[k+"_diff"]=st.mean(diff)
            r[k+"_wins"]=sum((a>0 if k=="accuracy" else a<0) for a in diff)
            r[k+"_paired"]=" / ".join(f"{a:+.5f}" for a in diff)
        out.append(r)
    return out


@torch.no_grad()
def gate_check(model,valid,record):
    buf=[]
    def pre(b,args):
        _,y=b.attend(args[0])
        assert y.min()>=0 and y.max()<=2
        for h in range(y.shape[1]):
            col=y[:,h]
            buf.append(dict(variant=record["variant"],seed=record["seed"],block=len(buf)//y.shape[1]+1,head=h+1,
                            mean_y=col.mean().item(),mean_distance=(col-1).abs().mean().item(),
                            low_fraction=(col<.5).float().mean().item(),high_fraction=(col>1.5).float().mean().item()))
    hooks=[b.register_forward_pre_hook(pre) for b in model.blocks]
    try:
        model(valid[:64,:-1])
    finally:
        for hook in hooks:
            hook.remove()
    for b in model.blocks:
        b.qkv.bias.chunk(3)[1].zero_()
    loss,hits=seq.evaluate(model,valid,True)
    for r in buf:
        r.update(val_loss_increase=loss-record["val_loss"],val_hits_off=hits)
    return buf


def main(folder,old=None):
    meta=json.loads((folder/"config.json").read_text(encoding="utf8"))
    assert meta["sha256"]==seq.DIGEST and meta["config"]==seq.CONFIG
    records=[verify(folder,meta,v,s) for s in meta["seeds"] for v in meta["variants"]]
    _,valid,test=seq.corpus("cuda")[0]
    release=folder/"models"
    release.mkdir(exist_ok=True)
    catalog={}
    def get(r):
        model=build_context("transformer",r["variant"],meta["config"],0)
        return restore(model,folder/r["file"]).cuda().eval()
    # 先校准与确定候选模型，后读取测试分数。每种配置按验证集成绩选一个供推理。
    for r in records:
        net=get(r)
        r.update(validation(net,valid))
        assert r["checkpoint_hits"]==r["val_hits"] and abs(r["checkpoint_loss"]-r["val_loss"])<1e-5
    for v in meta["variants"]:
        r=min((q for q in records if q["variant"]==v),key=lambda q:q["val_adjusted"])
        catalog[v]=dict(variant=v,file=v+".f32",seed=r["seed"],temperature=r["temperature"],
                        val_adjusted=r["val_adjusted"],source=r["file"])
        export(fold_temperature(get(r),r["temperature"]),release/(v+".f32"))
    default=min(catalog,key=lambda v:catalog[v]["val_adjusted"])
    print("按校准后验证损失选出的版本",default,flush=True)
    if old:
        if not (folder/"previous.csv").is_file():
            previous(old,folder)
        prior=read(folder/"previous.csv")
        for v,code in (("match_current","a"),("plain","plain")):
            r=min((k for k in prior if k["variant"]==v and k["selection"]=="acc"),
                  key=lambda q:float(q["val_adjusted"]))
            name="previous_"+code
            net=restore(build_context("transformer",code,meta["config"],0),old/r["file"]).cuda().eval()
            cal=validation(net,valid)
            assert abs(cal["temperature"]-float(r["temperature"]))<1e-6
            export(fold_temperature(net,cal["temperature"]),release/(name+".f32"))
            catalog[name]=dict(variant=code,file=name+".f32",seed=int(r["seed"]),temperature=cal["temperature"],
                               val_adjusted=cal["val_adjusted"],source=old.name+"/"+r["file"])
    manifest=dict(config=meta["config"],default=default,alphabet=seq.corpus()[1],models=catalog,folded=True)
    (release/"models.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    for r in records:
        model=get(r)
        r.update(metrics(*logits(model,test),r["temperature"]))
        if catalog[r["variant"]]["seed"]==r["seed"]:
            restore(model,release/catalog[r["variant"]]["file"])
        else:
            fold_temperature(model,r["temperature"])
        loss,hits=seq.evaluate(model,test,True)
        r.update(folded_ppl=math.exp(loss),folded_accuracy=100*hits/r["total"],hit_difference=hits-r["hits"])
        assert abs(loss-r["adjusted_loss"])<1e-5
    summary=summaries(records,meta)
    seq.write_csv(folder/"scores.csv",records)
    seq.write_csv(folder/"summary.csv",summary)
    for r in summary:
        print("{variant:12s} PPL {ppl:.5f} → {adjusted_ppl:.5f}, acc {accuracy:.4f}%, "
              "T={temperature:.4f} 同配置胜场 {ppl_wins} / {adjusted_ppl_wins} 耗时 {seconds:.2f}".format(**r),flush=True)
    print("合并温度后的最大命中差",max(abs(r["hit_difference"]) for r in records),flush=True)
    timing=[]
    gates=[]
    for r in records:
        model=get(r)
        for b in (1,64):
            us,peak=measure(model,valid[:b,:-1].contiguous())
            timing.append(dict(variant=r["variant"],seed=r["seed"],batch=b,us_per_batch=us,extra_bytes=peak))
        if isinstance(model.blocks[0],ContextBlock):
            gates.extend(gate_check(model,valid,r))
    seq.write_csv(folder/"gates.csv",gates)
    seq.write_csv(folder/"inference.csv",timing)
    probe_memory(folder,meta,factory=build_context)


if __name__=="__main__":
    root=seq.ROOT/"results"
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max(root.glob("ppl_*")),
         Path(sys.argv[2]) if len(sys.argv)>2 else None)
