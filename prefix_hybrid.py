"""在完全相同的目标位置，分别保留最近的 N 个输入字符。仅用于诊断，不参与选模。"""
from pathlib import Path
import sys
import statistics as st
import math

import torch
from torch.nn import functional as F

import compare_sequence as seq
from budget_model import restore
from hybrid_y import build_hybrid
from summarize_time import read

LENGTHS=(1,2,4,8,16,32)
CHECK=("plain_drop","lstm","dynamic")


@torch.no_grad()
def main(folder):
    import json
    meta=json.loads((folder/"config.json").read_text(encoding="utf8"))
    prior=folder.parent/meta["prior"]
    data=seq.corpus("cuda")[0][-1]
    targets=data[:,-32:].reshape(-1)
    out=[]
    positions=read(folder/"positions.csv")
    for r in read(folder/"scores.csv"):
        v=r["variant"]
        if v not in CHECK:
            continue
        root=folder if v=="dynamic" else prior
        net=restore(build_hybrid("hybrid",v,meta["config"],0),root/r["file"]).cuda().eval()
        temp=float(r["temperature"])
        for length in (*LENGTHS,0):
            if length:
                xy=data.unfold(1,length+1,1)[:,-32:].reshape(-1,length+1)
                assert torch.equal(xy[:,-1],targets)
                z=torch.cat([net(part[:,:-1])[:,-1].contiguous() for part in xy.split(512)])
            else:
                z=torch.cat([net(part[:,:-1])[:,-32:].flatten(0,1) for part in data.split(256)])
            hits=int((z.argmax(-1)==targets).sum())
            if not length:
                rec=next(t for t in positions if t["variant"]==v and t["seed"]==r["seed"] and t["start"]=="33")
                assert hits==int(rec["hits"])
            loss=F.cross_entropy(z.double()/temp,targets).item()
            out.append(dict(variant=v,seed=r["seed"],length=length or "full",hits=hits,total=len(targets),
                            accuracy=hits*100/len(targets),adjusted_ppl=math.exp(loss)))
    seq.write_csv(folder/"context.csv",out)
    for n in (*LENGTHS,"full"):
        row=[q for q in out if q["length"]==n]
        for v in CHECK:
            part=[q for q in row if q["variant"]==v]
            print(n,v,*(round(st.mean(q[k] for q in part),4) for k in ("accuracy","adjusted_ppl")))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max((seq.ROOT/"results").glob("hybrid_*")))
