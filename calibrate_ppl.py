"""逐模型只在验证集拟合一个正温度，再测冻结的测试集。可将温度合并到最终的线性读出。"""
from pathlib import Path
import math
import sys
import json
import statistics as st

import torch
from torch.nn import functional as F

import compare_sequence as seq
from budget_model import restore
from memory_neuron import build_memory
from summarize_time import read


@torch.no_grad()
def logits(net,windows):
    net.eval()
    x=torch.cat([net(batch[:,:-1]).flatten(0,1) for batch in windows.split(256)])
    y=windows[:,1:].reshape(-1)
    assert torch.isfinite(x).all()
    return x,y


@torch.no_grad()
def fit_temperature(x,y):
    # α=1/T。交叉熵在 α 上是凸的，导数为模型期望分数减真实类别分数。
    z=x.double()
    actual=z.gather(1,y[:,None]).mean()
    left,right=.25,4.
    for _ in range(30):
        a=(left+right)/2
        expected=(z*(z*a).softmax(dim=-1)).sum(-1).mean()
        if expected<actual:
            left=a
        else:
            right=a
    return 2/(left+right)


@torch.no_grad()
def metrics(x,y,temp):
    scaled=x.double()/temp
    assert torch.equal(scaled.argmax(1),x.argmax(1))
    hits=int((x.argmax(1)==y).sum())
    raw=F.cross_entropy(x.double(),y).item()
    adjusted=F.cross_entropy(scaled,y).item()
    return dict(hits=hits,total=len(y),accuracy=100*hits/len(y),loss=raw,ppl=math.exp(raw),
                adjusted_loss=adjusted,adjusted_ppl=math.exp(adjusted))


@torch.no_grad()
def validation(net,windows):
    z,y=logits(net,windows)
    t=fit_temperature(z,y)
    v=metrics(z,y,t)
    assert v["adjusted_loss"]<=v["loss"]+1e-10
    return dict(temperature=t,val_hits=v["hits"],val_loss=v["loss"],
                val_adjusted=v["adjusted_loss"])


@torch.no_grad()
def fold_temperature(net,t):
    if not math.isfinite(t) or t<=0:
        raise ValueError(t)
    net.projections[-1].weight.div_(t)
    net.projections[-1].bias.div_(t)
    return net


def previous(source,out):
    settings=json.loads((source/"config.json").read_text(encoding="utf-8"))
    assert seq.DIGEST==settings["sha256"] and seq.CONFIG==settings["config"]
    train,valid,test=seq.corpus("cuda")[0]
    results=[]
    for r in read(source/"scores.csv"):
        v=r["variant"]
        if v not in ("plain","match_current"):
            continue
        model=restore(build_memory("transformer",v,seq.CONFIG,0),source/r["file"]).cuda()
        val=validation(model,valid)
        assert abs(val["val_loss"]-float(r["val_loss"]))<1e-5
        data=metrics(*logits(model,test),val["temperature"])
        assert data["hits"]==int(r["hits"]) and abs(data["loss"]-float(r["test_loss"]))<1e-5
        results.append(dict(variant=v,seed=r["seed"],selection=r["selection"],file=r["file"],**val,**data))
    assert len(results)==16
    seq.write_csv(out/"previous.csv",results)
    for v in ("plain","match_current"):
        for pick in ("acc","loss"):
            part=[r for r in results if r["variant"]==v and r["selection"]==pick]
            print(v,pick,"T, accuracy, PPL raw, calibrated",*[round(st.mean(r[k] for r in part),5)
                  for k in ("temperature","accuracy","ppl","adjusted_ppl")])


if __name__=="__main__":
    previous(Path(sys.argv[1]),Path(sys.argv[2]))
