"""按验证交叉熵降学习率、恢复和选模。训练不读取测试成绩。"""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time

import torch
import compare_sequence as seq
import converge as cv
from budget_model import weight_bytes,export
from context_head import build_context,VARIANTS,DROP

ARCH="transformer"


@torch.no_grad()
def check_start(sample):
    size=0
    for seed in seq.SEEDS:
        base=build_context(ARCH,"plain",seq.CONFIG,seed).eval().cuda()
        before=base(sample)
        size=weight_bytes(base)
        for v in VARIANTS:
            net=build_context(ARCH,v,seq.CONFIG,seed).eval().cuda()
            assert weight_bytes(net)==size
            if v.removesuffix("_drop")!="a":
                torch.testing.assert_close(net(sample),before,atol=1e-5,rtol=1e-5)
            else:
                net2=build_context(ARCH,"a",seq.CONFIG,seed).eval().cuda()
                torch.testing.assert_close(net(sample),net2(sample),atol=0,rtol=0)
    return size


def fit(folder,variant,seed,train,valid,*,factory=build_context,arch=ARCH):
    stem=f"{arch}_{variant}_{seed}"
    net=factory(arch,variant,seq.CONFIG,seed).cuda()
    trainer=cv.TrainStep(net)
    gen=torch.Generator(device="cuda").manual_seed(seed)
    total=len(valid)*seq.CONFIG["length"]
    stage=stale=0
    ref=best=math.inf
    torch.cuda.synchronize()
    start=time.perf_counter()
    with (folder/f"{stem}.csv").open("x",encoding="utf-8-sig",newline="") as fh:
        for epoch in range(1,cv.LIMIT+1):
            lr=cv.RATES[stage]
            net.train()
            order=torch.randperm(len(train),device="cuda",generator=gen)
            for ids in order.split(seq.BATCH):
                trainer(train[ids])
            loss,hits=seq.evaluate(net,valid,True)
            tr,_=seq.evaluate(net,train[:512])
            if not math.isfinite(loss+tr):
                raise RuntimeError(stem)
            if loss<best:
                best,chosen=loss,epoch
                trainer.save()
                export(net,folder/f"{stem}_loss.f32")
            if loss<=ref-cv.LOSS_STEP:
                ref=loss
                stale=0
            else:
                stale+=1
            action="continue"
            if stale>=cv.PATIENCE[stage]:
                stale=0
                stage+=1
                action="stop" if stage==len(cv.RATES) else "reduce"
                if action=="reduce":
                    trainer.restart(cv.RATES[stage])
            row=dict(epoch=epoch,lr=lr,train_sample_loss=tr,val_loss=loss,val_hits=hits,val_accuracy=100*hits/total,
                     best_epoch=chosen,action=action,elapsed=time.perf_counter()-start)
            if epoch==1:
                writer=csv.DictWriter(fh,fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            if action=="stop":
                break
    if action!="stop":
        raise RuntimeError(stem+" 达到训练保护上限")
    print(stem,epoch,chosen,"验证困惑度",round(math.exp(best),4),"秒",round(row["elapsed"],1),flush=True)


def main(folder):
    data=seq.corpus("cuda")[0]
    size=check_start(data[0][:64,:-1])
    meta=dict(seeds=seq.SEEDS,config=seq.CONFIG,variants=VARIANTS,batch=seq.BATCH,
              rates=cv.RATES,patience=cv.PATIENCE,step_loss=cv.LOSS_STEP,limit=cv.LIMIT,
              size=size,windows=[len(w) for w in data],sha256=seq.DIGEST,gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,cuda=torch.version.cuda,dropout=DROP,primary="val_loss",
              primary_comparison=["delta_drop","plain_drop"],temperature_bounds=[.25,4.0])
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"config.json").open("x",encoding="utf-8") as file:
        json.dump(meta,file,indent=2)
    print(folder,size,flush=True)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i,seed in enumerate(seq.SEEDS):
            offset=3*(i//2)
            order=VARIANTS[offset:]+VARIANTS[:offset]
            for v in (order if i%2==0 else order[::-1]):
                fit(folder,v,seed,data[0],data[1])


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else seq.ROOT/"results"/f"ppl_{datetime.now():%Y%m%d_%H%M%S_%f}")
