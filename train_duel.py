"""同参数量、相同数据顺序、相同验证损失停止规则。"""
from datetime import datetime
from pathlib import Path
import json
import sys
import torch
import compare_sequence as seq
import converge as cv
from budget_model import weight_bytes
from lstm_gain import DIMS,VARIANTS,LSTMS,build_duel,DROP
from train_ppl import fit


@torch.no_grad()
def check_start(x):
    for seed in seq.SEEDS:
        base=build_duel("duel","lstm",seq.CONFIG,seed).eval().cuda()
        output=base(x)
        for v in VARIANTS:
            net=build_duel("duel",v,seq.CONFIG,seed).eval().cuda()
            assert weight_bytes(net)==weight_bytes(base)==1006724
            if v in LSTMS:
                for p,q in zip(net.parameters(),base.parameters(),strict=True):
                    assert torch.equal(p,q)
                z,ys=net.run(x,True)
                assert all((y==1).all() for y in ys)
                torch.testing.assert_close(z,output,rtol=0,atol=0)
    return weight_bytes(base)


def main(folder):
    data=seq.corpus("cuda")[0]
    size=check_start(data[0][:seq.BATCH,:-1])
    meta=dict(seeds=seq.SEEDS,config=seq.CONFIG,variants=VARIANTS,batch=seq.BATCH,lstm_dims=DIMS,
              rates=cv.RATES,patience=cv.PATIENCE,step_loss=cv.LOSS_STEP,limit=cv.LIMIT,
              size=size,windows=[len(w) for w in data],sha256=seq.DIGEST,gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,cuda=torch.version.cuda,dropout=DROP,primary="val_loss",
              primary_comparison=["cell","lstm","plain_drop","scale_drop"],temperature_bounds=[.25,4.0])
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"config.json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,indent=2)
    print(folder,meta["size"],flush=True)
    torch.cuda.synchronize()
    order=("lstm","plain_drop","cell","scale_drop","group","a_drop","whole")
    assert set(order)==set(VARIANTS)
    with torch.cuda.stream(torch.cuda.Stream()):
        for i,seed in enumerate(seq.SEEDS):
            k=3*(i//2)
            rotated=order[k:]+order[:k]
            for v in (rotated if i%2==0 else rotated[::-1]):
                fit(folder,v,seed,data[0],data[1],factory=build_duel,arch="duel")


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else seq.ROOT/"results"/f"duel_{datetime.now():%Y%m%d_%H%M%S_%f}")
