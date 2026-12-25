"""四种混合方式使用相同初始化和早停规则。七个既有基准使用相同训练协议。"""
from datetime import datetime
from pathlib import Path
import json
import sys
import torch
import compare_sequence as seq
import converge as cv
from budget_model import weight_bytes
from hybrid_y import SHAPE,HYBRIDS,BASELINES,build_hybrid,DROP
from train_ppl import fit


@torch.no_grad()
def check_start(x):
    for seed in seq.SEEDS:
        base=build_hybrid("hybrid","half",seq.CONFIG,seed).eval().cuda()
        out=base(x)
        for v in HYBRIDS:
            model=build_hybrid("hybrid",v,seq.CONFIG,seed).eval().cuda()
            assert weight_bytes(model)==1006724
            for p,q in zip(model.parameters(),base.parameters(),strict=True):
                assert torch.equal(p,q)
            z,ys=model(x,inspect=True)
            assert all((y==1).all() for y in ys)
            torch.testing.assert_close(z,out,rtol=0,atol=0)
    return weight_bytes(base)


def main(folder,prior):
    data=seq.corpus("cuda")[0]
    size=check_start(data[0][:seq.BATCH,:-1])
    meta=dict(seeds=seq.SEEDS,config=seq.CONFIG,variants=HYBRIDS,batch=seq.BATCH,shape=SHAPE,
              rates=cv.RATES,patience=cv.PATIENCE,step_loss=cv.LOSS_STEP,limit=cv.LIMIT,
              size=size,windows=[len(w) for w in data],sha256=seq.DIGEST,gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,cuda=torch.version.cuda,dropout=DROP,primary="val_loss",
              primary_comparison=["dynamic","half","static","lstm","scale_drop"],
              temperature_bounds=[.25,4.0],baselines=BASELINES,prior=prior.name)
    old=json.loads((prior/"config.json").read_text(encoding="utf8"))
    for key in ("seeds","config","batch","rates","patience","step_loss","size","windows","sha256","gpu","dropout","primary"):
        assert json.loads(json.dumps(meta[key]))==old[key],key
    assert list(BASELINES)==old["variants"]
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"config.json").open("x",encoding="utf-8") as f:
        json.dump(meta,f,indent=2)
    print(folder,meta["size"],flush=True)
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i,seed in enumerate(seq.SEEDS):
            k=2*(i//2)
            order=HYBRIDS[k:]+HYBRIDS[:k]
            for v in order if i%2==0 else order[::-1]:
                fit(folder,v,seed,data[0],data[1],factory=build_hybrid,arch="hybrid")


if __name__=="__main__":
    root=seq.ROOT/"results"
    main(Path(sys.argv[1]) if len(sys.argv)>1 else root/f"hybrid_{datetime.now():%Y%m%d_%H%M%S_%f}",
         Path(sys.argv[2]) if len(sys.argv)>2 else max(root.glob("duel_*")))
