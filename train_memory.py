"""九个版本按同一验证集停止规则训练。训练环节不访问测试成绩。"""
from datetime import datetime
import json

import torch
import compare_sequence as seq
import converge as cv
from memory_neuron import build_memory, VARIANTS, RULES
from budget_model import weight_bytes

ARCH = "transformer"


@torch.no_grad()
def check_start(tokens):
    sizes = {}
    for seed in seq.SEEDS:
        base = build_memory(ARCH,"plain",seq.CONFIG,seed).cuda()
        sizes["plain"] = weight_bytes(base)
        before = base(tokens)
        for v in VARIANTS[1:]:
            net = build_memory(ARCH,v,seq.CONFIG,seed).cuda()
            sizes[v] = weight_bytes(net)
            extra = 19*seq.CONFIG["width"]*(2 if v=="recurrent" else 1) if v in RULES else 0
            assert sizes[v] == sizes["plain"]+4*extra
            if v in RULES:
                for name,p in base.named_parameters():
                    assert torch.equal(net.get_parameter(name),p)
                torch.testing.assert_close(before,net(tokens),rtol=0,atol=0)
            else:
                # 等大小版应与同样删去连接、关闭调节的模型完全一致。
                z = net(tokens)
                for gate in net.gains:
                    gate.rule = "off"
                torch.testing.assert_close(z,net(tokens),rtol=0,atol=0)
    return sizes


def train(folder,data,meta):
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i, seed in enumerate(meta["seeds"]):
            order = list(meta["variants"])
            k = 4*(i//2)
            order = order[k:]+order[:k]
            for v in (order if i%2==0 else order[::-1]):
                cv.fit(folder,ARCH,v,seed,data[0],data[1],factory=build_memory)


def main():
    data = seq.corpus("cuda")[0]
    sizes = check_start(data[0][:seq.BATCH,:-1])
    folder = seq.ROOT / "results" / f"memory_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True)
    meta = dict(config=seq.CONFIG, seeds=seq.SEEDS, batch=seq.BATCH, rates=cv.RATES, patience=cv.PATIENCE,
                step_pp=cv.ACC_STEP, step_loss=cv.LOSS_STEP, limit=cv.LIMIT, windows=[len(t) for t in data],
                variants=VARIANTS, archs=[ARCH], bytes={ARCH:sizes["plain"]},bytes_by_variant=sizes,
                gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                sha256=seq.DIGEST,source=seq.SOURCE,primary="acc",control="plain",fixed_v=0.8)
    (folder/"config.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(folder, sizes, flush=True)
    train(folder,data,meta)


if __name__=="__main__":
    main()
