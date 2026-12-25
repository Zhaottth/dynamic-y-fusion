"""固定输入的 CUDA Graph 计时诊断。缓存只对该输入有效，不用于日常推理。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import statistics
from time import perf_counter_ns
from unittest.mock import patch

import torch
from fast_hybrid import GraphRunner
from predict_hybrid import load_model,folder

CASES=("transformer","full","memory_branch","attention_branch","gain")


@torch.inference_mode()
def run(directory,repeats=11,calls=256):
    hybrid,alphabet,_=load_model("dynamic",directory)
    transformer,other,_=load_model("plain_drop",directory)
    assert alphabet==other
    hybrid.cuda()
    transformer.cuda()
    prefix=("To be, or not to be, that is the question. "*2)[:64]
    tokens=torch.tensor([[alphabet.index(c) for c in prefix]],device="cuda")
    # 按真实前向顺序保存两层中间值。每个版本只复用一种结果。
    x=hybrid.token(tokens)+hybrid.position
    cache=[]
    for block in hybrid.blocks:
        mem,att=block.branches(x)
        cache.append(dict(memory_branch=mem,attention_branch=att,gain=block.gain(mem,att)))
        x=block(x)
    target=hybrid(tokens)
    graphs={}
    for kind in CASES:
        net=transformer if kind=="transformer" else hybrid
        with ExitStack() as stack:
            if kind not in ("transformer","full"):
                for block,parts in zip(hybrid.blocks,cache):
                    stack.enter_context(patch.object(block,kind,lambda *args,val=parts[kind]:val))
            runner=GraphRunner(net)
        check=transformer(tokens) if kind=="transformer" else target
        torch.testing.assert_close(runner(tokens),check,atol=0,rtol=0)
        graphs[kind]=runner
    rows=[]
    for i in range(repeats):
        order=CASES[i%len(CASES):]+CASES[:i%len(CASES)]
        row=dict(repeat=i+1)
        for key in (order if i%2==0 else order[::-1]):
            call=graphs[key]
            for _ in range(20):
                call(tokens)
            torch.cuda.synchronize()
            start=perf_counter_ns()
            for _ in range(calls):
                call(tokens)
            torch.cuda.synchronize()
            row[key]=(perf_counter_ns()-start)/1000/calls
        rows.append(row)
    meta=json.loads((directory/"models.json").read_text(encoding="utf8"))
    return dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,
                calls=calls,repeat_count=repeats,prefix=prefix,units="us",
                seeds={k:meta["models"][k]["seed"] for k in ("dynamic","plain_drop")},
                medians={k:statistics.median(row[k] for row in rows) for k in CASES},
                saved_us={k:statistics.median(row["full"]-row[k] for row in rows) for k in CASES[2:]},
                rows=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--save",type=Path)
    args=parser.parse_args()
    result=run(args.models or folder())
    if args.save:
        args.save.parent.mkdir(parents=True,exist_ok=True)
        args.save.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result["medians"])
    print("逐轮配对节省时间的中位数（微秒）",result["saved_us"])
