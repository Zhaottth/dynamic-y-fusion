"""CPU 离线比较 11 种模型，查看混合模型最后一处输入的两层 Y。"""
from pathlib import Path
import argparse
import json

import torch
from budget_model import restore
from hybrid_y import build_hybrid,HYBRIDS
from predict_duel import predict


def folder():
    here=Path(__file__).resolve().parent
    if (here/"models"/"models.json").is_file():
        return here/"models"
    return max(p.parent for p in (here/"results").glob("hybrid_*/models/models.json"))


def load_model(name=None,location=None):
    directory=Path(location) if location else folder()
    m=json.loads((directory/"models.json").read_text(encoding="utf-8"))
    if m["family"]!="hybrid" or not m["folded"]:
        raise ValueError("请指定校准后的混合实验模型目录")
    name=name or m["default"]
    if name not in m["models"]:
        raise ValueError("可选模型为 "+"、".join(m["models"]))
    net=build_hybrid("hybrid",name,m["config"],0)
    restore(net,directory/m["models"][name]["file"])
    return net.eval(),m["alphabet"],name


@torch.inference_mode()
def show(name,location,text,top):
    model,alphabet,v=load_model(name,location)
    probs=predict(model,alphabet,text,top)
    print(f"{v:12s}","  ".join(f"{ch!r} {p:.2%}" for ch,p in probs))
    if v in HYBRIDS:
        x=torch.tensor([[alphabet.index(c) for c in text[-64:]]])
        _,ys=model(x,inspect=True)
        for i,y in enumerate(ys,1):
            print(f"  第 {i} 层 LSTM 系数", "  ".join(f"{u/2:.2%}" for u in y[0,-1].tolist()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="all")
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--top",type=int,default=5)
    parser.add_argument("--text",default="To be, or not to be")
    args=parser.parse_args()
    torch.set_num_threads(1)
    location=args.folder or folder()
    names=json.loads((location/"models.json").read_text(encoding="utf8"))["models"] if args.model=="all" else [args.model]
    print(repr(args.text[-64:]))
    for name in names:
        show(name,location,args.text,args.top)
