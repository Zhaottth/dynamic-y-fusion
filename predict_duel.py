"""加载已校准的 LSTM / Transformer，对同一个前缀预测下一个字符。"""
from pathlib import Path
import argparse
import json

import torch
from budget_model import restore
from lstm_gain import build_duel


def folder():
    here=Path(__file__).resolve().parent
    if (here/"models"/"models.json").is_file():
        return here/"models"
    return max(p.parent for p in (here/"results").glob("duel_*/models/models.json"))


def load_model(name=None,location=None):
    directory=Path(location) if location else folder()
    manifest=json.loads((directory/"models.json").read_text(encoding="utf-8"))
    if manifest["family"]!="duel" or not manifest["folded"]:
        raise ValueError("请指定校准后的 LSTM 对照实验模型目录")
    name=name or manifest["default"]
    if name not in manifest["models"]:
        raise ValueError("可选模型为 "+"、".join(manifest["models"]))
    net=build_duel("duel",name,manifest["config"],0)
    restore(net,directory/manifest["models"][name]["file"])
    return net.eval(),manifest["alphabet"],name


@torch.inference_mode()
def predict(net,alphabet,text,top=5):
    if not text or not 1<=top<=len(alphabet):
        raise ValueError("请输入非空英文，候选数至少为 1 且不超过字符表大小")
    text=text[-64:]
    codes={c:i for i,c in enumerate(alphabet)}
    if set(text)-codes.keys():
        raise ValueError("训练集不含这些字符 "+repr("".join(sorted(set(text)-codes.keys()))))
    x=torch.tensor([[codes[c] for c in text]],device=net.token.weight.device)
    probs=net(x)[0,-1].softmax(dim=-1)
    vals,ids=probs.topk(top)
    return [(alphabet[k],v) for k,v in zip(ids.tolist(),vals.tolist())]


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
    for v in names:
        model,alphabet,name=load_model(v,location)
        probs=predict(model,alphabet,args.text,args.top)
        print(f"{name:12s}","  ".join(f"{ch!r} {p:.2%}" for ch,p in probs))
