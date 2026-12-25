"""使用已合并温度的模型，返回给定英文前缀之后的字符概率。离线推理只需要 PyTorch。"""
import argparse
import json
from pathlib import Path

import torch

from budget_model import restore
from context_head import build_context


def model_folder():
    here=Path(__file__).resolve().parent
    if (here/"models"/"models.json").exists():
        return here/"models"
    options=[p.parent for p in (here/"results").glob("ppl_*/models/models.json")]
    if not options:
        raise FileNotFoundError("没有已评分的模型，请指定包含 models.json 的目录。")
    return max(options)


def load_model(name=None,folder=None):
    folder=Path(folder) if folder else model_folder()
    data=json.loads((folder/"models.json").read_text(encoding="utf8"))
    if not data["folded"]:
        raise ValueError("需要已合并温度的模型")
    name=name or data["default"]
    if name not in data["models"]:
        raise ValueError("可用模型为 "+"、".join(data["models"]))
    info=data["models"][name]
    net=build_context("transformer",info["variant"],data["config"],0)
    restore(net,folder/info["file"])
    return net.eval(),data["alphabet"],name


@torch.inference_mode()
def predict(net,alphabet,text,top=5):
    if not text or not 1<=top<=len(alphabet):
        raise ValueError("需要非空英文输入，候选数量不能超过字符表大小。")
    text=text[-net.position.shape[1]:]
    tokens={ch:i for i,ch in enumerate(alphabet)}
    missing=set(text)-tokens.keys()
    if missing:
        raise ValueError("这些字符不在训练字符表中 "+repr("".join(sorted(missing))))
    x=torch.tensor([[tokens[ch] for ch in text]],device=net.position.device)
    probs=net(x)[0,-1].softmax(-1)
    vals,ids=probs.topk(top)
    return [(alphabet[k],p) for k,p in zip(ids.tolist(),vals.tolist())]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--model",help="例如 delta_drop、plain_drop 或 a_drop")
    parser.add_argument("--text",default="To be, or not to be")
    parser.add_argument("--top",type=int,default=5)
    args=parser.parse_args()
    torch.set_num_threads(1)
    net,alphabet,name=load_model(args.model,args.folder)
    print(name,repr(args.text[-net.position.shape[1]:]))
    for char,p in predict(net,alphabet,args.text,args.top):
        print(f"{char!r:6s} {p:.2%}")
