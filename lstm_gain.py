"""等参数量的两层 LSTM 与 Transformer，Y 调节每层向下游传出的信息。"""
import torch
from torch import nn
from torch.nn import functional as F

from context_head import build_context,DROP

TRANSFORMERS=("plain_drop","scale_drop","a_drop")
LSTMS=("lstm","cell","group","whole")
VARIANTS=TRANSFORMERS+LSTMS
DIMS=(128,112,96,128)  # 字符嵌入、第一层隐藏、层间投影、第二层隐藏


def gain(h,u,rule):
    """对每个位置计算。group 和 whole 共用按组点积的公式。"""
    if rule=="lstm":
        return torch.ones_like(h)
    z=h*u
    if rule=="cell":
        return 1+torch.tanh(z)
    if rule not in ("group","whole"):
        raise ValueError(rule)
    n=4 if rule=="group" else 1
    pieces=z.unflatten(-1,(n,-1))
    return (1+torch.tanh(pieces.sum(-1,keepdim=True))).expand_as(pieces).flatten(-2)


def slope(layer):
    # LSTM 的两个偏置原本只通过和进入四个门。取输入门那段的差来学习 U。
    w=layer.hidden_size
    return (layer.bias_ih_l0[:w]-layer.bias_hh_l0[:w])*0.5


class GainLSTM(nn.Module):
    def __init__(self,rule,vocab=65,dims=DIMS):
        super().__init__()
        if rule not in LSTMS:
            raise ValueError(rule)
        e,h,d,k=dims
        self.rule=rule
        self.token=nn.Embedding(vocab,e)
        self.blocks=nn.ModuleList([nn.LSTM(e,h,batch_first=True),nn.LSTM(d,k,batch_first=True)])
        self.projections=nn.ModuleList([nn.Linear(h,d),nn.Linear(k,vocab)])
        with torch.no_grad():
            for layer in self.blocks:
                w=layer.hidden_size
                a,b=layer.bias_ih_l0[:w],layer.bias_hh_l0[:w]
                avg=(a+b)*.5
                a.copy_(avg)
                b.copy_(avg)

    def run(self,tokens,inspect=False):
        x=self.token(tokens)
        ys=[]
        for layer,proj in zip(self.blocks,self.projections):
            h,_=layer(x)
            if self.rule!="lstm":
                y=gain(h,slope(layer),self.rule)
                h=h*y
                if inspect:
                    ys.append(y)
            elif inspect:
                ys.append(torch.ones_like(h))
            x=proj(F.dropout(h,p=DROP,training=self.training))
        if inspect:
            return x,ys
        return x

    def forward(self,tokens):
        return self.run(tokens)


def build_duel(arch,v,config,seed):
    if v in TRANSFORMERS:
        return build_context("transformer",v,config,seed)
    torch.manual_seed(seed)
    return GainLSTM(v,config["vocab"])
