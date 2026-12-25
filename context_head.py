"""控制每个注意力头对当前位置写入的上下文变化量，保持模型参数总数不变。"""
import torch
from torch import nn
from torch.nn import functional as F

from memory_neuron import MemoryModel
from sequence_model import CharModel

VARIANTS=("plain","delta","a","plain_drop","delta_drop","scale_drop","a_drop")
DROP=.10


class ContextBlock(nn.Module):
    def __init__(self,base,kind):
        super().__init__()
        self.kind=kind
        self.heads=base.heads
        self.qkv=base.qkv
        self.proj=base.proj
        self.norm1=base.norm1
        self.norm2=base.norm2
        self.ff=base.ff
        # 在原版中给所有 K 加同一向量只会给每行注意力打分加一个常数。
        # 复用这段参数作为 U。计算 K 时显式去掉它，避免额外参数。
        with torch.no_grad():
            self.qkv.bias.chunk(3)[1].zero_()

    def attend(self,x):
        b,t,w=x.shape
        d=w//self.heads
        bq,u,bv=self.qkv.bias.chunk(3)
        bias=torch.cat((bq,torch.zeros_like(u),bv))
        states=F.linear(x,self.qkv.weight,bias)
        q,k,v=states.view(b,t,3,self.heads,d).permute(2,0,3,1,4).unbind()
        h=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        # 每个头、每个位置用一个标量。直接计算 Y-1，零初始化时无扰动。
        offset=torch.tanh((q*u.view(1,self.heads,1,d)).sum(-1,keepdim=True))
        delta=h-v if self.kind=="delta" else h
        return h+offset*delta,1+offset

    def forward(self,x):
        out,_=self.attend(x)
        mixed=out.transpose(1,2).reshape_as(x)
        h=self.norm1(x+self.proj(mixed))
        return self.norm2(h+self.ff(h))


def _drop_residual_branch(module,args,out):
    return F.dropout(out,p=DROP,training=module.training)


def build_context(arch,variant,config,seed):
    if arch!="transformer" or variant not in VARIANTS:
        raise ValueError((arch,variant))
    kind=variant.removesuffix("_drop")
    torch.manual_seed(seed)
    model=MemoryModel("match_current",**config) if kind=="a" else CharModel(arch,"plain",**config)
    if kind in ("delta","scale"):
        model.blocks=nn.ModuleList(ContextBlock(b,kind) for b in model.blocks)
    if variant.endswith("_drop"):
        for block in model.blocks:
            # 两个残差分支在相加前做 Dropout。跳连本身保持不变。
            block.proj.register_forward_hook(_drop_residual_branch)
            block.ff[2].register_forward_hook(_drop_residual_branch)
    return model
