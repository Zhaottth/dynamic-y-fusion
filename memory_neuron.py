"""在原版 Transformer 的九处隐藏输出上，为每个通道配独立的 U 或 U、V。"""
import torch
from torch import nn
from torch.nn import functional as F
from memory_scan import scan
from sequence_model import CharModel

RULES = ("current", "lag", "recurrent", "fixed")
VARIANTS = ("plain", *RULES, *("match_"+r for r in RULES))


class MemoryGain(nn.Module):
    def __init__(self, width, rule):
        super().__init__()
        if rule not in RULES:
            raise ValueError(rule)
        self.rule = rule
        self.u = nn.Parameter(torch.zeros(width))
        if rule == "recurrent":
            self.v = nn.Parameter(torch.zeros(width))
        elif rule == "fixed":
            self.register_buffer("v", torch.full((width,), 0.8),persistent=False)

    def forward(self, x):
        if self.rule == "current":
            return 1 + torch.tanh(x * self.u)
        if self.rule == "lag":
            return 1 + F.pad(torch.tanh(x[:, :-1] * self.u), (0,0,1,0))
        if self.rule in ("recurrent","fixed"):
            return 1 + scan(x,self.u,self.v)
        if self.rule == "off":
            return torch.ones_like(x)
        raise ValueError(self.rule)


class ReducedLinear(nn.Module):
    """每行按固定间距去掉 k 个连接。不存储、不更新这些权重。"""
    def __init__(self, layer, k):
        super().__init__()
        n,m = layer.weight.shape
        assert 0 < k < m
        cols = torch.arange(m)
        drop = (torch.arange(n)[:,None] + (torch.arange(k) * m // k)) % m
        keep = torch.ones(n,m,dtype=torch.bool).scatter_(1,drop,False)
        indices = cols.expand(n,m)[keep].reshape(n,m-k)
        self.register_buffer("indices",indices,persistent=False)
        self.values = nn.Parameter(layer.weight.detach().gather(1,indices))
        self.bias = layer.bias
        self.shape = (n,m)

    def forward(self,x):
        w = self.values.new_zeros(self.shape).scatter(1,self.indices,self.values)
        return F.linear(x,w,self.bias)


class MemoryModel(CharModel):
    """每次前向从全 1 的 Y 开始，记忆仅沿同一批内各窗口的时间轴传播。"""
    def __init__(self, variant, width=96, **config):
        super().__init__("transformer","plain",width=width,**config)
        rule = variant.removeprefix("match_")
        for _ in self.blocks:
            # Q/K/V、注意力残差归一化输出、GELU 输出、前馈残差归一化输出。
            self.gains.extend(MemoryGain(m*width,rule) for m in (3,1,4,1))
        self.gains.append(MemoryGain(width,rule))  # 第一层与第二层之间的投影
        if variant.startswith("match_"):
            total = 38 if rule=="recurrent" else 19
            for block,k in zip(self.blocks,(total//2,total-total//2)):
                block.ff[2] = ReducedLinear(block.ff[2],k)

    def forward(self,tokens):
        b,t = tokens.shape
        x = self.token(tokens) + self.position[:,:t]
        w = x.shape[-1]
        for i,block in enumerate(self.blocks):
            j = i*4
            a = block.qkv(x)
            a = a * self.gains[j](a)
            q,k,v = a.reshape(b,t,3,block.heads,w//block.heads).permute(2,0,3,1,4).unbind(0)
            attn = F.scaled_dot_product_attention(q,k,v,is_causal=True)
            h = block.norm1(x + block.proj(attn.transpose(1,2).reshape(b,t,w)))
            hidden = block.ff[1](block.ff[0](h * self.gains[j+1](h)))
            z = block.norm2(h + block.ff[2](hidden * self.gains[j+2](hidden)))
            x = self.projections[i](z,self.gains[j+3](z))
            if i==0:
                x = x * self.gains[8](x)
        return x


def build_memory(arch,variant,config,seed):
    if arch != "transformer" or variant not in VARIANTS:
        raise ValueError((arch,variant))
    torch.manual_seed(seed)
    if variant=="plain":
        return CharModel(arch,"plain",**config)
    return MemoryModel(variant,**config)
