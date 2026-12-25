"""按深度传递 (Z,Y)。每次从嵌入和全 1 的 Y 开始，不跨样本保留状态。"""
import torch
from torch import nn
from torch.nn import functional as F

from sequence_model import CharModel

EPS = 1e-6
RULES = ("unit", "agreement", "energy", "history")


def next_gain(rule, old, update, new, previous, *, groups=1):
    """old 和 previous 是同一条残差支路的 Z、Y，update 是本次线性变换 D。"""
    if rule == "unit":
        return torch.ones_like(new)
    if rule == "agreement":
        return 1 + (2 * old * update) / (old.square() + update.square() + EPS)
    if rule == "energy":
        # 每个位置独立计算，融合投影里的 Q、K、V 各自是一组。
        power = new.unflatten(-1, (groups, -1)).square()
        average = power.mean(dim=-1, keepdim=True)
        return (1 + (power - average) / (power + average + EPS)).flatten(-2)
    if rule == "history":
        return (previous + (new - old) / (new.abs() + old.abs() + EPS)).clamp(0, 2)
    raise ValueError(rule)


class StateLinear(nn.Linear):
    """输入信号、输入增益以及要更新的旧状态。输出 (Z新,Y新)。"""
    def __init__(self, inputs, outputs, rule, groups=1):
        super().__init__(inputs, outputs)
        self.rule = rule
        self.groups = groups

    def forward(self, x, y_in, old, previous):
        # 保留原版偏置，相当于多一个输入恒为 1 的连接。
        update = F.linear(x * y_in, self.weight, self.bias)
        new = old + update
        return new, next_gain(self.rule, old, update, new, previous, groups=self.groups)


class StateBlock(nn.Module):
    def __init__(self, width, heads, rule):
        super().__init__()
        self.heads = heads
        self.qkv = StateLinear(width, 3*width, rule, groups=3)
        self.proj = StateLinear(width, width, rule)
        self.norm1 = nn.LayerNorm(width)
        self.ff = nn.ModuleList([StateLinear(width, 4*width, rule), nn.GELU(),
                                 StateLinear(4*width, width, rule)])
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, y):
        b, t, w = x.shape
        def heads(a):
            return a.reshape(b,t,3,self.heads,w//self.heads).permute(2,0,3,1,4).unbind(0)

        # 同一输入分别给 Q、K、V。扩宽时各组沿用原通道的旧状态。
        zqkv, yqkv = self.qkv(x, y, x.repeat(1,1,3), y.repeat(1,1,3))
        q,k,v = heads(zqkv)
        yq,yk,yv = heads(yqkv)
        # 前两路增益调节注意力分数。V 的 Z 与 Y 通过同一因果注意力表。
        pair = F.scaled_dot_product_attention(q*yq, k*yk, torch.cat((v,yv), -1), is_causal=True)
        value, gain = pair.chunk(2, dim=-1)
        # 原有的两次残差加法已包含在 StateLinear 中，归一化前不再加第二次。
        z1, y1 = self.proj(value.transpose(1,2).reshape_as(x), gain.transpose(1,2).reshape_as(x), x, y)
        h = self.norm1(z1)
        wide, yw = self.ff[0](h, y1, h.repeat(1,1,4), y1.repeat(1,1,4))
        z2, y2 = self.ff[2](self.ff[1](wide), yw, h, y1)
        return self.norm2(z2), y2


class StateTransformer(nn.Module):
    def __init__(self, rule, vocab=65, width=96, length=64, heads=4):
        super().__init__()
        if rule not in RULES or width % heads:
            raise ValueError("未知调节规则或宽度与头数不匹配")
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Parameter(torch.randn(1, length, width)*0.02)
        self.blocks = nn.ModuleList(StateBlock(width, heads, rule) for _ in range(2))
        self.projections = nn.ModuleList(StateLinear(width, out, rule) for out in (width, vocab))

    def forward_pair(self, tokens):
        x = self.token(tokens) + self.position[:, :tokens.shape[1]]
        y = torch.ones_like(x)
        z, y = self.blocks[0](x, y)
        z, y = self.projections[0](z, y, z, y)
        z, y = self.blocks[1](z, y)
        # 字符类别空间没有上游同名通道，旧状态从 (0,1) 开始。
        return self.projections[1](z, y, z.new_zeros(()), z.new_ones(()))

    def forward(self, tokens):
        return self.forward_pair(tokens)[0]


def build_state(arch, variant, config, seed):
    if arch != "transformer":
        raise ValueError(arch)
    torch.manual_seed(seed)
    if variant == "plain":
        return CharModel(arch, "plain", **config)
    return StateTransformer(variant, **config)
