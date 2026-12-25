"""两层因果字符模型。普通版与 A/B/C 共用层间投影和字符输出层。"""
import torch
from torch import nn
from torch.nn import functional as F

from model import DualLinear, Gain, SharedGain

ARCHS = ("rnn", "lstm", "transformer")
MODES = ("plain", "dynamic", "shared", "split")


class CausalBlock(nn.Module):
    """因果自注意力、残差、后置归一化和前馈层。"""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3*width)
        self.proj = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        batch, steps, width = x.shape
        qkv = self.qkv(x).reshape(batch, steps, 3, self.heads, width//self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = self.norm1(x + self.proj(attn.transpose(1, 2).reshape(batch, steps, width)))
        return self.norm2(x + self.ff(x))


class CharModel(nn.Module):
    def __init__(self, arch, mode, vocab=65, width=96, length=64, heads=4):
        super().__init__()
        if arch not in ARCHS or mode not in MODES or width % heads:
            raise ValueError("请检查网络类型、调节方式和注意力头数")
        self.arch = arch
        self.mode = mode
        self.token = nn.Embedding(vocab, width)
        if arch == "transformer":
            self.position = nn.Parameter(torch.randn(1, length, width)*0.02)
            self.blocks = nn.ModuleList(CausalBlock(width, heads) for _ in range(2))
        else:
            rnn = nn.RNN if arch == "rnn" else nn.LSTM
            self.blocks = nn.ModuleList(rnn(width, width, batch_first=True) for _ in range(2))
        # 显式的层间投影让三种架构在同一位置接受调节，循环矩阵、注意力和偏置不调节。
        self.projections = nn.ModuleList(DualLinear(width, out, split=mode == "split")
                                         for out in (width, vocab))
        self.gains = nn.ModuleList()
        if mode != "plain":
            for _ in self.blocks:
                gate = SharedGain(width) if mode == "shared" else Gain(width)
                self.gains.append(gate)

    def forward(self, tokens):
        x = self.token(tokens)
        if self.arch == "transformer":
            x = x + self.position[:, :tokens.shape[1]]
        for i, block in enumerate(self.blocks):
            h = block(x) if self.arch == "transformer" else block(x)[0]
            # 仅从当前位置可见的隐藏状态生成 Y，禁止跨时间、跨样本汇总。
            y = self.gains[i](h, 1.) if self.gains else None
            x = self.projections[i](h, y)
        return x
