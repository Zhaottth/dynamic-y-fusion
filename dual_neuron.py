"""单个神经元、整层和 Transformer 的双输出实现。直接运行本文件查看两步手算。"""
import torch
from torch import nn
from torch.nn import functional as F

from sequence_model import CharModel


def gain(value):
    """固定函数。没有参数，不把 Y 注册成权重。"""
    return 2 * torch.sigmoid(value)


class DualNeuron(nn.Linear):
    """一行 W 对应一个神经元。接收 (x, y_in)，返回 (z, y_out)。"""
    def __init__(self, inputs=1, outputs=1, *, source):
        super().__init__(inputs, outputs)
        if source not in ("x", "z", "unit"):
            raise ValueError("source 应为 x 或 z。unit 是固定 Y=1 的检查用对照。")
        self.source = source

    def forward(self, x, y_in=None):
        # 输入端没有上游时，y_in 默认为 1。当前层不使用自己生成的 y_out。
        z = F.linear(x if y_in is None else x * y_in, self.weight, self.bias)
        if self.source == "x":
            # 只读原始 X。输入通道等权，绝不跨样本或位置求均值。
            y_out = gain(x).mean(dim=-1, keepdim=True).expand_as(z)
        elif self.source == "z":
            y_out = gain(z)
        else:
            y_out = torch.ones_like(z)
        return z, y_out


class PairBlock(nn.Module):
    """Q/K/V、注意力输出、两层前馈都由双输出神经元构成。"""
    def __init__(self, width, heads, source):
        super().__init__()
        self.heads = heads
        self.qkv = DualNeuron(width, 3*width, source=source)
        self.proj = DualNeuron(width, width, source=source)
        self.norm1 = nn.LayerNorm(width)
        self.ff = nn.ModuleList([DualNeuron(width, 4*width, source=source), nn.GELU(),
                                 DualNeuron(4*width, width, source=source)])
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, y_in=None):
        batch, steps, width = x.shape
        def heads(t):
            return t.reshape(batch, steps, 3, self.heads, width//self.heads).permute(2,0,3,1,4).unbind(0)

        z, y = self.qkv(x, y_in)
        q, k, v = heads(z)
        yq, yk, yv = heads(y)
        # Q、K 的下游是注意力打分。V 的两条输出经同一张因果注意力表传到输出投影。
        # 只算一次注意力，不给 Y 配独立的注意力参数。
        pair = F.scaled_dot_product_attention(q*yq, k*yk, torch.cat((v, yv), dim=-1),
                                              is_causal=True)
        z_attn, y_attn = pair.chunk(2, dim=-1)
        z, y = self.proj(z_attn.transpose(1, 2).reshape_as(x),
                         y_attn.transpose(1, 2).reshape_as(x))
        # 加法、归一化和激活作用于主信号。最新神经元的 Y 传给下一个线性层。
        h = self.norm1(x + z)
        z, y = self.ff[0](h, y)
        z, y = self.ff[2](self.ff[1](z), y)
        return self.norm2(h + z), y


class PairTransformer(nn.Module):
    """保留原版的全部 W、b、位置参数和归一化参数，Y 分支零参数。"""
    def __init__(self, source, vocab=65, width=96, length=64, heads=4):
        super().__init__()
        if width % heads:
            raise ValueError("宽度必须是注意力头数的整数倍")
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Parameter(torch.randn(1, length, width)*0.02)
        self.blocks = nn.ModuleList(PairBlock(width, heads, source) for _ in range(2))
        self.projections = nn.ModuleList(DualNeuron(width, out, source=source) for out in (width, vocab))

    def forward_pair(self, tokens):
        x = self.token(tokens) + self.position[:, :tokens.shape[1]]
        y = None
        for block, projection in zip(self.blocks, self.projections):
            x, y = block(x, y)
            x, y = projection(x, y)
        return x, y

    def forward(self, tokens):
        # 字符分类没有下一层。保留最终 Y 供 forward_pair 查看，不再乘回当前 logits。
        return self.forward_pair(tokens)[0]


def build_neuron(arch, variant, config, seed):
    if arch != "transformer":
        raise ValueError("本次只对照 Transformer")
    torch.manual_seed(seed)
    if variant == "plain":
        return CharModel(arch, "plain", **config)
    return PairTransformer(variant, **config)


@torch.no_grad()
def demo():
    for source in ("x", "z"):
        first = DualNeuron(source=source)
        second = DualNeuron(source=source)
        first.weight.fill_(2)
        first.bias.fill_(1)
        second.weight.fill_(3)
        second.bias.zero_()
        z1, y1 = first(torch.tensor([1.0]))
        z2, y2 = second(z1, y1)
        print(f"{source.upper()} 版，第一个神经元 (z, y) = ({z1.item():.6f}, {y1.item():.6f})，"
              f"第二个 (z, y) = ({z2.item():.6f}, {y2.item():.6f})")


if __name__ == "__main__":
    demo()
