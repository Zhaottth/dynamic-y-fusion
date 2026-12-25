"""C 的等参数版本与无填充 FP32 权重存取。"""
from pathlib import Path

import torch
from torch import nn

from model import split_linear
from sequence_model import CharModel


class CompactBridge(nn.Module):
    """第 i 行去掉 i、i+1、i+2、i+3 四列（循环），其余位置都是可训练权重。"""
    def __init__(self, source):
        super().__init__()
        n = source.in_features
        assert n == source.out_features and n > 4
        cols = torch.arange(n)
        keep = (cols[None, :] - cols[:, None]) % n >= 4
        indices = cols.expand(n, n)[keep].reshape(n, n-4)
        self.register_buffer("indices", indices, persistent=False)
        self.values = nn.Parameter(source.weight.detach().gather(1, indices))
        self.bias = source.bias

    def forward(self, x, y):
        n = self.values.size(0)
        w = self.values.new_zeros(n, n).scatter(1, self.indices, self.values)
        return split_linear(x, y, w, self.bias)


def build(arch, variant, config, seed):
    if variant not in ("plain", "split", "compact"):
        raise ValueError(variant)
    torch.manual_seed(seed)
    net = CharModel(arch, "plain" if variant == "plain" else "split", **config)
    if variant == "compact":
        net.projections[0] = CompactBridge(net.projections[0])
    return net


def weight_bytes(net):
    return sum(p.numel()*p.element_size() for p in net.parameters())


def export(net, path):
    """按模型参数顺序保存原始 FP32 浮点数。结构由 config.json 和确定性代码给出。"""
    with Path(path).open("wb") as f:
        for p in net.parameters():
            assert p.dtype == torch.float32
            f.write(p.detach().cpu().contiguous().numpy().tobytes())
    assert Path(path).stat().st_size == weight_bytes(net)


@torch.no_grad()
def restore(net, path):
    if Path(path).stat().st_size != weight_bytes(net):
        raise ValueError("权重大小与指定的网络不符")
    data = torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.float32)
    offset = 0
    for p in net.parameters():
        p.copy_(data[offset:offset+p.numel()].view_as(p))
        offset += p.numel()
    return net
