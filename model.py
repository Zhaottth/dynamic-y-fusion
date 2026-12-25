r"""双权重模型。运行方式：在项目目录执行 .\.venv\Scripts\python.exe model.py 看手算示例。
训练请用 train.py。先看 DualLinear.forward，再看 DualMLP.forward 中 x、y 的传递。
"""

import torch
from torch import nn
from torch.nn import functional as F


MIN_GAIN = 0.25  # C 的除法最多放大到 4 倍，防止分母接近 0。


def split_linear(x, y, weight, bias):
    """C：前半输出接收 x*y，后半接收 x/y。每行权重只参与一次计算。"""
    cut = (weight.shape[0] + 1) // 2
    y = y.clamp_min(MIN_GAIN)
    mul = F.linear(x * y, weight[:cut], bias[:cut])
    if cut == weight.shape[0]:
        return mul
    div = F.linear(x / y, weight[cut:], bias[cut:])
    return torch.cat((mul, div), dim=-1)


class DualLinear(nn.Linear):
    """一条连接的公式为 z = w * y * x + b，多输入时对乘积求和后只加一次 b。"""

    def __init__(self, inputs, outputs, *, independent=False, split=False):
        # inputs 是输入特征数，outputs 是输出神经元数，父类创建 W 和 b。
        super().__init__(inputs, outputs)
        # independent=True 时每条连接额外拥有一个可训练的 y，初值为 1。
        # 默认模式的 y 来自前一层，不能把每个样本的临时计算结果注册为模型参数。
        self.y = nn.Parameter(torch.ones_like(self.weight)) if independent else None
        self.split = split

    def forward(self, x, y=None):
        if self.y is not None:
            # 独立双参数版。W 和 Y 都是 [输出数, 输入数]，* 表示对应位置相乘。
            return F.linear(x, self.weight * self.y, self.bias)

        # 首层和普通网络省略乘 1。B 的 y 最后一维是 1，会自动广播。
        if y is None:
            return F.linear(x, self.weight, self.bias)
        if self.split:
            return split_linear(x, y, self.weight, self.bias)
        # F.linear 会完成矩阵乘法和加偏置，即 (x * y) @ W.T + b。
        # 先乘 x 和 y，可以避免为每个样本分别构造一整张 W 矩阵。
        z = F.linear(x * y, self.weight, self.bias)
        return z


class SharedGain(nn.Module):
    """B：每个样本用整层 z 算一个 y，同一批的不同样本互不影响。"""

    def __init__(self, width):
        super().__init__()
        self.a = nn.Parameter(torch.zeros(1, width))
        self.c = nn.Parameter(torch.zeros(1))
        self.use_sum = False  # 可在推理时改用逐元素乘法后求和，减小某些 GPU 上的临时工作区。

    def forward(self, z, previous):
        if self.use_sum:
            return 2 * torch.sigmoid((z * self.a[0]).sum(-1, keepdim=True) + self.c)
        return 2 * torch.sigmoid(F.linear(z, self.a, self.c))


class Gain(nn.Module):
    """用激活前的 z 计算下一层的 y，每个隐藏神经元有自己的调节参数。"""

    def __init__(self, width, carry=False):
        super().__init__()
        # a 是斜率，c 是偏移。初值都设为 0，保证起步时 2 * sigmoid(0) = 1。
        # 不同神经元的 z 和梯度一般不同，所以训练后 y 可以不同。
        self.a = nn.Parameter(torch.zeros(width))
        self.c = nn.Parameter(torch.zeros(width))
        self.carry = carry  # True 时让旧 y 也参与下一层的计算，只在等宽隐藏层间传递。
        if carry:
            self.d = nn.Parameter(torch.zeros(width))  # 第二个门的斜率
            self.e = nn.Parameter(torch.zeros(width))  # 第二个门的偏移

    def forward(self, z, previous):
        u = torch.sigmoid(self.a * z + self.c)
        if not self.carry:
            return 2 * u  # 默认 g(z)，y 小于 1 时减弱，大于 1 时放大。
        # 之前实验的跨层版。第一层的 previous 是标量 1，能适配任意输入宽度。
        v = torch.sigmoid(self.d * z + self.e)
        return 2 * u + (1 - u - v) * previous


class DualMLP(nn.Module):
    """A、B、C 分别是 dynamic、shared、split。另有 carry、static、plain。"""

    def __init__(self, inputs, classes, width=64, depth=2, mode="dynamic", activation="relu"):
        super().__init__()
        if mode not in ("dynamic", "shared", "split", "carry", "static", "plain"):
            raise ValueError("未知的模型模式")
        if min(inputs, width, depth) < 1 or classes < 2:
            raise ValueError("输入数、宽度、隐藏层数必须为正，分类数至少为 2")
        self.mode = mode
        # 隐藏层等宽，便于观察同一位置的 y 怎样逐层变化。建议先用 2 层，每层 64 个神经元。
        sizes = [inputs] + [width] * depth + [classes]
        self.layers = nn.ModuleList(
            DualLinear(i, o, independent=(mode == "static"), split=(mode == "split"))
            for i, o in zip(sizes, sizes[1:])
        )
        # 只有中间层需要生成下一层的 y。输出层直接给分类分数。
        self.gains = nn.ModuleList()
        if mode == "shared":
            self.gains.extend(SharedGain(width) for _ in range(depth))
        elif mode in ("dynamic", "split", "carry"):
            self.gains.extend(Gain(width, carry=(mode == "carry")) for _ in range(depth))
        # f 控制信号 x，g 控制调节系数 y，两者都从同一个 z 出发。
        self.f = {"relu": F.relu, "gelu": F.gelu, "silu": F.silu, "tanh": torch.tanh}[activation]

    def forward(self, x, *, show_y=False):
        # 每次前向传播都从 1 开始，上一批样本的 y 不会流入下一批。
        y = 1.0
        for i, layer in enumerate(self.layers):
            z = layer(x, y if i and self.gains else None)
            if i == len(self.layers) - 1:
                return z  # 交叉熵内部会处理 softmax，这里保留原始分数。
            x = self.f(z)  # 主分支，用激活函数生成下一层的输入。
            if self.gains:
                y = self.gains[i](z, y)  # 调节分支，保留计算图，反向传播能更新 g。
                if show_y:
                    used = y.clamp_min(MIN_GAIN) if self.mode == "split" else y
                    print(f"第 {i+1} 个隐藏层使用的 y（首条样本，最多 6 个）", used[0, :6].detach().cpu().tolist())


if __name__ == "__main__":
    # 单神经元示例。改下面四个数，再运行本文件，可以手算检查输出。
    layer = DualLinear(1, 1)
    with torch.no_grad():  # 只演示计算，不记录训练梯度。
        layer.weight.fill_(2.0)  # w
        layer.bias.fill_(1.0)    # b
        x = torch.tensor([[3.0]])  # 输入特征
        y = torch.tensor([[0.5]])  # 上一层给出的调节系数
        print("z = 2 × 0.5 × 3 + 1 =", layer(x, y).item())
