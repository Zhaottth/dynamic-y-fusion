"""使用方法：在本项目终端运行 python -m unittest -v test_model。只用小张量，无须下载数据。"""
import unittest
import torch
from torch.nn import functional as F

from model import DualLinear, DualMLP, Gain, MIN_GAIN


class TestDualWeight(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)  # 固定随机数，便于每次复查。

    def test_formula_and_gradients(self):
        # 一条连接。z = 2 × 0.5 × 3 + 1，手算四个偏导数，再与自动微分逐项对照。
        layer = DualLinear(1, 1)
        with torch.no_grad():
            layer.weight.fill_(2)
            layer.bias.fill_(1)
        x = torch.tensor([[3.0]], requires_grad=True)
        y = torch.tensor([[0.5]], requires_grad=True)
        z = layer(x, y)
        self.assertEqual(z.item(), 4.0)
        z.backward()
        self.assertEqual(layer.weight.grad.item(), 1.5)
        self.assertEqual(y.grad.item(), 6.0)
        self.assertEqual(x.grad.item(), 1.0)
        self.assertEqual(layer.bias.grad.item(), 1.0)

    def test_bias_only_once(self):
        # 两个样本各有三个输入。逐项相乘后求和，最后才加一次偏置。
        layer = DualLinear(3, 2)
        x, y = torch.randn(2, 3), torch.randn(2, 3)
        expected = (layer.weight[None] * y[:, None] * x[:, None]).sum(-1) + layer.bias
        torch.testing.assert_close(layer(x, y), expected)

    def test_same_initial_output(self):
        # 各模型的主干用同一种子，y 初始为 1 时预测应一致。
        x = torch.randn(8, 4)
        outputs = []
        for mode in ("plain", "dynamic", "static", "carry", "shared", "split"):
            torch.manual_seed(11)
            outputs.append(DualMLP(4, 3, mode=mode)(x))
        for output in outputs[1:]:
            torch.testing.assert_close(outputs[0], output)

    def test_two_independent_weights(self):
        # 静态版需要为 W 和 Y 都算梯度，同时验证合并成一个有效权重时结果相同。
        layer = DualLinear(3, 2, independent=True)
        x = torch.randn(4, 3)
        with torch.no_grad():
            layer.y.uniform_(0.1, 1.9)
        out = layer(x)
        torch.testing.assert_close(out, x @ (layer.weight * layer.y).T + layer.bias)
        out.sum().backward()
        for p in (layer.weight, layer.y):
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_dynamic_path(self):
        # 训练一步后，确认 g 的参数获得了梯度，同时检查 y 取自未激活的 z。
        model = DualMLP(4, 3, width=8, depth=2, activation="gelu")
        x = torch.randn(5, 4)
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        F.cross_entropy(model(x), torch.tensor([0, 2, 1, 2, 0])).backward()
        for param in model.gains.parameters():
            self.assertGreater(param.grad.abs().sum().item(), 0)
        opt.step()
        z = model.layers[0](x)
        y = model.gains[0](z, 1.0)
        self.assertFalse(torch.allclose(y[0], y[1]))
        for i in (1, 2):
            z = F.linear(F.gelu(z) * y, model.layers[i].weight, model.layers[i].bias)
            if i == 1:
                y = model.gains[1](z, y)
        torch.testing.assert_close(model(x), z)
        torch.testing.assert_close(model(x[:1]), z[:1])  # 改批次大小不应改变首个样本。

    def test_shared_one_scalar_per_sample(self):
        net = DualMLP(4, 3, width=7, mode="shared")
        x = torch.randn(6, 4)
        with torch.no_grad():
            for p in net.gains.parameters():
                p.uniform_(-0.5, 0.5)
        z = net.layers[0](x)
        for gain, layer in zip(net.gains, net.layers[1:]):
            y = gain(z, 1.0)
            self.assertEqual(y.shape, (len(x), 1))
            self.assertGreater(y.std().item(), 0)
            z = (F.relu(z) @ layer.weight.T) * y + layer.bias
        torch.testing.assert_close(net(x), z)
        torch.testing.assert_close(net(x[:1]), z[:1])
        for gain in net.gains:
            gain.use_sum = True
        torch.testing.assert_close(net(x), z)
        torch.testing.assert_close(net(x[0]), z[0])

    def test_split_against_explicit_weights(self):
        # 逐个样本显式构造 W'，同时检查奇数输出、偏置、分母保护以及梯度。
        for n in (1, 4, 5):
            layer = DualLinear(3, n, split=True).double()
            x = torch.randn(2, 3, dtype=torch.double, requires_grad=True)
            y = torch.tensor([[0.0, 1.5, 0.7], [0.3, 1.3, 1.1]], dtype=torch.double, requires_grad=True)
            before = layer.weight.detach().clone()
            out = layer(x, y)
            rows = []
            for h, g in zip(x, y.clamp_min(MIN_GAIN)):
                w = torch.stack([row*g if k < (n+1)//2 else row/g
                                 for k, row in enumerate(layer.weight)])
                rows.append(w @ h + layer.bias)
            ref = torch.stack(rows)
            torch.testing.assert_close(out, ref)
            params = (x, y, layer.weight, layer.bias)
            actual = torch.autograd.grad(out.square().sum(), params)
            expected = torch.autograd.grad(ref.square().sum(), params)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b)
                self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(layer.weight, before, rtol=0, atol=0)

    def test_split_uses_previous_neuron(self):
        net = DualMLP(4, 5, width=7, mode="split")
        with torch.no_grad():
            for p in net.gains.parameters():
                p.normal_()
        x = torch.randn(6, 4)
        z = F.linear(x, net.layers[0].weight, net.layers[0].bias)
        for g, layer in zip(net.gains, net.layers[1:]):
            y = (2 * torch.sigmoid(g.a*z + g.c)).clamp_min(MIN_GAIN)
            cut = (layer.out_features+1)//2
            u = F.linear(F.relu(z)*y, layer.weight, layer.bias)
            v = F.linear(F.relu(z)/y, layer.weight, layer.bias)
            z = torch.cat([u[:, :cut], v[:, cut:]], dim=1)
        torch.testing.assert_close(net(x), z)
        torch.testing.assert_close(net(x.flip(0)), z.flip(0))

    def test_cross_layer(self):
        # 旧 y 的影响只在跨层版出现，取不同的开关值防止旧 y 的系数刚好为零。
        gate = Gain(3, carry=True)
        with torch.no_grad():
            gate.c.fill_(0.8)
            gate.e.fill_(0.3)
        z, previous = torch.randn(4, 3), torch.rand(4, 3)
        u, v = torch.sigmoid(gate.c), torch.sigmoid(gate.e)
        torch.testing.assert_close(gate(z, previous), previous + u * (2-previous) - v * previous)
        model = DualMLP(4, 2, width=7, mode="carry")
        model(torch.randn(3, 4)).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
