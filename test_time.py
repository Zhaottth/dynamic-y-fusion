"""使用方法：python -m unittest -v test_time。用 CPU 核对计时版本与原模型的计算、梯度。"""
import unittest
import torch
from torch.nn import functional as F
from compare_time import CONFIG, MatchedMLP, forward
from model import DualMLP


class TestTiming(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.randn(31, 16)
        self.target = torch.arange(31) % 26

    def test_same_start(self):
        # 只改变模型机制，所有主干参数和初始分类分数保持一致。
        scores, counts = [], []
        for mode in ("plain", "affine", "dynamic", "shared", "split"):
            torch.manual_seed(42)
            net = MatchedMLP() if mode == "affine" else DualMLP(**CONFIG, mode=mode)
            scores.append(forward(net, self.x))
            counts.append(sum(p.numel() for p in net.parameters() if p.requires_grad))
        self.assertEqual(counts, [6938, 7194, 7194, 7068, 7194])
        for logits in scores[1:]:
            torch.testing.assert_close(scores[0], logits, rtol=0, atol=0)

    def test_gradients(self):
        # 扰动全体参数，避免测试只在调节系数等于 1 时通过。
        for net in (DualMLP(**CONFIG, mode="plain"), MatchedMLP(), DualMLP(**CONFIG, mode="dynamic"),
                    DualMLP(**CONFIG, mode="shared"), DualMLP(**CONFIG, mode="split")):
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(torch.randn_like(p) * 0.1)
            ref, timed = net(self.x), forward(net, self.x)
            torch.testing.assert_close(ref, timed)
            grad_ref = torch.autograd.grad(F.cross_entropy(ref, self.target), tuple(net.parameters()))
            grad_timed = torch.autograd.grad(F.cross_entropy(timed, self.target), tuple(net.parameters()))
            for a, b in zip(grad_ref, grad_timed):
                torch.testing.assert_close(a, b)

    def test_folding(self):
        # 学习到的静态缩放和偏移可以合并进下一层，所以对照网络仍属于普通 MLP。
        net = MatchedMLP()
        with torch.no_grad():
            for layer in net.affine:
                layer.scale.uniform_(0.2, 1.5)
                layer.shift.uniform_(-0.3, 0.3)
            x = net.f(net.layers[0](self.x))
            for i, affine in enumerate(net.affine, 1):
                layer = net.layers[i]
                weight = layer.weight * affine.scale
                bias = layer.bias + layer.weight @ affine.shift
                x = F.linear(x, weight, bias)
                if i < len(net.layers) - 1:
                    x = net.f(x)
            torch.testing.assert_close(x, net(self.x))


if __name__ == "__main__":
    unittest.main()
