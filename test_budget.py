"""等大小 C 的可训练权重、紧凑存储、导出后精度与分组方向。"""
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from budget_model import build, export, restore, weight_bytes
from compare_sequence import ARCHS, CONFIG


class TestBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_count_and_backbone(self):
        for arch in ARCHS:
            ordinary, full, compact = [build(arch, v, CONFIG, 42) for v in ("plain", "split", "compact")]
            self.assertEqual(weight_bytes(ordinary), weight_bytes(compact))
            self.assertEqual(weight_bytes(full)-weight_bytes(ordinary), 384*4)
            self.assertEqual(sum(p.numel() for p in compact.gains.parameters()), 384)
            for name, p in ordinary.named_parameters():
                self.assertTrue(torch.equal(p, full.get_parameter(name)))
                if name != "projections.0.weight":
                    self.assertTrue(torch.equal(p, compact.get_parameter(name)))
            layer = compact.projections[0]
            ref = ordinary.projections[0].weight
            self.assertTrue(torch.equal(layer.values, ref.gather(1, layer.indices)))
            keep = torch.zeros_like(ref).scatter(1, layer.indices, 1.)
            self.assertTrue((keep.sum(1) == 92).all())
            self.assertTrue((keep.sum(0) == 92).all())
            self.assertEqual(keep[95, [95, 0, 1, 2]].sum(), 0)

    def test_split_gradient(self):
        layer = build("rnn", "compact", CONFIG, 11).projections[0]
        x = torch.randn(2, 8, 96, requires_grad=True)
        y = torch.rand(2, 8, 96, requires_grad=True)
        weight = x.new_zeros(96, 96)
        weight[torch.arange(96)[:, None], layer.indices] = layer.values
        gain = y.clamp_min(0.25)
        ref = torch.cat([F.linear(x*gain, weight)[:, :, :48],
                         F.linear(x/gain, weight)[:, :, 48:]], -1) + layer.bias
        out = layer(x, y)
        torch.testing.assert_close(out, ref)
        variables = (x, y, layer.values, layer.bias)
        for a,b in zip(torch.autograd.grad(out.sum(), variables), torch.autograd.grad(ref.sum(), variables)):
            torch.testing.assert_close(a,b)
            self.assertTrue(torch.isfinite(a).all())

    def test_roundtrip(self):
        x = torch.randint(0, 65, (2, 16))
        with tempfile.TemporaryDirectory() as tmp:
            for arch in ARCHS:
                for variant in ("plain", "split", "compact"):
                    net = build(arch, variant, CONFIG, 22)
                    with torch.no_grad():
                        for p in net.gains.parameters():
                            p.uniform_(-1,1)
                    path = Path(tmp)/"net.f32"
                    export(net, path)
                    self.assertEqual(path.stat().st_size, weight_bytes(net))
                    out = restore(build(arch, variant, CONFIG, 33), path)(x)
                    torch.testing.assert_close(net(x), out, atol=0., rtol=0.)
                    with path.open("ab") as f:
                        f.write(b"x")
                    with self.assertRaises(ValueError):
                        restore(net, path)


if __name__ == "__main__":
    unittest.main()
