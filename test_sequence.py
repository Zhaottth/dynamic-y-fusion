"""验证字符模型的初始条件、因果性、门控梯度及语料分区。"""
import unittest

import torch
from torch.nn import functional as F

from compare_sequence import CONFIG, corpus, evaluate
from sequence_model import ARCHS, MODES, CharModel


class TestSequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)
        self.tokens = torch.randint(0, 65, (4, 12))

    def test_corpus(self):
        data, vocab, sizes = corpus()
        self.assertEqual(len(vocab), CONFIG["vocab"])
        self.assertEqual(sizes, [892315, 111539, 111540])
        for part, n in zip(data, sizes):
            self.assertEqual(part.shape, ((n-1)//64, 65))
            self.assertTrue(torch.equal(part[:-1, -1], part[1:, 0]))
        # 确认拆分后第一条输入和最后一个目标都在各自的原文片段内。
        from compare_sequence import ROOT
        raw = (ROOT / "data" / "tinyshakespeare.txt").read_bytes().decode("ascii")
        cursor = 0
        for part, size in zip(data, sizes):
            seq = ''.join(vocab[i] for i in part[:, 1:].reshape(-1).tolist())
            self.assertEqual(seq, raw[cursor+1:cursor+1+len(seq)])
            cursor += size

    def test_causality_and_pairing(self):
        # 先训练一步后再测因果性，防止初始 Y=1 掩盖错误的调节路径。
        for arch in ARCHS:
            ref = None
            for mode in MODES:
                with self.subTest(arch=arch, mode=mode):
                    torch.manual_seed(11)
                    net = CharModel(arch, mode, width=16)
                    out = net(self.tokens)
                    if ref is None:
                        ref = out.detach()
                    torch.testing.assert_close(out, ref)
                    opt = torch.optim.Adam(net.parameters(), lr=0.01)
                    F.cross_entropy(out[:, :-1].reshape(-1, 65), self.tokens[:, 1:].reshape(-1)).backward()
                    for p in net.gains.parameters():
                        self.assertTrue(torch.isfinite(p.grad).all())
                        self.assertGreater(p.grad.abs().sum().item(), 0)
                    opt.step()
                    net.eval()
                    after = net(self.tokens)
                    changed = self.tokens.clone()
                    changed[:, 7:] = (changed[:, 7:] + 5) % 65
                    torch.testing.assert_close(net(changed)[:, :7], after[:, :7])
                    torch.testing.assert_close(net(self.tokens[:1, :7]), after[:1, :7])
                    torch.testing.assert_close(net(self.tokens.flip(0)), after.flip(0))

    def test_two_gates_and_directions(self):
        for arch in ARCHS:
            for mode in MODES[1:]:
                net = CharModel(arch, mode, width=16)
                with torch.no_grad():
                    for p in net.gains.parameters():
                        p.uniform_(-0.5, 0.5)
                    x = net.token(self.tokens)
                    if arch == "transformer":
                        x = x + net.position[:, :x.size(1)]
                    for block, gate, layer in zip(net.blocks, net.gains, net.projections):
                        h = block(x) if arch == "transformer" else block(x)[0]
                        y = gate(h, 1.0)
                        self.assertEqual(y.shape, (4, 12, 1 if mode == "shared" else 16))
                        if mode == "split":
                            y = y.clamp_min(0.25)
                            cut = (layer.out_features + 1)//2
                            out = F.linear(h*y, layer.weight, layer.bias)
                            div = F.linear(h/y, layer.weight, layer.bias)
                            x = torch.cat((out[..., :cut], div[..., cut:]), dim=-1)
                        else:
                            x = F.linear(h*y, layer.weight, layer.bias)
                    torch.testing.assert_close(x, net(self.tokens))

    def test_next_character_loss(self):
        net = CharModel("transformer", "shared", width=16)
        windows = torch.randint(0, 65, (280, CONFIG["length"]+1))
        loss, hits = evaluate(net, windows, True)
        with torch.no_grad():
            out = net(windows[:, :-1])
            truth = windows[:, 1:]
            self.assertEqual(hits, (out.argmax(-1)==truth).sum().item())
            ref = F.cross_entropy(out.flatten(0, 1), truth.reshape(-1))
            self.assertAlmostEqual(loss, ref.item(), places=5)


if __name__ == "__main__":
    unittest.main()
