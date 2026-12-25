"""验证零参数双输出神经元与 Transformer 内部的传递。"""
import unittest
import torch
from torch.nn import functional as F

from dual_neuron import DualNeuron, build_neuron


class TestDualNeuron(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(7)
        self.config = dict(vocab=19, length=12, width=12, heads=3)
        self.tokens = torch.randint(0, 19, (4, 12))

    def test_numeric_pair(self):
        for source in ("x", "z"):
            a, b = DualNeuron(source=source), DualNeuron(source=source)
            with torch.no_grad():
                a.weight.fill_(2.)
                a.bias.fill_(1.)
                b.weight.fill_(3.)
                b.bias.fill_(-1.)
            x = torch.tensor([1.], requires_grad=True)
            z1, y1 = a(x)
            z2, y2 = b(z1,y1)
            self.assertEqual(z1.item(),3.)
            torch.testing.assert_close(y1, 2*torch.sigmoid(x if source=="x" else z1))
            torch.testing.assert_close(z2, 3*z1*y1-1.)
            torch.testing.assert_close(y2, 2*torch.sigmoid(z1 if source=="x" else z2))
            y1.retain_grad()
            z2.sum().backward()
            torch.testing.assert_close(y1.grad, 3*z1)

    def test_input_only_and_multi_input(self):
        x = torch.randn(3, 6, 4)
        upstream = torch.rand_like(x)
        inputs = DualNeuron(4, 8, source="x")
        outputs = DualNeuron(4, 8, source="z")
        outputs.load_state_dict(inputs.state_dict())
        z, y = inputs(x, upstream)
        ref = (x.unsqueeze(-2)*upstream.unsqueeze(-2)*inputs.weight).sum(-1)+inputs.bias
        torch.testing.assert_close(z, ref)
        self.assertEqual(y.shape, z.shape)
        self.assertEqual(set(dict(inputs.named_parameters())), {"weight","bias"})
        torch.testing.assert_close(y, (2*torch.sigmoid(x)).mean(-1,keepdim=True).expand_as(z))
        z2, yz = outputs(x, upstream)
        torch.testing.assert_close(z2,z)
        torch.testing.assert_close(yz,2*torch.sigmoid(z))
        with torch.no_grad():
            inputs.weight.zero_()
            inputs.bias.add_(4.)
        _, after = inputs(x,upstream+1.)
        torch.testing.assert_close(after,y)

    def test_neutral_and_causal(self):
        plain = build_neuron("transformer", "plain", self.config, 42)
        neutral = build_neuron("transformer", "unit", self.config, 42)
        torch.testing.assert_close(plain(self.tokens),neutral(self.tokens))
        for mode in ("x", "z"):
            net = build_neuron("transformer", mode, self.config, 42)
            for name,p in net.named_parameters():
                self.assertTrue(torch.equal(p,plain.get_parameter(name)))
            z,y = net.forward_pair(self.tokens)
            self.assertEqual(y.shape,z.shape)
            torch.testing.assert_close(net(self.tokens), z)
            for ref, prefix in zip((z,y),net.forward_pair(self.tokens[:1,:6])):
                torch.testing.assert_close(ref[:1,:6],prefix)
            F.cross_entropy(z.flatten(0,1),self.tokens.flatten()).backward()
            for p in net.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_all_internal_outputs_used(self):
        for mode in ("x", "z"):
            net = build_neuron("transformer",mode,self.config,42)
            calls = {}
            def collect(module, args, pair):
                z,y = pair
                y.retain_grad()
                calls[module] = (args,y)
            for module in net.modules():
                if isinstance(module,DualNeuron):
                    module.register_forward_hook(collect)
            z, y = net.forward_pair(self.tokens)
            z.square().mean().backward()
            self.assertEqual(len(calls),10)
            for module, (args, out_y) in calls.items():
                if module is net.projections[-1]:
                    self.assertIs(y, out_y)
                    self.assertIsNone(out_y.grad)
                else:
                    self.assertGreater(out_y.grad.abs().sum().item(),0)
                if module is net.blocks[0].qkv:
                    self.assertIsNone(args[1])
                else:
                    self.assertEqual(args[1].shape,args[0].shape)
            for block in net.blocks:
                self.assertIs(calls[block.ff[2]][0][1],calls[block.ff[0]][1])
                for grad in calls[block.qkv][1].grad.chunk(3,-1):
                    self.assertGreater(grad.abs().sum().item(),0)
            self.assertIs(calls[net.blocks[1].qkv][0][1],calls[net.projections[0]][1])


if __name__ == "__main__":
    unittest.main()
