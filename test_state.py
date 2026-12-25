"""对照手算结果，检查调节系数范围、旧状态、注意力因果性和参数配对。"""
import unittest
import torch
from torch.nn import functional as F

from state_neuron import RULES, StateLinear, build_state, next_gain


class TestState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.n)

    def setUp(self):
        torch.manual_seed(7)
        self.config = dict(width=12, heads=3, vocab=19, length=12)
        self.tokens = torch.randint(0, 19, (3, 12))

    def test_agreement(self):
        layer = StateLinear(1,1,"agreement")
        with torch.no_grad():
            layer.weight.fill_(2.)
            layer.bias.zero_()
        old = torch.tensor([[2.],[2.],[2.],[2.],[2.],[-2.],[4.]])
        update = torch.tensor([[2.],[1.],[0.],[-1.],[-2.],[-2.],[-1.]])
        z,y = layer(update, torch.full_like(update, 0.5), old, torch.ones_like(old))
        torch.testing.assert_close(z,old+update)
        expected = torch.tensor([2.,1.8,1.,0.2,0.,2.,9/17])
        torch.testing.assert_close(y[:,0],expected,atol=1e-6,rtol=1e-6)
        self.assertEqual(z[1], z[-1])
        self.assertNotEqual(y[1], y[-1])

    def test_energy_is_local(self):
        new = torch.tensor([[1., 3., 0., 0., 7., -7.], [1., 3., 8., 2., 9., 1.]])
        zero = torch.zeros_like(new)
        y = next_gain("energy",zero,new,new,zero,groups=3)
        torch.testing.assert_close(y[0],torch.tensor([1/3,9/7,1.,1.,1.,1.]))
        torch.testing.assert_close(y[0,:2], y[1,:2])

    def test_history_and_range(self):
        old = torch.tensor([1., 1., 1., 0., -1.])
        new = torch.tensor([3., -1., 2., 0., 1.])
        prev = torch.tensor([1., .25, 1.9, 1., .5])
        y = next_gain("history",old,new-old,new,prev)
        torch.testing.assert_close(y,torch.tensor([1.5,0.,2.,1.,1.5]))
        for rule in RULES:
            a,b = torch.randn(2,4,32),torch.randn(2,4,32)
            for p,q in [(a,b),(a,-a),(a*0,b*0),(a*1e-6,b*1e-6)]:
                y = next_gain(rule,p,q,p+q,torch.rand_like(a)*2)
                self.assertTrue(torch.isfinite(y).all())
                self.assertGreaterEqual(y.min().item(), -1e-6)
                self.assertLessEqual(y.max().item(), 2.000001)

    def test_control_residual(self):
        net = build_state("transformer","unit",self.config,11)
        x = net.token(self.tokens) + net.position
        for i,block in enumerate(net.blocks):
            # 不调用 StateLinear，独立手算所有残差，防止重复加旧值。
            qkv = F.linear(x,block.qkv.weight,block.qkv.bias) + x.repeat(1,1,3)
            q,k,v = qkv.reshape(3,12,3,3,4).permute(2,0,3,1,4).unbind()
            attn = F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape_as(x)
            h = block.norm1(x + F.linear(attn,block.proj.weight,block.proj.bias))
            f,g = block.ff[0],block.ff[2]
            a = F.gelu(F.linear(h,f.weight,f.bias)+h.repeat(1,1,4))
            x = block.norm2(h+F.linear(a,g.weight,g.bias))
            layer = net.projections[i]
            x = F.linear(x,layer.weight,layer.bias) + (x if i==0 else 0)
        z,y = net.forward_pair(self.tokens)
        torch.testing.assert_close(x,z)
        torch.testing.assert_close(y,torch.ones_like(y))

    def test_paired_causal_and_differentiable(self):
        base = build_state("transformer","plain",self.config,11)
        for rule in RULES:
            with self.subTest(rule=rule):
                net = build_state("transformer",rule,self.config,11)
                for (key,p),(name,q) in zip(base.named_parameters(),net.named_parameters(),strict=True):
                    self.assertEqual(key,name)
                    self.assertTrue(torch.equal(p,q))
                trace = []
                def record(layer,args,result):
                    trace.append((args,result))
                for mod in net.modules():
                    if isinstance(mod,StateLinear):
                        mod.register_forward_hook(record)
                z,y = net.forward_pair(self.tokens)
                self.assertEqual(len(trace),10)
                torch.testing.assert_close(trace[0][0][1],torch.ones_like(trace[0][0][0]))
                self.assertIs(trace[5][0][1],trace[4][1][1])
                self.assertIs(trace[9][0][1],trace[8][1][1])
                self.assertIs(trace[9][1][1],y)
                for _,(_,out_y) in trace:
                    self.assertTrue((out_y>=-1e-6).all() and (out_y<=2.000001).all())
                F.cross_entropy(z.flatten(0,1),self.tokens.flatten()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
                with torch.no_grad():
                    prefix = net(self.tokens[:1,:6])
                    torch.testing.assert_close(z[:1,:6],prefix,rtol=2e-4,atol=2e-4)
                    torch.testing.assert_close(z,net(self.tokens),rtol=0,atol=0)


if __name__ == "__main__":
    unittest.main()
