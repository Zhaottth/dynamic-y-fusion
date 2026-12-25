import unittest
import torch
from torch.nn import functional as F

from budget_model import weight_bytes
from lstm_gain import DIMS,VARIANTS,LSTMS,build_duel,slope,gain


class DuelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.n)

    def make(self,v):
        return build_duel("duel",v,{"vocab":65},11).eval()

    def test_budget_and_origin(self):
        x=torch.tensor([[4,2,7,5,1]])
        base=self.make("lstm")
        for v in VARIANTS:
            model=self.make(v)
            self.assertEqual(weight_bytes(model),1006724)
            if v in LSTMS:
                a,ys=model.run(x,True)
                torch.testing.assert_close(a,base(x),atol=0,rtol=0)
                self.assertTrue(all(torch.all(y==1) for y in ys))

    def test_rule(self):
        h=torch.arange(1,9,dtype=torch.double).view(1,1,8)
        u=torch.linspace(-.3,.3,8,dtype=torch.double)
        for rule,n in (("whole",8),("group",2),("cell",1)):
            expected=[]
            for i in range(0,8,n):
                a=torch.dot(h.flatten()[i:i+n],u[i:i+n])
                expected.extend([1+torch.tanh(a)]*n)
            torch.testing.assert_close(gain(h,u,rule).flatten(),torch.stack(expected))

    def test_sum_and_difference(self):
        # 独立计算一个时刻的 LSTM，验证两个偏置和决定门值。
        layer=self.make("cell").blocks[0].double()
        x=torch.randn(2,1,DIMS[0],dtype=torch.double)
        i,f,g,o=F.linear(x,layer.weight_ih_l0,layer.bias_ih_l0+layer.bias_hh_l0).chunk(4,-1)
        expected=o.sigmoid()*(i.sigmoid()*g.tanh()).tanh()
        with torch.no_grad():
            step=torch.linspace(-.1,.1,layer.hidden_size,dtype=x.dtype)
            layer.bias_ih_l0[:len(step)].add_(step)
            layer.bias_hh_l0[:len(step)].sub_(step)
        torch.testing.assert_close(slope(layer),step)
        torch.testing.assert_close(layer(x)[0],expected,atol=1e-11,rtol=1e-10)

    def test_learns_and_is_causal(self):
        x=torch.randint(0,65,(3,15))
        for rule in LSTMS[1:]:
            with self.subTest(rule=rule):
                net=self.make(rule)
                opt=torch.optim.SGD(net.parameters(),lr=.3)
                F.cross_entropy(net(x).flatten(0,1),x.flatten()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
                opt.step()
                out,gates=net.run(x,True)
                for g,block in zip(gates,net.blocks):
                    self.assertGreater(float(slope(block).detach().abs().max()),0)
                    self.assertTrue(((g>=0)&(g<=2)).all())
                    self.assertTrue((g!=1).any())
                torch.testing.assert_close(net(x[:1,:7]),out[:1,:7],rtol=1e-4,atol=1e-6)
                torch.testing.assert_close(net(x[2:]),out[2:],rtol=1e-4,atol=1e-6)
                torch.testing.assert_close(net(x),out,rtol=0,atol=0)

    def test_transmission(self):
        x=torch.randint(0,65,(3,15))
        net=self.make("group")
        with torch.no_grad():
            for b in net.blocks:
                b.bias_ih_l0[:b.hidden_size].normal_()
        out,(y0,y1)=net.run(x,True)
        h0=net.blocks[0](net.token(x))[0]
        h1=net.blocks[1](net.projections[0](h0*y0))[0]
        torch.testing.assert_close(out,net.projections[1](h1*y1),atol=0,rtol=0)
        self.assertTrue(((y0-1).abs()>.01).any())
        self.assertTrue(((y1-1).abs()>.01).any())


if __name__=="__main__":
    unittest.main()
