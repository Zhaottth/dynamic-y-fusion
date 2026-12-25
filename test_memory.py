"""时间方向、数值、参数预算以及 CUDA 递推的独立检查。"""
import unittest

import torch
from torch.nn import functional as F

from budget_model import weight_bytes
from memory_neuron import MemoryGain, ReducedLinear, build_memory, VARIANTS, RULES
from memory_scan import reference, scan


class MemoryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.n)

    def setUp(self):
        torch.manual_seed(91)
        self.cfg = dict(width=12,heads=3,length=10,vocab=21)
        self.tokens = torch.randint(0,21,(2,10))

    def make(self,v):
        return build_memory("transformer",v,self.cfg,91)

    def test_equations(self):
        x = torch.tensor([[[2.],[-3.],[1.],[0.]]])
        for r in RULES:
            m = MemoryGain(1,r)
            torch.testing.assert_close(m(x),torch.ones_like(x),rtol=0,atol=0)
            with torch.no_grad():
                m.u.fill_(0.5)
                if r=="recurrent":
                    m.v.fill_(-.25)
            v = {"current":0., "lag":0., "recurrent":-.25, "fixed":.8}[r]
            h0 = torch.zeros(1)
            h1 = torch.tanh(torch.ones(1))
            h2 = torch.tanh(-1.5+v*h1)
            h3 = torch.tanh(.5+v*h2)
            expected = torch.stack([h0,h1,h2,h3]).unsqueeze(0)
            if r=="current":
                expected = torch.tanh(.5*x)
            torch.testing.assert_close(m(x),1+expected)
            self.assertTrue(((m(x)>=0) & (m(x)<=2)).all())

    def test_initial_and_budget(self):
        base = self.make("plain")
        n = weight_bytes(base)
        for v in VARIANTS[1:]:
            with self.subTest(v=v):
                net = self.make(v)
                self.assertEqual(len(net.gains),9)
                if v in RULES:
                    self.assertEqual(weight_bytes(net),n+4*19*12*(1+(v=="recurrent")))
                    torch.testing.assert_close(net(self.tokens),base(self.tokens),atol=0,rtol=0)
                else:
                    self.assertEqual(weight_bytes(net),n)
                    for b in net.blocks:
                        self.assertIsInstance(b.ff[2],ReducedLinear)
                        f = b.ff[2]
                        idx=f.indices
                        self.assertTrue((idx[:,1:]>idx[:,:-1]).all())
                        z = torch.randn(2,3,48)
                        w = f.values.new_zeros(f.shape)
                        w[torch.arange(12)[:,None],idx]=f.values
                        torch.testing.assert_close(f(z),F.linear(z,w,f.bias))
        original = build_memory("transformer","plain",{},42)
        self.assertEqual(weight_bytes(original),1006724)
        for v in VARIANTS[5:]:
            self.assertEqual(weight_bytes(build_memory("transformer",v,{},42)),weight_bytes(original))

    def test_causal_no_leak_and_grad(self):
        for v in VARIANTS[1:]:
            with self.subTest(v=v):
                net = self.make(v)
                with torch.no_grad():
                    for g in net.gains:
                        g.u.uniform_(-.5,.5)
                        if g.rule=="recurrent":
                            g.v.uniform_(-.6,.6)
                a=net(self.tokens)
                torch.testing.assert_close(net(self.tokens[:1,:6]),a[:1,:6],rtol=2e-4,atol=2e-5)
                torch.testing.assert_close(net(self.tokens[1:]),a[1:],rtol=2e-4,atol=2e-5)
                torch.testing.assert_close(net(self.tokens),a,rtol=0,atol=0)
                a.sum().backward()
                for p in net.parameters():
                    self.assertIsNotNone(p.grad)
                    self.assertTrue(torch.isfinite(p.grad).all())
                for g in net.gains:
                    self.assertGreater(g.u.grad.abs().sum().item(),0.)
                    if g.rule=="recurrent":
                        self.assertGreater(g.v.grad.abs().sum().item(),0.)

    def test_lag_special_case(self):
        x = torch.randn(4,9,12)
        b,c = [MemoryGain(12,r) for r in ("lag","recurrent")]
        with torch.no_grad():
            c.u.copy_(b.u.uniform_(-.8,.8))
        torch.testing.assert_close(b(x),c(x))
        self.assertTrue((b(x[:,:1])==1).all())

    def test_v_learns_after_u(self):
        gate=MemoryGain(1,"recurrent")
        x=torch.ones(1,4,1)
        opt=torch.optim.SGD(gate.parameters(),lr=.1)
        gate(x).sum().backward()
        self.assertEqual(float(gate.v.grad),0.)
        self.assertGreater(float(gate.u.grad),0.)
        opt.step()
        opt.zero_grad()
        gate(x).sum().backward()
        self.assertGreater(float(gate.v.grad.abs()),0.)

    def test_location_switches_restore_model(self):
        from score_memory import by_location
        net=self.make("match_recurrent")
        with torch.no_grad():
            for gate in net.gains:
                gate.u.normal_()
                gate.v.uniform_(-.6,.6)
            before=net(self.tokens[:,:-1])
            on=(before.argmax(-1)==self.tokens[:,1:]).float().mean().item()*100
            result=by_location(net,self.tokens,on,{})
            self.assertEqual([d["site"] for d in result],["qkv","ff","projections"])
            self.assertTrue(all(g.rule=="recurrent" for g in net.gains))
            torch.testing.assert_close(before,net(self.tokens[:,:-1]),atol=0,rtol=0)

    def test_recurrence_double_gradcheck(self):
        z = [torch.randn(shape,dtype=torch.double,requires_grad=True) for shape in ((2,4,3),3,3)]
        self.assertTrue(torch.autograd.gradcheck(scan,tuple(z)))

    @unittest.skipUnless(torch.cuda.is_available(),"需要 CUDA")
    def test_gpu_recurrence(self):
        for b,t,d in [(5,5,7),(64,64,96),(4,64,384),(1,1,1)]:
            x,u,v = [torch.randn(s,device="cuda",requires_grad=True) for s in [(b,t,d),d,d]]
            v = .8*v.tanh()
            h,r = scan(x,u,v),reference(x,u,v)
            torch.testing.assert_close(h,r,atol=2e-6,rtol=2e-5)
            if t>1:
                dy = torch.randn_like(h)
                for a,c in zip(torch.autograd.grad(h,[x,u,v],dy),torch.autograd.grad(r,[x,u,v],dy)):
                    torch.testing.assert_close(a,c,atol=3e-4,rtol=1e-4)


if __name__=="__main__":
    unittest.main()
