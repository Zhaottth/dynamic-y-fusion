import torch
import unittest

from budget_model import weight_bytes
from hybrid_y import HYBRIDS,build_hybrid
from score_hybrid import inspect_mix


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.n)

    def setUp(self):
        torch.manual_seed(111)
        self.x=torch.randint(0,65,(3,16))

    def model(self,v):
        return build_hybrid("hybrid",v,dict(vocab=65,length=64),11).eval()

    def test_same_start(self):
        base=self.model("half")(self.x)
        for v in HYBRIDS:
            m=self.model(v)
            self.assertEqual(weight_bytes(m),1006724)
            y,gs=m(self.x,True)
            self.assertTrue(all((g==1).all() for g in gs))
            torch.testing.assert_close(y,base,atol=0,rtol=0)

    def test_mixing(self):
        m=self.model("four")
        b=m.blocks[0]
        x=m.token(self.x)+m.position[:,:16]
        mem,att=b.branches(x)
        for v in (0.,1.,2.):
            expected=b.norm1(x+(v*.5)*mem+(1-v*.5)*att)
            expected=b.norm2(expected+b.ff(expected))
            y=b(x,override=x.new_full((1,1,4),v))
            torch.testing.assert_close(y,expected)

    def test_training_causality(self):
        for v in HYBRIDS:
            m=self.model(v)
            opt=torch.optim.AdamW(m.parameters(),lr=.01)
            m.train()
            z=m(self.x)
            torch.nn.functional.cross_entropy(z.flatten(0,1),self.x.flatten()).backward()
            for p in m.parameters():
                self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
            opt.step()
            m.eval()
            z,ys=m(self.x,True)
            for y in ys:
                self.assertTrue(((y>=0)&(y<=2)).all())
                self.assertEqual(y.shape[-1],4 if v=="four" else 1)
                self.assertEqual(bool((y!=y[0,0]).any()),v in ("dynamic","four"))
            torch.testing.assert_close(z[:1,:8],m(self.x[:1,:8]),atol=1e-5,rtol=1e-4)
            torch.testing.assert_close(z,m(self.x),atol=0,rtol=0)


if __name__=="__main__":
    unittest.main()
