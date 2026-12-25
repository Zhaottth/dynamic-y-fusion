import math
import unittest
import torch
from torch.nn import functional as F

from budget_model import weight_bytes
from calibrate_ppl import fit_temperature,fold_temperature,metrics
from context_head import build_context,VARIANTS


class TestPPL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nt=torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.nt)

    def setUp(self):
        torch.manual_seed(2)
        self.cfg=dict(width=12,heads=3,vocab=17,length=9)
        self.x=torch.randint(0,17,(3,9))

    def model(self,v):
        return build_context("transformer",v,self.cfg,11).eval()

    def test_weights_and_initial(self):
        base=self.model("plain")
        for v in VARIANTS:
            with self.subTest(v=v):
                m=self.model(v)
                self.assertEqual(weight_bytes(m),weight_bytes(base))
                ref=self.model("a") if v.startswith("a") else base
                torch.testing.assert_close(m(self.x),ref(self.x),rtol=1e-5,atol=1e-6)

    def test_head_formula(self):
        for v in ("delta","scale_drop"):
            b=self.model(v).blocks[0].double()
            x=torch.randn(3,9,12,dtype=torch.double)
            with torch.no_grad():
                b.qkv.bias.chunk(3)[1].uniform_(-1,1)
            out,y=b.attend(x)
            self.assertTrue(((0<=y)&(y<=2)).all())
            q,k,value=b.qkv(x).view(3,9,3,3,4).permute(2,0,3,1,4).unbind()
            # 使用带偏置的 K 手算，验证这个偏置在 softmax 中抵消。
            score=q @ k.transpose(-1,-2)/2
            mask=torch.ones(9,9,dtype=torch.bool).triu(1)
            h=score.masked_fill(mask,-torch.inf).softmax(-1)@value
            expected=1+torch.tanh(torch.einsum("bhld,hd->bhl",q,b.qkv.bias[12:24].view(3,4)))[...,None]
            torch.testing.assert_close(expected,y)
            if v=="delta":
                torch.testing.assert_close(out,value+y*(h-value))
                torch.testing.assert_close(out[:,:,0],value[:,:,0])
            else:
                torch.testing.assert_close(out,h*y)

    def test_masks_and_gradients(self):
        m=self.model("delta_drop")
        z=m(self.x)
        F.cross_entropy(z.flatten(0,1),self.x.flatten()).backward()
        for b in m.blocks:
            self.assertGreater(b.qkv.bias.grad.chunk(3)[1].abs().sum().item(),0)
            with torch.no_grad():
                b.qkv.bias.chunk(3)[1].uniform_(-.3,.3)
        torch.testing.assert_close(m(self.x)[:1,:4],m(self.x[:1,:4]),rtol=1e-4,atol=1e-5)
        torch.testing.assert_close(m(self.x),m(self.x),rtol=0,atol=0)
        m.train()
        self.assertFalse(torch.equal(m(self.x),m(self.x)))

    def test_temperature(self):
        # 4 次预测中 3 次正确，最佳概率为 3/4。
        scores=torch.tensor([[4.,0.]]*4)
        target=torch.tensor([0,1,0,0])
        temp=fit_temperature(scores,target)
        self.assertAlmostEqual(temp,4/math.log(3),places=6)
        r=metrics(scores,target,temp)
        self.assertEqual(r["hits"],3)
        self.assertLess(r["adjusted_ppl"],r["ppl"])
        for v in VARIANTS:
            m=self.model(v)
            before=m(self.x)
            fold_temperature(m,temp)
            torch.testing.assert_close(m(self.x),before/temp)
            with self.assertRaises(ValueError):
                fold_temperature(m,0)


if __name__=="__main__":
    unittest.main()
