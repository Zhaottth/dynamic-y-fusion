import unittest

import torch

from fast_hybrid import GraphRunner,Predictor
from hybrid_y import build_hybrid
from predict_duel import predict


class FastTests(unittest.TestCase):
    def test_cpu_fallback(self):
        from unittest.mock import patch
        model=build_hybrid("hybrid","dynamic",dict(vocab=65,length=64),42)
        alphabet=[chr(i+32) for i in range(65)]
        with patch("fast_hybrid.load_model",return_value=(model.eval(),alphabet,"dynamic")):
            p=Predictor(device="cpu")
            self.assertFalse(p.enabled)
            with self.assertRaises(ValueError):
                p.next_char("")
            with self.assertRaises(ValueError):
                p.next_char("不在字符表内")
            with self.assertRaises(ValueError):
                GraphRunner(model)

    @unittest.skipUnless(torch.cuda.is_available(),"仅 CUDA 支持图回放")
    def test_buffer_and_input(self):
        model=build_hybrid("hybrid","dynamic",dict(vocab=65,length=64),42).eval().cuda()
        runner=GraphRunner(model)
        with torch.inference_mode():
            x=torch.randint(0,65,(1,64),device="cuda")
            a=runner(x)
            b=runner(x.flip(1))
            torch.testing.assert_close(a,model(x),rtol=0,atol=0)
            torch.testing.assert_close(b,model(x.flip(1)),rtol=0,atol=0)
            with self.assertRaises(ValueError):
                runner(x[:,:63])
            with self.assertRaises(ValueError):
                runner(x.float())

    @unittest.skipUnless(torch.cuda.is_available(),"仅 CUDA 支持图回放")
    def test_varied_lengths(self):
        from unittest.mock import patch
        model=build_hybrid("hybrid","dynamic",dict(vocab=65,length=64),42).eval().cuda()
        alphabet=[chr(i+32) for i in range(65)]
        with patch("fast_hybrid.load_model",return_value=(model,alphabet,"dynamic")):
            p=Predictor(device="cuda")
            for n in (1,64,12,5,16,70,1):
                for c in ("A","B","C"):
                    self.assertEqual(p.next_char(c*n,65),predict(model,alphabet,c*n,65))
                self.assertLessEqual(len(p.short),3)


if __name__=="__main__":
    unittest.main()
