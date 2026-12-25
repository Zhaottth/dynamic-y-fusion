"""使用方法：python -m unittest -v test_data。验证数据未串组，也没有把字母答案送入网络。"""
import unittest
import numpy as np
import pandas as pd

from datasets_local import load_splits
from prepare_letters import BASE, LETTER_DIR, SIZES


class TestLetters(unittest.TestCase):
    def test_no_overlap(self):
        def rows(name):
            table = pd.read_csv(LETTER_DIR / f"{name}.csv")
            self.assertEqual(table.columns[-1], "letter")
            self.assertEqual(table.letter.nunique(), 26)
            # 比对原始输入，不把标签算进特征，防止同一输入被划到两组。
            keys = set(map(tuple, table.iloc[:, :-1].to_numpy()))
            self.assertEqual(len(keys), len(table))
            return keys

        valid, test = rows("validation"), rows("test")
        self.assertEqual((len(valid), len(test)), (2000, 2668))
        self.assertTrue(valid.isdisjoint(test))
        smaller = set()
        for size in SIZES:
            train = rows(f"train_{size}")
            self.assertEqual(len(train), size)
            self.assertTrue(smaller < train)
            self.assertTrue(train.isdisjoint(valid | test))
            smaller = train
        raw = pd.read_csv(BASE / "letterdata.csv")
        self.assertEqual(len(raw), 20000)
        self.assertEqual(smaller | valid | test, set(map(tuple, raw.iloc[:, 1:].to_numpy())))

    def test_model_inputs(self):
        # 每一档单独做标准化，验证集和测试集使用相同的原始记录。
        for size in SIZES:
            train, validation, test = load_splits("letters", size)
            np.testing.assert_allclose(train[0].mean(0), 0, atol=1e-5)
            np.testing.assert_allclose(train[0].std(0), 1, atol=1e-5)
            for (x, target), n in zip((train, validation, test), (size, 2000, 2668)):
                self.assertEqual(x.shape, (n, 16))
                self.assertEqual(target.shape, (n,))
                self.assertEqual(set(target), set(range(26)))
                self.assertTrue(np.isfinite(x).all())


if __name__ == "__main__":
    unittest.main()
