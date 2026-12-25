import unittest

from converge import Plateau


class TestPlateau(unittest.TestCase):
    def test_two_reductions_then_stop(self):
        rule = Plateau()
        actions = [rule.update(50., 1.7) for _ in range(15)]
        self.assertEqual([i for i, a in enumerate(actions, 1) if a == "reduce"], [5, 9])
        self.assertEqual(actions[-1], "stop")
        self.assertEqual(actions.count("continue"), 12)

    def test_small_gains_accumulate_and_loss_can_reset(self):
        rule = Plateau()
        for a in (50., 50.02, 50.04):
            rule.update(a, 1.7)
        self.assertEqual(rule.stale, 2)
        rule.update(50.06, 1.7)
        self.assertEqual(rule.stale, 0)
        rule.update(50.05, 1.699)
        self.assertEqual(rule.stale, 1)
        rule.update(50.04, 1.697)
        self.assertEqual(rule.stale, 0)


if __name__ == "__main__":
    unittest.main()
