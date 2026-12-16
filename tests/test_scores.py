"""Statistical identities, oracle simulation, and invalid-input tests."""

import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dml_preprint.scores import REGIMES, aipw_signal, interaction_signal, joint_signal


class ScoreTests(unittest.TestCase):
    def test_randomized_residual_and_contrast_signs(self):
        phi = aipw_signal(11, 1, 1, [1, 3, 4, 10], [.25] * 4)
        self.assertEqual(phi, (1, 3, 4, 14))
        self.assertEqual(interaction_signal(phi), 8)
        self.assertEqual(joint_signal(phi), 13)
        self.assertEqual(interaction_signal([1, 3, 4, 10]), 4)
        self.assertEqual(joint_signal([1, 3, 4, 10]), 9)

    def test_double_robustness_by_exact_enumeration(self):
        truth, true_p = [1, 3, 4, 10], [.1, .2, .3, .4]
        for mu, prop in [(truth, [.25]*4), ([8, -1, 7, 0], true_p)]:
            expected = [0.0]*4
            for k, (a, b) in enumerate(REGIMES):
                # Integrate over assignment and symmetric outcome noise exactly.
                for noise in (-2, 2):
                    phi = aipw_signal(truth[k]+noise, a, b, mu, prop)
                    for j in range(4):
                        expected[j] += true_p[k]*.5*phi[j]
            for result, target in zip(expected, truth):
                self.assertAlmostEqual(result, target)

    def test_oracle_means_with_heterogeneous_outcomes(self):
        rng, n = random.Random(20261016), 20000
        errors = [[] for _ in range(4)]
        for _ in range(n):
            x = rng.uniform(-1, 1)
            mu = [1+x, 3+2*x, 4-x, 10+x*x]
            k = rng.randrange(4)
            phi = aipw_signal(mu[k]+rng.gauss(0, 1), *REGIMES[k], mu, [.25]*4)
            for j in range(4):
                errors[j].append(phi[j]-mu[j])
        for error in errors:
            # Known residual variance is 1 / .25 = 4.
            self.assertLess(abs(sum(error)/n), 5*math.sqrt(4/n))

    def test_first_order_nuisance_derivative_is_zero(self):
        truth, true_p = [1, 3, 4, 10], [.1, .2, .3, .4]
        dm, dp = [1, -2, .5, 3], [.02, -.01, .01, -.02]
        def bias(t):
            vals = [0.0]*4
            for k, (a, b) in enumerate(REGIMES):
                phi = aipw_signal(truth[k], a, b,
                                  [v+t*d for v, d in zip(truth, dm)],
                                  [v+t*d for v, d in zip(true_p, dp)])
                for j in range(4):
                    vals[j] += true_p[k]*phi[j]
            return [v-m for v, m in zip(vals, truth)]
        plus, minus = bias(1e-4), bias(-1e-4)
        for p, m in zip(plus, minus):
            self.assertLess(abs((p-m)/2e-4), 1e-7)

    def test_invalid_data_rejected_without_silent_clipping(self):
        for p in ([0, .2, .3, .5], [-.1, .2, .3, .6], [.2]*4,
                  [float('nan'), .2, .3, .5], [.5, .5]):
            with self.assertRaises(ValueError):
                aipw_signal(1, 0, 0, [1]*4, p)
        for y, a, b, mu in [(float('inf'), 0, 0, [1]*4),
                            (1, 2, 0, [1]*4), (1, 0, 0, [1]*3)]:
            with self.assertRaises(ValueError):
                aipw_signal(y, a, b, mu, [.25]*4)
        p = [1e-12, .2, .3, .5-1e-12]
        self.assertAlmostEqual(aipw_signal(1, 0, 0, [0]*4, p)[0], 1e12)


if __name__ == '__main__':
    unittest.main()
