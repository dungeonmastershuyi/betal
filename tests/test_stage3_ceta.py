"""Unit tests for Stage 3 M2 per-game MECE phase-distinctiveness ceta mapping."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

STAGE3_DIR = Path(__file__).resolve().parents[1] / "stage3"
STAGE2_DIR = Path(__file__).resolve().parents[1] / "stage2"
for d in (STAGE3_DIR, STAGE2_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from ceta_mapping import compute_phase_ceta, normalize_probabilities
from move_tree import LEAVES


class CetaM2Tests(unittest.TestCase):
    def test_quantile_clipped_probability_normalization(self):
        # 99 typical probabilities around 1e-4 plus 1 huge outlier spike at 0.5
        probs = np.full(100, 1e-4, dtype=np.float64)
        probs[0] = 0.5
        probs[1] = 5e-4
        normed, scale = normalize_probabilities(probs, quantile=0.99)
        self.assertGreater(scale, 1e-4)
        self.assertLess(scale, 0.5)
        self.assertAlmostEqual(float(normed[0]), 1.0, places=6)
        self.assertGreater(float(normed[1]), 0.0)
        self.assertTrue(np.all((normed >= 0.0) & (normed <= 1.0)))

    def test_m2_focuses_weight_on_stylistically_distinctive_phase(self):
        # 20 baseline games with uniform leaf counts across all 3 phases,
        # plus game 0 whose White opening matches baseline but White middlegame is 100% leaf 0.
        counts = np.full((21, 2, 3, len(LEAVES)), 2, dtype=np.int32)
        counts[0, 0, 1, :] = 0
        counts[0, 0, 1, 0] = 26  # highly distinctive middlegame for White
        ceta, tv, priors = compute_phase_ceta(counts, prior_strength=6.0, floor=0.25)

        self.assertEqual(ceta.shape, (21, 2, 3))
        self.assertTrue(np.allclose(priors.sum(axis=1), 1.0))
        # Game 0 White middlegame must hit peak 1.0 while routine opening drops toward 0.25
        self.assertAlmostEqual(float(ceta[0, 0, 1]), 1.0, places=6)
        self.assertLess(float(ceta[0, 0, 0]), 0.45)
        self.assertLess(float(ceta[0, 0, 2]), 0.45)
        self.assertGreater(float(tv[0, 0, 1]), float(tv[0, 0, 0]))
        self.assertTrue(np.all((ceta >= 0.25 - 1e-6) & (ceta <= 1.0 + 1e-6)))

    def test_empty_phase_gets_minimum_distinctiveness_not_noise(self):
        counts = np.full((10, 2, 3, len(LEAVES)), 2, dtype=np.int32)
        counts[0, 1, 2, :] = 0  # Black never reached endgame
        counts[0, 1, 1, :] = 0
        counts[0, 1, 1, 3] = 20  # Distinctive middlegame
        ceta, tv, _ = compute_phase_ceta(counts, prior_strength=6.0, floor=0.25)
        self.assertAlmostEqual(float(tv[0, 1, 2]), 0.0, places=6)
        self.assertAlmostEqual(float(ceta[0, 1, 2]), 0.25, places=6)
        self.assertAlmostEqual(float(ceta[0, 1, 1]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
