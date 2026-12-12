"""Unit tests for Stage 2 direct-MECE ranker targets, color-swap evaluation, and model forward pass."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

STAGE2_DIR = Path(__file__).resolve().parents[1] / "stage2"
if str(STAGE2_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE2_DIR))

from train_ranker_mece import (
    COLOR_AXES,
    Ranker,
    StylePrompt,
    direct_target_logits,
    evaluate_style_predictions,
    opposite_axes,
)


class DirectMeceRankerTests(unittest.TestCase):
    def test_direct_target_logits_and_perfect_color_swap_margin(self):
        rng = np.random.default_rng(7)
        pct = rng.random((400, len(COLOR_AXES)), dtype=np.float32)
        w_ax = COLOR_AXES.index(("white", "3b_active_equal_exchange"))
        b_ax = COLOR_AXES.index(("black", "4a_defensive_consolidation"))
        prompts = [
            StylePrompt("Find games where White seeks equal trades while Black defends.", (w_ax, b_ax)),
            StylePrompt("Find games where Black seeks equal trades while White defends.", opposite_axes((w_ax, b_ax))),
        ]
        orig_logits = direct_target_logits(pct, [p.axes for p in prompts], temperature=0.65)
        swap_logits = direct_target_logits(pct, [opposite_axes(p.axes) for p in prompts], temperature=0.65)
        ev = evaluate_style_predictions(prompts, pct, orig_logits, swap_logits, top_k=40)
        self.assertGreater(ev["summary"]["balanced_mean_lift"], 0.15)
        self.assertGreater(ev["summary"]["compound"]["literal_color_swap"]["mean_paired_margin"], 0.15)

    def test_ranker_forward_and_padding_invariance(self):
        torch.manual_seed(0)
        model = Ranker(width=256, games=200).eval()
        states = torch.randn(2, 6, 256)
        mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=torch.bool)
        out1 = model(states, mask)
        self.assertEqual(out1.shape, (2, 200))
        # Mutating padded tokens must not change outputs
        states2 = states.clone()
        states2[0, 3:] = 999.0
        states2[1, 5:] = -999.0
        out2 = model(states2, mask)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
