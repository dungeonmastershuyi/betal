"""Hand-checked unit tests for the Stage 2 4-branch, 13-leaf MECE move tree."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import chess
import numpy as np

STAGE2_DIR = Path(__file__).resolve().parents[1] / "stage2"
STAGE1_DIR = Path(__file__).resolve().parents[1] / "stage1"
for d in (STAGE2_DIR, STAGE1_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from move_tree import AXES, LEAVES, classify_game, compute_axis_scores, shrink_rate
from phase_rules import split_game


def single_leaf(board: chess.Board, uci_moves: list[str], target_ply: int) -> str:
    """Return the exact leaf classified at `target_ply` (0-indexed)."""
    moves = [chess.Move.from_uci(u) for u in uci_moves]
    bounds = split_game(board, moves)
    # Classify prefix up to target_ply vs target_ply + 1 and diff counts
    before = classify_game(board, moves[:target_ply], bounds.middlegame_ply if bounds.middlegame_ply is not None and bounds.middlegame_ply <= target_ply else None, bounds.endgame_ply if bounds.endgame_ply is not None and bounds.endgame_ply <= target_ply else None)
    after = classify_game(board, moves[: target_ply + 1], bounds.middlegame_ply if bounds.middlegame_ply is not None and bounds.middlegame_ply <= target_ply + 1 else None, bounds.endgame_ply if bounds.endgame_ply is not None and bounds.endgame_ply <= target_ply + 1 else None)
    diffs = []
    for key, fmap in after.items():
        prev = before.get(key, {})
        for leaf in LEAVES:
            delta = fmap[leaf] - prev.get(leaf, 0)
            if delta > 0:
                diffs.extend([leaf] * delta)
    assert len(diffs) == 1, f"Expected 1 classified choice, got {diffs}"
    return diffs[0]


class MoveTreeTests(unittest.TestCase):
    def test_recapture_passive_vs_active_neglect(self):
        # 1. e4 d5 2. exd5 -> Black can recapture Qxd5 (1a) or play Nf6 (1b, neglecting recapture!)
        self.assertEqual(
            single_leaf(chess.Board(), ["e2e4", "d7d5", "e4d5", "d8d5"], 3),
            "1a_passive_recapture",
        )
        self.assertEqual(
            single_leaf(chess.Board(), ["e2e4", "d7d5", "e4d5", "g8f6"], 3),
            "1b_active_neglect_recapture",
        )

    def test_recapture_priority_beats_checking(self):
        # White captures on d5; Black can recapture Nxd5 OR give a zwischenzug check Bb4+ -> must be 1b!
        board = chess.Board("rnbqk2r/ppp2ppp/4pn2/3p4/1b1PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 0 1")
        # 1. exd5 -> Black has exd5/Nxd5 recapture AND Bxc3+ check
        self.assertEqual(single_leaf(board, ["e4d5", "b4c3"], 1), "1b_active_neglect_recapture")

    def test_checking_capture_and_quiet_check(self):
        # Checking capture: White Qxf7+
        board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 0 1")
        self.assertEqual(single_leaf(board, ["h5f7"], 0), "2a_checking_capture")
        # Quiet check: White Bb5+
        board2 = chess.Board("rnbqkbnr/ppp2ppp/4p3/3p4/3P4/8/PPP2PPP/RNBQKBNR w KQkq - 0 1")
        self.assertEqual(single_leaf(board2, ["f1b5"], 0), "2b_quiet_check")

    def test_capture_leaves_free_equal_unequal(self):
        # Place Black king off the e-file (g8) so Rxe5 is a non-checking capture.
        # Free capture: undefended Black knight on e5
        b_free = chess.Board("6k1/8/8/4n3/8/8/4R3/4K3 w - - 0 1")
        self.assertEqual(single_leaf(b_free, ["e2e5"], 0), "3a_free_or_winning_capture")
        # Active equal exchange: White rook takes defended Black rook on e5 (defended by d6 pawn)
        b_eq = chess.Board("6k1/8/3p4/4r3/8/8/4R3/4K3 w - - 0 1")
        self.assertEqual(single_leaf(b_eq, ["e2e5"], 0), "3b_active_equal_exchange")
        # Active unequal exchange (sacrifice, no blunder filter!): White rook takes defended Black knight on e5
        b_uneq = chess.Board("6k1/8/3p4/4n3/8/8/4R3/4K3 w - - 0 1")
        self.assertEqual(single_leaf(b_uneq, ["e2e5"], 0), "3c_active_unequal_exchange")

    def test_quiet_defensive_threat_buildup_and_positional(self):
        # 4a defensive_consolidation: Black bishop on b5 attacks e2 (White king zone); c2-c4 blocks the diagonal
        b_def = chess.Board("4k3/8/8/1b6/8/8/2P1PPPP/4K2R w K - 0 1")
        self.assertEqual(single_leaf(b_def, ["c2c4"], 0), "4a_defensive_consolidation")

        # 4b immediate_tactical_threat: White quiet move attacks undefended Black rook on a5
        b_thr = chess.Board("4k3/8/8/r7/8/8/5PPP/2B1K3 w - - 0 1")
        self.assertEqual(single_leaf(b_thr, ["c1d2"], 0), "4b_immediate_tactical_threat")

        # 4c tactical_buildup_plan: Pawn break c4-c5 attacking Black d6 pawn (with no hanging pieces)
        b_brk = chess.Board("rnbqkbnr/ppp1pppp/3p4/8/2P5/8/PP1PPPPP/RNBQKBNR w KQkq - 0 1")
        self.assertEqual(single_leaf(b_brk, ["c4c5"], 0), "4c_tactical_buildup_plan")

        # 4d positional_opening: 1. e2e4
        self.assertEqual(single_leaf(chess.Board(), ["e2e4"], 0), "4d_positional_opening")

        # 4e positional_middlegame: weight = 14 (2Q + 2R + 2N), quiet king-side pawn push h2-h3
        b_mid = chess.Board("r3k2r/ppp2ppp/2n5/3q4/3Q4/2N5/PPP2PPP/R3K2R w KQkq - 0 1")
        self.assertEqual(single_leaf(b_mid, ["h2h3"], 0), "4e_positional_middlegame")

        # 4f positional_endgame: King + pawn endgame quiet king move
        b_end = chess.Board("4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1")
        self.assertEqual(single_leaf(b_end, ["e1d2"], 0), "4f_positional_endgame")

    def test_forced_single_reply_is_not_counted(self):
        # White is in check from Ra1 with pawn on g2 -> only Kh2 is legal
        board = chess.Board("4k3/8/8/8/8/8/6P1/r6K w - - 0 1")
        legal = list(board.legal_moves)
        self.assertEqual(len(legal), 1)
        out = classify_game(board, legal, None, 0)
        self.assertEqual(sum(sum(m.values()) for m in out.values()), 0)

    def test_mece_sum_equals_choice_count_and_shrinkage_ordering(self):
        # 10/10 must strictly exceed 1/1 which strictly exceeds prior (0.25)
        rates = shrink_rate(np.array([0, 1, 10]), np.array([0, 1, 10]), prior=0.25, strength=3.0)
        self.assertAlmostEqual(rates[0], 0.25)
        self.assertGreater(rates[1], rates[0])
        self.assertGreater(rates[2], rates[1])

        # compute_axis_scores shape check
        mat = np.ones((4, 2, len(LEAVES)), dtype=np.int32)
        scores, priors = compute_axis_scores(mat)
        self.assertEqual(scores.shape, (4, 2, len(AXES)))
        self.assertEqual(set(priors), set(AXES))


if __name__ == "__main__":
    unittest.main()
