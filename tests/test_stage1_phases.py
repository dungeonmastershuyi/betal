"""Unit tests for dec12run Stage 1 standalone game phase rules and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import chess

STAGE1_DIR = Path(__file__).resolve().parents[1] / "stage1"
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from phase_rules import RULE_VERSION, phase_weight, split_game, split_uci_game
from split_phases import build_labels


class PhaseRuleTests(unittest.TestCase):
    def test_standard_start_weight_is_24(self):
        self.assertEqual(phase_weight(chess.Board()), 24)

    def test_short_fools_mate_stays_in_opening(self):
        moves = ["f2f3", "e7e5", "g2g4", "d8h4"]
        b = split_uci_game(chess.STARTING_FEN, moves)
        self.assertEqual(b.ply_count, 4)
        self.assertIsNone(b.middlegame_ply)
        self.assertIsNone(b.endgame_ply)
        self.assertEqual(b.phase_counts(), {"opening": 5, "middlegame": 0, "endgame": 0})
        for ply in range(5):
            self.assertEqual(b.phase_at(ply), "opening")

    def test_early_queen_trade_triggers_middlegame_by_material(self):
        # 1. d4 d5 2. e4 dxe4 3. d5 e6 4. dxe6 Qxd1+ 5. Kxd1 (weight: 24 -> 20 at ply 8 -> 16 <= 18 at ply 9)
        moves = ["d2d4", "d7d5", "e2e4", "d5e4", "d4d5", "e7e6", "d5e6", "d8d1", "e1d1"]
        b = split_uci_game(chess.STARTING_FEN, moves)
        self.assertEqual(b.middlegame_ply, 9)
        self.assertEqual(b.middlegame_reason, "material")

    def test_heavy_piece_six_pieces_is_not_endgame(self):
        # 2Q + 2R + 2B = 6 non-pawn pieces, but weight = 8 + 4 + 2 = 14 (must stay middlegame!)
        board = chess.Board("2r1k2r/5ppp/8/2b1q3/2B1Q3/8/5PPP/4K3 w - - 0 1")
        self.assertEqual(phase_weight(board), 14)
        b = split_game(board, [])
        self.assertEqual(b.middlegame_ply, 0)
        self.assertIsNone(b.endgame_ply)
        self.assertEqual(b.phase_at(0), "middlegame")

    def test_queenless_weight_12_enters_endgame(self):
        # 2R + 2B + 2N (12 weight, 0 queens) -> queenless_material endgame at boundary 0
        board = chess.Board("r1b1k1nr/pppp1ppp/8/8/8/8/PPPP1PPP/R1B1K1NR w - - 0 1")
        # Wait: 4R (8) + 2B (2) + 2N (2) = 12, 0 queens
        self.assertEqual(phase_weight(board), 12)
        b = split_game(board, [])
        self.assertIsNone(b.middlegame_ply)
        self.assertEqual(b.endgame_ply, 0)
        self.assertEqual(b.endgame_reason, "queenless_material")
        self.assertEqual(b.phase_at(0), "endgame")

    def test_promotion_never_reverts_endgame(self):
        # Start in king + pawn + rook endgame (weight 2 <= 8), promote twice to queens -> still endgame
        board = chess.Board("7k/P1P5/8/8/8/8/8/R6K w - - 0 1")
        moves = [chess.Move.from_uci(u) for u in ("a7a8q", "h8h7", "c7c8q")]
        b = split_game(board, moves)
        self.assertEqual(b.endgame_ply, 0)
        self.assertEqual(b.endgame_reason, "material")
        self.assertEqual(b.phase_at(3), "endgame")

    def test_both_developed_triggers_without_ply_cap(self):
        # Both sides develop 3 minors + castle (leaving 4 pieces on rank 1 and 4 on rank 8), weight still 24
        moves = [
            "e2e4", "e7e5",
            "g1f3", "b8c6",
            "f1c4", "g8f6",
            "b1c3", "f8c5",
            "e1g1", "e8g8",
            "d2d3", "d7d6",
            "c1e3", "c8e6",
        ]
        b = split_uci_game(chess.STARTING_FEN, moves)
        self.assertEqual(b.middlegame_ply, 14)
        self.assertEqual(b.middlegame_reason, "both_developed")
        self.assertIsNone(b.endgame_ply)

    def test_boundary_validation(self):
        b = split_uci_game(chess.STARTING_FEN, ["e2e4"])
        with self.assertRaises(ValueError):
            b.phase_at(-1)
        with self.assertRaises(ValueError):
            b.phase_at(2)

    def test_cli_pgn_build_and_manifest(self):
        runs_dir = Path(__file__).resolve().parents[1] / "runs"
        runs_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=runs_dir) as tmp:
            pgn = Path(tmp) / "sample.pgn"
            pgn.write_text(
                '[Event "Test"]\n[White "A"]\n[Black "B"]\n[Result "0-1"]\n\n'
                '1. f3 e5 2. g4 Qh4# 0-1\n',
                encoding="utf-8",
            )
            out = Path(tmp) / "phases.csv"
            summary = build_labels(out, pgn=pgn)
            self.assertEqual(summary["rule_version"], RULE_VERSION)
            self.assertEqual(summary["games"], 1)
            self.assertEqual(summary["positions"], 5)
            with out.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["ply_count"], "4")
            self.assertEqual(rows[0]["middlegame_ply"], "")
            manifest = json.loads(out.with_suffix(".manifest.json").read_text())
            self.assertEqual(manifest["output_sha256"], summary["output_sha256"])


if __name__ == "__main__":
    unittest.main()
