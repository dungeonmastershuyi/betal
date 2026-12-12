"""Unit tests for Stage 3 Dual-Head NNUE, parity-safe search, cache builder, and trainer."""

from __future__ import annotations

import argparse
from contextlib import closing
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import chess
import numpy as np
import torch

DEC12_ROOT = Path(__file__).resolve().parents[1]
for sub in ("stage1", "stage2", "stage3"):
    p = str(DEC12_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from ceta_mapping import CETA_VERSION
from dual_nnue import (
    ARCHITECTURE,
    DualEval,
    DualHeadNNUE,
    DualNNUEEvaluator,
    FEATURE_SET,
    PADDING,
    SLOT_COUNT,
    halfkp,
    load_dual_model,
)
from dual_search import MATE_SCORE, search_dual
from move_tree import EVALUATOR_VERSION, LEAVES, SIDES
from phase_rules import PHASES, RULE_VERSION
from prepare_stage3_cache import build_stage3_cache, sha256
from train_crazy_teacher import train as train_teacher


def _make_synthetic_fixture(root: Path) -> tuple[Path, Path, Path, Path]:
    """Create a complete, checksum-valid mini fixture (12 games: 8 train, 2 val, 2 test)."""
    pos_dir = root / "positions"
    pos_dir.mkdir(parents=True)

    # Generate 12 short legal games with distinct opening moves & outcomes
    openings = [
        (["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"], 1.0),
        (["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"], 0.5),
        (["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"], 0.0),
        (["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c6"], 1.0),
        (["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"], 0.5),
        (["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"], 0.0),
        (["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"], 1.0),
        (["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"], 0.5),
        (["f2f4", "d7d5", "g1f3", "g8f6", "e2e3", "g7g6"], 0.0),
        (["b2b3", "e7e5", "c1b2", "b8c6", "e2e3", "g8f6"], 1.0),
        (["g2g3", "d7d5", "f1g2", "e7e5", "d2d3", "g8f6"], 0.5),
        (["e2e4", "g7g6", "d2d4", "f8g7", "b1c3", "d7d6"], 0.0),
    ]

    feat_rows = []
    gid_rows = []
    res_rows = []
    phase_rows = []
    split_rows = []
    game_ids = list(range(101, 101 + len(openings)))

    for idx, (gid, (ucis, white_res)) in enumerate(zip(game_ids, openings, strict=True)):
        board = chess.Board()
        boards = [board.copy()]
        for uci in ucis:
            board.push_uci(uci)
            boards.append(board.copy())
        for ply, b in enumerate(boards):
            arr = np.full((2, SLOT_COUNT), PADDING, dtype=np.uint16)
            us = halfkp(b, b.turn)
            them = halfkp(b, not b.turn)
            arr[0, : len(us)] = us
            arr[1, : len(them)] = them
            feat_rows.append(arr)
            gid_rows.append(gid)
            res_rows.append(white_res if b.turn == chess.WHITE else 1.0 - white_res)
        # Synthetic Stage 1 boundaries: middlegame at ply 2, endgame at ply 4
        phase_rows.append((RULE_VERSION, "synthetic", "0" * 64, gid, "", len(ucis), 2, "material", 4, "material"))
        split = "train" if idx < 8 else ("validation" if idx < 10 else "test")
        split_rows.append((gid, split))

    features = np.stack(feat_rows, axis=0)
    game_id = np.asarray(gid_rows, dtype=np.int32)
    result = np.asarray(res_rows, dtype=np.float32)

    np.save(pos_dir / "features.npy", features, allow_pickle=False)
    np.save(pos_dir / "game_id.npy", game_id, allow_pickle=False)
    np.save(pos_dir / "result.npy", result, allow_pickle=False)
    with (pos_dir / "game-split.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("game_id", "split"))
        w.writerows(split_rows)

    pos_manifest = {
        "format": "synthetic-test-v1",
        "positions": int(len(game_id)),
        "games": len(game_ids),
        "feature_set": FEATURE_SET,
        "files": {
            name: {
                "bytes": (pos_dir / name).stat().st_size,
                "sha256": sha256(pos_dir / name),
            }
            for name in ("features.npy", "game_id.npy", "result.npy", "game-split.csv")
        },
    }
    (pos_dir / "manifest.json").write_text(json.dumps(pos_manifest, indent=2), encoding="utf-8")

    # Stage 1 phases CSV
    phases_csv = root / "phases.csv"
    with phases_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ("rule_version", "source", "source_sha256", "game_id", "pgn_game",
             "ply_count", "middlegame_ply", "middlegame_reason", "endgame_ply", "endgame_reason")
        )
        w.writerows(phase_rows)

    # Stage 2 MECE SQLite cache with distinct White vs Black phase distinctiveness
    mece_path = root / "mece.sqlite"
    leaf_cols = ", ".join(f'"{leaf}" INTEGER NOT NULL' for leaf in LEAVES)
    with closing(sqlite3.connect(mece_path)) as db:
        db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE games (game_id INTEGER PRIMARY KEY)")
        db.execute(f"CREATE TABLE leaf_counts (game_id INTEGER NOT NULL, side TEXT NOT NULL, phase TEXT NOT NULL, {leaf_cols})")
        db.executemany(
            "INSERT INTO metadata VALUES (?, ?)",
            [("evaluator_version", EVALUATOR_VERSION), ("leaves", json.dumps(list(LEAVES)))],
        )
        db.executemany("INSERT INTO games VALUES (?)", [(g,) for g in game_ids])
        for i, gid in enumerate(game_ids):
            for side in SIDES:
                for ph in PHASES:
                    vals = [1] * len(LEAVES)
                    # Make White distinctive in middlegame, Black distinctive in endgame
                    if side == "white" and ph == "middlegame":
                        vals[2 + (i % 3)] = 15
                    elif side == "black" and ph == "endgame":
                        vals[9 + (i % 3)] = 15
                    placeholders = ", ".join("?" for _ in range(3 + len(LEAVES)))
                    db.execute(f"INSERT INTO leaf_counts VALUES ({placeholders})", [gid, side, ph, *vals])
        db.commit()

    # Stage 2 ranking CSV + JSON receipt
    ranking_csv = root / "ranking.csv"
    raw_weights = np.linspace(1.0, 5.0, len(game_ids))
    probs = raw_weights / raw_weights.sum()
    order = np.argsort(-probs, kind="stable")
    with ranking_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("rank", "game_id", "softmax"))
        for rank, idx in enumerate(order, 1):
            w.writerow((rank, game_ids[idx], f"{probs[idx]:.17g}"))
    ranking_csv.with_suffix(".json").write_text(
        json.dumps(
            {
                "prompt": "White plays active tactical middlegame plans while Black simplifies in the endgame",
                "checkpoint_sha256": "a" * 64,
                "export_sha256": sha256(ranking_csv),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return pos_dir, phases_csv, mece_path, ranking_csv


class TestDualHeadSearchAndParity(unittest.TestCase):
    def test_parity_consistency_odd_and_even_depths_white_and_black(self) -> None:
        """Root player must consistently prefer the high-style move across depths 1, 2, 3, and 4."""
        # Non-insufficient-material position where White can put knight on c3 (high u_white)
        # without Black being able to capture it in <= 4 plies.
        board_w = chess.Board("4k3/7p/8/8/8/8/7P/1N2K3 w - - 0 1")

        def eval_white_style(b: chess.Board) -> DualEval:
            has_n_c3 = b.piece_at(chess.C3) == chess.Piece(chess.KNIGHT, chess.WHITE)
            return DualEval(
                value_stm=0.0,
                u_white=0.90 if has_n_c3 else 0.10,
                u_black=0.20,
            )

        expected_j = 0.6 * (2.0 * 0.90 - 1.0)
        for depth in (1, 2, 3, 4):
            res = search_dual(board_w, eval_white_style, depth=depth, style_weight=0.6)
            self.assertEqual(res.move, chess.Move.from_uci("b1c3"), f"Depth {depth} failed White parity check")
            self.assertEqual(res.depth, depth)
            self.assertAlmostEqual(res.score, expected_j, places=6)
            self.assertAlmostEqual(res.value_root, 0.0, places=6)
            self.assertAlmostEqual(res.u_white, 0.90, places=6)
            self.assertAlmostEqual(res.u_black, 0.20, places=6)

        # Symmetrically for Black to move: Black's knight on c6 gives high u_black, independent of u_white.
        board_b = chess.Board("1n2k3/7p/8/8/8/8/7P/4K3 b - - 0 1")

        def eval_black_style(b: chess.Board) -> DualEval:
            has_n_c6 = b.piece_at(chess.C6) == chess.Piece(chess.KNIGHT, chess.BLACK)
            return DualEval(
                value_stm=0.0,
                u_white=0.15,
                u_black=0.92 if has_n_c6 else 0.08,
            )

        expected_jb = 0.6 * (2.0 * 0.92 - 1.0)
        for depth in (1, 2, 3, 4):
            res = search_dual(board_b, eval_black_style, depth=depth, style_weight=0.6)
            self.assertEqual(res.move, chess.Move.from_uci("b8c6"), f"Depth {depth} failed Black parity check")
            self.assertAlmostEqual(res.score, expected_jb, places=6)
            self.assertAlmostEqual(res.u_black, 0.92, places=6)
            self.assertAlmostEqual(res.u_white, 0.15, places=6)

    def test_compound_prompt_sides_pursue_distinct_styles(self) -> None:
        """One DualEval model lets White maximize u_white while Black maximizes u_black."""
        def compound_eval(b: chess.Board) -> DualEval:
            w_good = b.piece_at(chess.C3) == chess.Piece(chess.KNIGHT, chess.WHITE)
            b_good = b.piece_at(chess.C6) == chess.Piece(chess.KNIGHT, chess.BLACK)
            return DualEval(value_stm=0.0, u_white=0.95 if w_good else 0.10, u_black=0.95 if b_good else 0.10)

        w_res = search_dual(chess.Board("1n2k3/8/8/8/8/8/8/1N2K3 w - - 0 1"), compound_eval, depth=2, style_weight=0.6)
        b_res = search_dual(chess.Board("1n2k3/8/8/8/8/8/8/1N2K3 b - - 0 1"), compound_eval, depth=2, style_weight=0.6)
        self.assertEqual(w_res.move, chess.Move.from_uci("b1c3"))
        self.assertEqual(b_res.move, chess.Move.from_uci("b8c6"))

    def test_checkmate_strictly_dominates_style(self) -> None:
        """Forced mate-in-1 must override even style_weight=0.95 with zero style on the mate board."""
        board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")  # Ra8#
        def anti_mate_style(b: chess.Board) -> DualEval:
            return DualEval(value_stm=0.0, u_white=0.0 if b.is_checkmate() else 1.0, u_black=0.5)

        res = search_dual(board, anti_mate_style, depth=2, style_weight=0.95)
        self.assertEqual(res.move, chess.Move.from_uci("a1a8"))
        self.assertGreater(res.score, MATE_SCORE - 10)
        self.assertEqual(res.value_root, 1.0)

    def test_dual_evaluator_slot_orientation_for_white_and_black_to_move(self) -> None:
        """DualNNUEEvaluator maps (u_stm, u_opp) -> (u_white, u_black) accurately for both turns."""
        model = DualHeadNNUE()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.value_out.bias.fill_(1.0)
            model.style_out.bias.copy_(torch.tensor([2.0, -2.0]))

        ev = DualNNUEEvaluator(model)
        w_out = ev(chess.Board())
        b_board = chess.Board()
        b_board.push_uci("e2e4")
        b_out = ev(b_board)

        hi = 1.0 / (1.0 + math.exp(-2.0))
        lo = 1.0 / (1.0 + math.exp(2.0))
        val = math.tanh(0.5)
        self.assertAlmostEqual(w_out.value_stm, val, places=6)
        self.assertAlmostEqual(w_out.u_white, hi, places=6)
        self.assertAlmostEqual(w_out.u_black, lo, places=6)
        self.assertAlmostEqual(b_out.value_stm, val, places=6)
        self.assertAlmostEqual(b_out.u_white, lo, places=6)
        self.assertAlmostEqual(b_out.u_black, hi, places=6)


class TestStage3CacheAndTrainer(unittest.TestCase):
    def test_prepare_cache_and_train_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pos_dir, phases_csv, mece_path, ranking_csv = _make_synthetic_fixture(root)
            cache_dir = root / "stage3-cache"
            manifest = build_stage3_cache(
                positions_dir=pos_dir,
                phases_csv=phases_csv,
                mece_cache=mece_path,
                ranking_csv=ranking_csv,
                out_dir=cache_dir,
            )
            self.assertEqual(manifest["ceta_version"], CETA_VERSION)
            self.assertEqual(manifest["games"], 12)
            self.assertEqual(manifest["positions"], 12 * 7)

            style_stm = np.load(cache_dir / "style_stm.npy")
            style_opp = np.load(cache_dir / "style_opp.npy")
            phase_id = np.load(cache_dir / "phase_id.npy")
            # For game 0 (7 positions: boundary 0..6):
            # Boundary 2 (White to move, middlegame) vs boundary 3 (Black to move, middlegame):
            # White's middlegame style == style_stm[2] == style_opp[3], Black's == style_opp[2] == style_stm[3].
            self.assertEqual(int(phase_id[2]), 1)
            self.assertEqual(int(phase_id[3]), 1)
            self.assertAlmostEqual(float(style_stm[2]), float(style_opp[3]), places=6)
            self.assertAlmostEqual(float(style_opp[2]), float(style_stm[3]), places=6)
            # White was made distinctive in middlegame, so White's middlegame style > Black's middlegame style
            self.assertGreater(float(style_stm[2]), float(style_opp[2]))
            # Boundary 4 (White to move, endgame): Black was made distinctive in endgame, so style_opp[4] > style_stm[4]
            self.assertEqual(int(phase_id[4]), 2)
            self.assertGreater(float(style_opp[4]), float(style_stm[4]))

            # Train Dual-Head Crazy Teacher for 2 epochs
            run_dir = root / "stage3-fit"
            args = argparse.Namespace(
                cache=cache_dir,
                run=run_dir,
                epochs=2,
                min_epochs=2,
                patience=2,
                min_delta=1e-4,
                batch_size=16,
                learning_rate=0.05,
                value_weight=0.4,
                style_weight=0.6,
                seed=42,
                validation_only=False,
                threads=2,
            )
            receipt = train_teacher(args)
            self.assertEqual(receipt["trained_epochs"], 2)
            self.assertIn(receipt["selected_epoch"], (1, 2))
            self.assertTrue((run_dir / "teacher.pt").is_file())
            self.assertTrue((run_dir / "complete.json").is_file())
            self.assertTrue((run_dir / "test-game-sides.csv").is_file())
            self.assertIn("test_style_agreement", receipt)

            # Idempotent re-run verifies existing receipt cleanly
            receipt2 = train_teacher(args)
            self.assertEqual(receipt2["files"], receipt["files"])

            # Load trained teacher and execute parity-safe search on real board
            loaded = load_dual_model(run_dir / "teacher.pt")
            ev = DualNNUEEvaluator(loaded)
            res = search_dual(chess.Board(), ev, depth=2, style_weight=0.6)
            self.assertIsNotNone(res.move)
            self.assertIn(res.move, chess.Board().legal_moves)
            self.assertGreaterEqual(res.u_white, 0.0)
            self.assertLessEqual(res.u_white, 1.0)
            self.assertGreaterEqual(res.u_black, 0.0)
            self.assertLessEqual(res.u_black, 1.0)

            # Test resuming from epoch 1 (remove epoch-002, teacher.pt, complete.json)
            (run_dir / "epochs/epoch-002.pt").unlink()
            (run_dir / "teacher.pt").unlink()
            (run_dir / "complete.json").unlink()
            resumed = train_teacher(args)
            self.assertEqual(resumed["trained_epochs"], 2)
            self.assertAlmostEqual(
                resumed["validation"]["total_loss"],
                receipt["validation"]["total_loss"],
                places=5,
            )


if __name__ == "__main__":
    unittest.main()
