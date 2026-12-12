"""End-to-end unit tests for Stage 4 Dual-Head labeling, Phase 1-3 training, matches, and bot."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest

import chess

DEC12_ROOT = Path(__file__).resolve().parents[1]
for sub in ("stage1", "stage2", "stage3", "stage4", "tests"):
    p = str(DEC12_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from bot import BetalBot
from eval_matches import evaluate_match, parse_target_axes
from label_phase1 import label_historical_positions
from prepare_stage3_cache import build_stage3_cache
from test_stage3_dual_teacher import _make_synthetic_fixture
from train_crazy_teacher import train as train_teacher
from train_phase1 import train_phase1
from train_selfplay import run_phases_2_and_3


def _build_mini_frozen_sqlite(root: Path) -> Path:
    """Create a tiny games.sqlite matching _make_synthetic_fixture's 12 games."""
    release = root / "frozen"
    release.mkdir(parents=True)
    openings = [
        ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"],
        ["d2d4", "d7d5", "c2c4", "e7e6", "b1c3", "g8f6"],
        ["c2c4", "e7e5", "b1c3", "g8f6", "g2g3", "d7d5"],
        ["g1f3", "d7d5", "g2g3", "g8f6", "f1g2", "c7c6"],
        ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"],
        ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],
        ["e2e4", "e7e6", "d2d4", "d7d5", "b1c3", "g8f6"],
        ["e2e4", "c7c6", "d2d4", "d7d5", "b1c3", "d5e4"],
        ["f2f4", "d7d5", "g1f3", "g8f6", "e2e3", "g7g6"],
        ["b2b3", "e7e5", "c1b2", "b8c6", "e2e3", "g8f6"],
        ["g2g3", "d7d5", "f1g2", "e7e5", "d2d3", "g8f6"],
        ["e2e4", "g7g6", "d2d4", "f8g7", "b1c3", "d7d6"],
    ]
    with closing(sqlite3.connect(release / "games.sqlite")) as db:
        db.execute("CREATE TABLE boards (board_id INTEGER PRIMARY KEY, fen TEXT NOT NULL)")
        db.execute("CREATE TABLE games (game_id INTEGER PRIMARY KEY, start_board_id INTEGER NOT NULL, ply_count INTEGER NOT NULL)")
        db.execute("CREATE TABLE moves (game_id INTEGER NOT NULL, ply INTEGER NOT NULL, uci TEXT NOT NULL)")
        db.execute("INSERT INTO boards VALUES (1, ?)", (chess.STARTING_FEN,))
        for idx, ucis in enumerate(openings):
            gid = 101 + idx
            db.execute("INSERT INTO games VALUES (?, 1, ?)", (gid, len(ucis)))
            for ply, uci in enumerate(ucis, 1):
                db.execute("INSERT INTO moves VALUES (?, ?, ?)", (gid, ply, uci))
        db.commit()
    return release


def _build_mini_starts(root: Path) -> Path:
    path = root / "starts.jsonl"
    rows = [
        {"start_id": "sp1", "split": "self_play", "family": "opening", "initial_fen": chess.STARTING_FEN, "uci_prefix": ["e2e4", "e7e5"]},
        {"start_id": "sp2", "split": "self_play", "family": "endgame", "initial_fen": "4k3/4p3/8/8/8/8/4P3/4K2R w K - 0 1", "uci_prefix": []},
        {"start_id": "va1", "split": "validation", "family": "opening", "initial_fen": chess.STARTING_FEN, "uci_prefix": ["d2d4", "d7d5"]},
        {"start_id": "te1", "split": "test", "family": "opening", "initial_fen": chess.STARTING_FEN, "uci_prefix": ["c2c4", "e7e5"]},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class TestStage4EndToEnd(unittest.TestCase):
    def test_depth_guard_rejects_scoring_leq_play(self) -> None:
        with self.assertRaises(ValueError):
            run_phases_2_and_3(
                teacher_ckpt=Path("unused.pt"),
                phase1_ckpt=Path("unused.pt"),
                phase1_labels=Path("unused"),
                starts_path=Path("unused.jsonl"),
                out_dir=Path("unused_out"),
                target_axes_spec="",
                play_depth=2,
                teacher_depth=2,
                self_depth=3,
            )

    def test_stage4_phase1_to_phase3_and_bot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pos_dir, phases_csv, mece_path, ranking_csv = _make_synthetic_fixture(root)
            release = _build_mini_frozen_sqlite(root)
            starts = _build_mini_starts(root)

            # Build Stage 3 cache + train mini Crazy Teacher
            s3_cache = root / "s3-cache"
            build_stage3_cache(
                positions_dir=pos_dir,
                phases_csv=phases_csv,
                mece_cache=mece_path,
                ranking_csv=ranking_csv,
                out_dir=s3_cache,
            )
            s3_run = root / "s3-fit"
            train_teacher(
                argparse.Namespace(
                    cache=s3_cache,
                    run=s3_run,
                    epochs=1,
                    min_epochs=1,
                    patience=1,
                    min_delta=1e-4,
                    batch_size=16,
                    learning_rate=0.05,
                    value_weight=0.4,
                    style_weight=0.6,
                    seed=7,
                    validation_only=False,
                    threads=2,
                )
            )

            # Stage 4 Phase 1 labeling (stratified max_games=6, workers=1, depth=1 for speed)
            labels_dir = root / "s4-labels"
            l_manifest = label_historical_positions(
                stage3_run=s3_run,
                stage3_cache=s3_cache,
                release_dir=release,
                out_dir=labels_dir,
                teacher_depth=1,
                style_weight=0.6,
                max_games=6,
                workers=1,
                seed=7,
            )
            self.assertEqual(l_manifest["games"], 6)
            self.assertGreater(l_manifest["split_counts"]["train"]["games"], 0)
            self.assertGreater(l_manifest["split_counts"]["validation"]["games"], 0)
            self.assertGreater(l_manifest["split_counts"]["test"]["games"], 0)

            # Stage 4 Phase 1 training
            p1_run = root / "s4-p1"
            p1_rep = train_phase1(
                labels_dir=labels_dir,
                run_dir=p1_run,
                epochs=2,
                min_epochs=1,
                patience=2,
                batch_size=16,
                learning_rate=0.05,
                seed=7,
                threads=2,
            )
            p1_ckpt = p1_run / "student-phase1.pt"
            self.assertTrue(p1_ckpt.is_file())
            self.assertIn("outcome_brier", p1_rep["test"])

            # Stage 4 Phases 2 & 3 with play=1, teacher=2, self=2, workers=1
            sp_run = root / "s4-sp"
            sp_rep = run_phases_2_and_3(
                teacher_ckpt=s3_run / "teacher.pt",
                phase1_ckpt=p1_ckpt,
                phase1_labels=labels_dir,
                starts_path=starts,
                out_dir=sp_run,
                target_axes_spec="white:4b_immediate_tactical_threat,black:4a_defensive_consolidation",
                play_depth=1,
                teacher_depth=2,
                self_depth=2,
                p2_rounds=1,
                p3_rounds=1,
                epochs_per_round=1,
                positions_per_round=20,
                anchor_ratio=0.15,
                max_plies=16,
                diversity_plies=2,
                workers=1,
                seed=7,
            )
            p3_ckpt = sp_run / "student-phase3.pt"
            self.assertTrue((sp_run / "student-phase2.pt").is_file())
            self.assertTrue(p3_ckpt.is_file())
            self.assertEqual(sp_rep["phase2_selected_round"], 1)
            self.assertEqual(sp_rep["phase3_selected_round"], 1)

            # Match evaluator on test split
            m_res = evaluate_match(
                ckpt_a=p3_ckpt,
                ckpt_b=p1_ckpt,
                starts_path=starts,
                split="test",
                depth_a=1,
                style_a=0.5,
                depth_b=1,
                style_b=0.0,
                max_plies=16,
                workers=1,
                target_axes=parse_target_axes("white:4b_immediate_tactical_threat,black:4a_defensive_consolidation"),
            )
            self.assertEqual(m_res["games"], 2)
            self.assertIn("a_target_style_score", m_res)

            # Bot smoke test
            bot = BetalBot(p3_ckpt, depth=2, style_weight=0.5)
            out = bot.choose_move(chess.Board())
            self.assertIsNotNone(out.move)
            self.assertIn(out.move, chess.Board().legal_moves)


if __name__ == "__main__":
    unittest.main()
