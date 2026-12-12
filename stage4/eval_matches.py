"""Parallel color-reversed match runner, MECE style audit, and optional Stockfish check.

Plays paired games (each start played twice with swapped colors) between two Dual-Head
NNUE engines, evaluates every post-prefix move with the locked Stage 1 phase splitter
and Stage 2 MECE decision tree, and optionally audits move quality with Stockfish 19.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import math
import multiprocessing
from pathlib import Path
import random
import shutil
import sys
import time

import chess
import chess.engine
import numpy as np
import torch

DEC12_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEC12_ROOT.parent
for sub in ("stage1", "stage2", "stage3"):
    p = str(DEC12_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dual_nnue import DualNNUEEvaluator
from dual_search import search_dual
from move_tree import AXES, BRANCHES, LEAVES, SIDES, classify_game
from phase_rules import PHASES, split_game


DEFAULT_STARTS = PROJECT_ROOT / "data/derived/stage4-starts-v1/starts.jsonl"
DEFAULT_STOCKFISH = Path("/opt/homebrew/bin/stockfish")

_EV_A: DualNNUEEvaluator | None = None
_EV_B: DualNNUEEvaluator | None = None
_CFG: dict = {}


def load_starts(starts_path: Path, split: str) -> list[dict]:
    rows = []
    with starts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r["split"] == split:
                rows.append(r)
    if not rows:
        raise ValueError(f"No starts found for split={split!r} in {starts_path}")
    return rows


def _init_match_worker(
    ckpt_a: str,
    depth_a: int,
    style_a: float,
    ckpt_b: str,
    depth_b: int,
    style_b: float,
    max_plies: int,
) -> None:
    global _EV_A, _EV_B, _CFG
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _EV_A = DualNNUEEvaluator(ckpt_a, cache_size=32_768)
    _EV_B = _EV_A if ckpt_b == ckpt_a else DualNNUEEvaluator(ckpt_b, cache_size=32_768)
    _CFG = {
        "depth_a": depth_a,
        "style_a": style_a,
        "depth_b": depth_b,
        "style_b": style_b,
        "max_plies": max_plies,
    }


def post_prefix_mece_counts(
    initial_fen: str, prefix_ucis: list[str], played_ucis: list[str]
) -> tuple[dict[tuple[str, str], dict[str, int]], dict[str, int]]:
    """Return exact Stage 2 MECE leaf counts strictly over played_ucis (excluding prefix)."""
    start_board = chess.Board(initial_fen)
    prefix_moves = [chess.Move.from_uci(u) for u in prefix_ucis]
    played_moves = [chess.Move.from_uci(u) for u in played_ucis]
    all_moves = prefix_moves + played_moves
    phases = split_game(start_board, all_moves)
    full_counts = classify_game(start_board, all_moves, phases.middlegame_ply, phases.endgame_ply)

    if prefix_moves:
        n_pre = len(prefix_moves)
        mid_p = phases.middlegame_ply if (phases.middlegame_ply is not None and phases.middlegame_ply <= n_pre) else None
        end_p = phases.endgame_ply if (phases.endgame_ply is not None and phases.endgame_ply <= n_pre) else None
        pre_counts = classify_game(start_board, prefix_moves, mid_p, end_p)
        diff: dict[tuple[str, str], dict[str, int]] = {}
        for key, vals in full_counts.items():
            pvals = pre_counts.get(key, {})
            diff[key] = {leaf: max(0, vals[leaf] - pvals.get(leaf, 0)) for leaf in LEAVES}
    else:
        diff = full_counts

    phase_pos = phases.phase_counts()
    return diff, phase_pos


def _play_one_game(job: tuple[dict, bool]) -> dict:
    """Play one game from start; a_is_white=True means engine A plays White, B plays Black."""
    assert _EV_A is not None and _EV_B is not None
    start, a_is_white = job
    board = chess.Board(start["initial_fen"])
    for uci in start["uci_prefix"]:
        board.push_uci(uci)

    played: list[str] = []
    fens_a: list[tuple[str, str]] = []  # (fen_before_move, move_uci) played by A
    max_plies = _CFG["max_plies"]

    for _ in range(max_plies):
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            break
        a_turn = (board.turn == chess.WHITE) == a_is_white
        if a_turn:
            res = search_dual(board, _EV_A, depth=_CFG["depth_a"], style_weight=_CFG["style_a"])
        else:
            res = search_dual(board, _EV_B, depth=_CFG["depth_b"], style_weight=_CFG["style_b"])
        if res.move is None:
            break
        uci = res.move.uci()
        if a_turn:
            fens_a.append((board.fen(), uci))
        played.append(uci)
        board.push(res.move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        white_score = 0.5
        term = "adjudicated_draw" if outcome is None else outcome.termination.name.lower()
    else:
        white_score = 1.0 if outcome.winner == chess.WHITE else 0.0
        term = outcome.termination.name.lower()

    a_score = white_score if a_is_white else (1.0 - white_score)
    mece_diff, _ = post_prefix_mece_counts(start["initial_fen"], start["uci_prefix"], played)

    # Collapse phase dimension into per-side leaf totals for match audit
    side_leaves = {"white": [0] * len(LEAVES), "black": [0] * len(LEAVES)}
    for (side, _ph), lmap in mece_diff.items():
        for i, leaf in enumerate(LEAVES):
            side_leaves[side][i] += lmap[leaf]

    return {
        "start_id": start["start_id"],
        "family": start["family"],
        "a_is_white": a_is_white,
        "a_score": a_score,
        "white_score": white_score,
        "played_plies": len(played),
        "termination": term,
        "side_leaves": side_leaves,
        "fens_a": fens_a,
    }


def summarize_mece_rates(leaf_totals: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Convert raw leaf total arrays per side into all 17 MECE axis rates."""
    idx = {name: i for i, name in enumerate(LEAVES)}
    out: dict[str, dict[str, float]] = {}
    for side, counts in leaf_totals.items():
        total = float(counts.sum())
        rates: dict[str, float] = {"total_choices": int(total)}
        for axis in AXES:
            if axis in idx:
                rates[axis] = float(counts[idx[axis]] / total) if total > 0 else 0.0
            elif axis in BRANCHES:
                c = sum(float(counts[idx[k]]) for k in BRANCHES[axis])
                rates[axis] = c / total if total > 0 else 0.0
            elif axis == "cond_neglect_recapture":
                c1a = float(counts[idx["1a_passive_recapture"]])
                c1b = float(counts[idx["1b_active_neglect_recapture"]])
                rates[axis] = c1b / (c1a + c1b) if (c1a + c1b) > 0 else 0.0
        out[side] = rates
    return out


def compute_target_axis_score(mece_rates: dict[str, dict[str, float]], target_axes: list[tuple[str, str]]) -> float:
    """Mean MECE rate across requested (side, axis) pairs."""
    if not target_axes:
        return 0.0
    return float(np.mean([mece_rates[side][axis] for side, axis in target_axes]))


def parse_target_axes(spec: str | None) -> list[tuple[str, str]]:
    if not spec:
        return []
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        side, axis = item.split(":", 1)
        if side not in SIDES or axis not in AXES:
            raise ValueError(f"Invalid target axis {item!r}; expected side:axis from {SIDES} x {AXES}")
        out.append((side, axis))
    return out


def run_stockfish_audit(
    samples: list[tuple[str, str]],
    *,
    stockfish_path: Path = DEFAULT_STOCKFISH,
    max_samples: int = 160,
    depth: int = 10,
    seed: int = 20261212,
) -> dict | None:
    """Measure average centipawn loss (ACPL) and blunder rate (>=200cp) of engine A moves."""
    if not samples or not stockfish_path.is_file():
        return None
    rng = random.Random(seed)
    chosen = samples if len(samples) <= max_samples else rng.sample(samples, max_samples)
    losses = []
    blunders = 0
    with chess.engine.SimpleEngine.popen_uci(str(stockfish_path)) as engine:
        engine.configure({"Threads": 2, "Hash": 64})
        for fen, move_uci in chosen:
            board = chess.Board(fen)
            move = chess.Move.from_uci(move_uci)
            if not board.is_legal(move):
                continue
            info_best = engine.analyse(board, chess.engine.Limit(depth=depth))
            cp_best = info_best["score"].pov(board.turn).score(mate_score=10000)
            board.push(move)
            info_after = engine.analyse(board, chess.engine.Limit(depth=max(1, depth - 1)))
            cp_played = -info_after["score"].pov(board.turn).score(mate_score=10000)
            # Cap extreme mate swings so ACPL stays interpretable
            loss = max(0.0, min(1000.0, float(cp_best - cp_played)))
            losses.append(loss)
            if loss >= 200.0:
                blunders += 1
    if not losses:
        return None
    arr = np.asarray(losses, dtype=np.float64)
    return {
        "positions": len(losses),
        "stockfish_depth": depth,
        "acpl": round(float(arr.mean()), 2),
        "median_cpl": round(float(np.median(arr)), 2),
        "blunder_rate_200cp": round(blunders / len(losses), 4),
    }


def evaluate_match(
    *,
    ckpt_a: Path,
    ckpt_b: Path,
    starts_path: Path = DEFAULT_STARTS,
    split: str = "validation",
    depth_a: int = 2,
    style_a: float = 0.5,
    depth_b: int = 2,
    style_b: float = 0.5,
    max_plies: int = 160,
    workers: int = 8,
    target_axes: list[tuple[str, str]] | None = None,
    stockfish_samples: int = 0,
    stockfish_depth: int = 10,
) -> dict:
    started = time.monotonic()
    starts = load_starts(starts_path, split)
    jobs = [(s, True) for s in starts] + [(s, False) for s in starts]

    games: list[dict] = []
    if workers <= 1:
        _init_match_worker(str(ckpt_a), depth_a, style_a, str(ckpt_b), depth_b, style_b, max_plies)
        for job in jobs:
            games.append(_play_one_game(job))
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=ctx,
            initializer=_init_match_worker,
            initargs=(str(ckpt_a), depth_a, style_a, str(ckpt_b), depth_b, style_b, max_plies),
        ) as ex:
            futs = [ex.submit(_play_one_game, j) for j in jobs]
            for fut in as_completed(futs):
                games.append(fut.result())

    wins = sum(1 for g in games if g["a_score"] == 1.0)
    draws = sum(1 for g in games if g["a_score"] == 0.5)
    losses = sum(1 for g in games if g["a_score"] == 0.0)
    score_rate = (wins + 0.5 * draws) / len(games)
    a_white_score = float(np.mean([g["a_score"] for g in games if g["a_is_white"]]))
    a_black_score = float(np.mean([g["a_score"] for g in games if not g["a_is_white"]]))

    clamped = min(max(score_rate, 1e-4), 1.0 - 1e-4)
    elo_diff = -400.0 * math.log10(1.0 / clamped - 1.0)

    # Aggregate post-prefix MECE counts separately for Engine A and Engine B by color
    a_leaves = {"white": np.zeros(len(LEAVES), dtype=np.int64), "black": np.zeros(len(LEAVES), dtype=np.int64)}
    b_leaves = {"white": np.zeros(len(LEAVES), dtype=np.int64), "black": np.zeros(len(LEAVES), dtype=np.int64)}
    all_fens_a: list[tuple[str, str]] = []
    term_counts = Counter()
    for g in games:
        term_counts[g["termination"]] += 1
        all_fens_a.extend(g["fens_a"])
        if g["a_is_white"]:
            a_leaves["white"] += np.asarray(g["side_leaves"]["white"], dtype=np.int64)
            b_leaves["black"] += np.asarray(g["side_leaves"]["black"], dtype=np.int64)
        else:
            a_leaves["black"] += np.asarray(g["side_leaves"]["black"], dtype=np.int64)
            b_leaves["white"] += np.asarray(g["side_leaves"]["white"], dtype=np.int64)

    a_mece = summarize_mece_rates(a_leaves)
    b_mece = summarize_mece_rates(b_leaves)
    result = {
        "split": split,
        "games": len(games),
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score_rate": round(score_rate, 4),
        "a_white_score": round(a_white_score, 4),
        "a_black_score": round(a_black_score, 4),
        "elo_diff_vs_b": round(elo_diff, 1),
        "avg_played_plies": round(float(np.mean([g["played_plies"] for g in games])), 1),
        "terminations": dict(sorted(term_counts.items())),
        "engine_a": {"checkpoint": str(ckpt_a), "depth": depth_a, "style_weight": style_a, "mece": a_mece},
        "engine_b": {"checkpoint": str(ckpt_b), "depth": depth_b, "style_weight": style_b, "mece": b_mece},
        "wall_seconds": round(time.monotonic() - started, 2),
    }
    if target_axes:
        a_target = compute_target_axis_score(a_mece, target_axes)
        b_target = compute_target_axis_score(b_mece, target_axes)
        result["target_axes"] = [f"{s}:{ax}" for s, ax in target_axes]
        result["a_target_style_score"] = round(a_target, 5)
        result["b_target_style_score"] = round(b_target, 5)
        result["target_style_delta"] = round(a_target - b_target, 5)
    if stockfish_samples > 0:
        sf = run_stockfish_audit(all_fens_a, max_samples=stockfish_samples, depth=stockfish_depth)
        if sf is not None:
            result["stockfish_a"] = sf
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-a", type=Path, required=True)
    parser.add_argument("--ckpt-b", type=Path, required=True)
    parser.add_argument("--starts", type=Path, default=DEFAULT_STARTS)
    parser.add_argument("--split", choices=("validation", "test", "self_play"), default="validation")
    parser.add_argument("--depth-a", type=int, default=2)
    parser.add_argument("--style-a", type=float, default=0.5)
    parser.add_argument("--depth-b", type=int, default=2)
    parser.add_argument("--style-b", type=float, default=0.5)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--target-axes", default="")
    parser.add_argument("--stockfish-samples", type=int, default=0)
    parser.add_argument("--stockfish-depth", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    res = evaluate_match(
        ckpt_a=args.ckpt_a,
        ckpt_b=args.ckpt_b,
        starts_path=args.starts,
        split=args.split,
        depth_a=args.depth_a,
        style_a=args.style_a,
        depth_b=args.depth_b,
        style_b=args.style_b,
        max_plies=args.max_plies,
        workers=args.workers,
        target_axes=parse_target_axes(args.target_axes),
        stockfish_samples=args.stockfish_samples,
        stockfish_depth=args.stockfish_depth,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("engine_a", "engine_b")}, indent=2))


if __name__ == "__main__":
    main()
