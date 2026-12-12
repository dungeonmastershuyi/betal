"""Stage 4 Phases 2 & 3: Refreshed Dual-Head self-play, deeper PV grading, and validation selection.

Implements Gate 4B:
  - Controlled early-ply diversity across the 81 self_play starts (refreshed every round).
  - Locked Stage 1 phase classification (betal-phase-v2-weighted) with exact phase quotas:
      Phase 2: 45% opening / 50% middlegame / 5% endgame
      Phase 3: 30% opening / 30% middlegame / 40% endgame
  - Deeper PV grading (teacher_depth > play_depth, self_depth > play_depth) via parity-safe search.
  - 15% Phase 1 historical replay anchor per epoch to prevent HalfKP forgetting.
  - Validation-gameplay + Stage 2 MECE style checkpoint selection on the 20 validation starts
    (40 color-reversed games vs. Phase 1 baseline; 20 test starts remain strictly untouched).
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import chess
import numpy as np
import torch
from torch.nn import functional as F

DEC12_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEC12_ROOT.parent
for sub in ("stage1", "stage2", "stage3", "stage4"):
    p = str(DEC12_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dual_nnue import ARCHITECTURE, DualHeadNNUE, DualNNUEEvaluator, FEATURE_SET, PADDING, SLOT_COUNT, halfkp, load_dual_model
from dual_search import search_dual
from eval_matches import DEFAULT_STARTS, evaluate_match, load_starts, parse_target_axes
from phase_rules import PHASES, split_game
from prepare_stage3_cache import sha256
from train_phase1 import Phase1Dataset


PHASE_QUOTAS = {
    2: (0.45, 0.50, 0.05),
    3: (0.30, 0.30, 0.40),
}

_PLAY_EV: DualNNUEEvaluator | None = None
_TEACHER_EV: DualNNUEEvaluator | None = None
_SELF_EV: DualNNUEEvaluator | None = None


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def replace_file(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="tmp-s4sp-", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        write_fn(staged)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path: Path, data: dict | list) -> None:
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    replace_file(path, lambda p: p.write_bytes(raw))


def log_line(path: Path, msg: str) -> None:
    line = f"[{now_iso()}] {msg}\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


def save_checkpoint(path: Path, model: DualHeadNNUE, *, stage: str, prompt: str, meta: dict) -> None:
    ck = {
        "architecture": ARCHITECTURE,
        "feature_set": FEATURE_SET,
        "model_state": model.state_dict(),
        "stage": stage,
        "prompt": prompt,
        "meta": meta,
    }
    replace_file(path, lambda p: torch.save(ck, p))


def _init_play_worker(player_ckpt: str) -> None:
    global _PLAY_EV
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _PLAY_EV = DualNNUEEvaluator(player_ckpt, cache_size=32_768)


def _choose_diverse_move(
    board: chess.Board,
    ev: DualNNUEEvaluator,
    play_depth: int,
    style_weight: float,
    rng: random.Random,
    margin: float = 0.15,
    top_k: int = 3,
) -> chess.Move | None:
    """Pick randomly among top-k moves within `margin` of best at depth max(1, play_depth-1)."""
    moves = list(board.legal_moves)
    if not moves:
        return None
    if len(moves) == 1:
        return moves[0]
    probe_depth = max(1, play_depth - 1)
    scored: list[tuple[float, chess.Move]] = []
    for m in moves:
        r = search_dual(board, ev, depth=probe_depth, style_weight=style_weight, root_moves=[m])
        sc = -1e9 if r.score is None else r.score
        scored.append((sc, m))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_sc = scored[0][0]
    pool = [m for sc, m in scored[:top_k] if sc >= best_sc - margin]
    return rng.choice(pool) if pool else scored[0][1]


def _play_selfplay_game(job: tuple[dict, int, float, int, int, int]) -> list[tuple[str, int, float]]:
    """Play one self-play game and return [(fen, phase_idx, outcome_stm)] for played positions."""
    assert _PLAY_EV is not None
    start, play_depth, style_weight, max_plies, diversity_plies, seed = job
    rng = random.Random(seed)
    board = chess.Board(start["initial_fen"])
    prefix_moves = [chess.Move.from_uci(u) for u in start["uci_prefix"]]
    for m in prefix_moves:
        board.push(m)

    played_moves: list[chess.Move] = []
    played_fens: list[tuple[str, bool]] = []  # (fen, is_white_turn)
    for ply in range(max_plies):
        if board.outcome(claim_draw=True) is not None:
            break
        if ply < diversity_plies:
            move = _choose_diverse_move(board, _PLAY_EV, play_depth, style_weight, rng)
        else:
            res = search_dual(board, _PLAY_EV, depth=play_depth, style_weight=style_weight)
            move = res.move
        if move is None:
            break
        played_fens.append((board.fen(), board.turn == chess.WHITE))
        played_moves.append(move)
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        white_res = 0.5
    else:
        white_res = 1.0 if outcome.winner == chess.WHITE else 0.0

    # Classify exact phase of every boundary using locked Stage 1 rules
    phases = split_game(chess.Board(start["initial_fen"]), prefix_moves + played_moves)
    n_pre = len(prefix_moves)
    rows: list[tuple[str, int, float]] = []
    for k, (fen, is_w) in enumerate(played_fens):
        ph_name = phases.phase_at(n_pre + k)
        ph_idx = PHASES.index(ph_name)
        res_stm = white_res if is_w else (1.0 - white_res)
        rows.append((fen, ph_idx, res_stm))
    return rows


def _init_grade_worker(teacher_ckpt: str, self_ckpt: str | None) -> None:
    global _TEACHER_EV, _SELF_EV
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _TEACHER_EV = DualNNUEEvaluator(teacher_ckpt, cache_size=32_768)
    _SELF_EV = DualNNUEEvaluator(self_ckpt, cache_size=32_768) if self_ckpt else None


def _grade_batch(
    job: tuple[list[str], int, float, int | None, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Grade unique FENs with teacher (and optional student self-scorer) and extract HalfKP features."""
    assert _TEACHER_EV is not None
    fens, teacher_depth, teacher_sw, self_depth, self_sw = job
    n = len(fens)
    feats = np.full((n, 2, SLOT_COUNT), PADDING, dtype=np.uint16)
    t_v = np.empty(n, dtype=np.float32)
    t_us = np.empty(n, dtype=np.float32)
    t_uo = np.empty(n, dtype=np.float32)
    s_v = np.empty(n, dtype=np.float32) if (_SELF_EV is not None and self_depth is not None) else None
    s_us = np.empty(n, dtype=np.float32) if s_v is not None else None
    s_uo = np.empty(n, dtype=np.float32) if s_v is not None else None

    for i, fen in enumerate(fens):
        board = chess.Board(fen)
        us = halfkp(board, board.turn)
        them = halfkp(board, not board.turn)
        feats[i, 0, : len(us)] = us
        feats[i, 1, : len(them)] = them

        rt = search_dual(board, _TEACHER_EV, depth=teacher_depth, style_weight=teacher_sw)
        t_v[i] = float(np.clip(0.5 * ((rt.value_root or 0.0) + 1.0), 0.0, 1.0))
        if board.turn == chess.WHITE:
            t_us[i] = rt.u_white if rt.u_white is not None else 0.5
            t_uo[i] = rt.u_black if rt.u_black is not None else 0.5
        else:
            t_us[i] = rt.u_black if rt.u_black is not None else 0.5
            t_uo[i] = rt.u_white if rt.u_white is not None else 0.5

        if _SELF_EV is not None and self_depth is not None and s_v is not None and s_us is not None and s_uo is not None:
            rs = search_dual(board, _SELF_EV, depth=self_depth, style_weight=self_sw)
            s_v[i] = float(np.clip(0.5 * ((rs.value_root or 0.0) + 1.0), 0.0, 1.0))
            if board.turn == chess.WHITE:
                s_us[i] = rs.u_white if rs.u_white is not None else 0.5
                s_uo[i] = rs.u_black if rs.u_black is not None else 0.5
            else:
                s_us[i] = rs.u_black if rs.u_black is not None else 0.5
                s_uo[i] = rs.u_white if rs.u_white is not None else 0.5

    return feats, t_v, t_us, t_uo, s_v, s_us, s_uo


def sample_phase_quota_positions(
    raw_rows: list[tuple[str, int, float]],
    quotas: tuple[float, float, float],
    target_n: int,
    seed: int,
) -> list[tuple[str, int, float]]:
    """Sample target_n positions matching exact (opening, middlegame, endgame) ratios."""
    rng = random.Random(seed)
    buckets = {0: [], 1: [], 2: []}
    for row in raw_rows:
        buckets[row[1]].append(row)
    counts = [round(target_n * q) for q in quotas]
    counts[1] += target_n - sum(counts)

    chosen: list[tuple[str, int, float]] = []
    for ph_idx, need in enumerate(counts):
        pool = buckets[ph_idx]
        if not pool:
            # Fallback only if synthetic micro-test has no game reaching a phase
            pool = raw_rows
        if len(pool) >= need:
            chosen.extend(rng.sample(pool, need))
        else:
            chosen.extend(rng.choices(pool, k=need))
    rng.shuffle(chosen)
    return chosen


def generate_and_grade_round(
    *,
    starts: list[dict],
    player_ckpt: Path,
    teacher_ckpt: Path,
    phase: int,
    round_idx: int,
    target_n: int,
    play_depth: int,
    teacher_depth: int,
    self_depth: int | None,
    play_style_weight: float,
    teacher_style_weight: float,
    max_plies: int,
    diversity_plies: int,
    workers: int,
    seed: int,
) -> dict:
    t0 = time.monotonic()
    play_jobs = [
        (st, play_depth, play_style_weight, max_plies, diversity_plies, seed * 1000 + phase * 100 + round_idx * 1000 + i)
        for i, st in enumerate(starts)
    ]
    raw_rows: list[tuple[str, int, float]] = []
    if workers <= 1:
        _init_play_worker(str(player_ckpt))
        for j in play_jobs:
            raw_rows.extend(_play_selfplay_game(j))
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(play_jobs)),
            mp_context=ctx,
            initializer=_init_play_worker,
            initargs=(str(player_ckpt),),
        ) as ex:
            for fut in as_completed([ex.submit(_play_selfplay_game, j) for j in play_jobs]):
                raw_rows.extend(fut.result())

    play_sec = time.monotonic() - t0
    raw_phase_counts = Counter(r[1] for r in raw_rows)
    sampled = sample_phase_quota_positions(raw_rows, PHASE_QUOTAS[phase], target_n, seed + phase * 31 + round_idx)

    # Deduplicate FENs before deeper grading so repeated positions are searched only once
    unique_fens: list[str] = []
    fen_to_uid: dict[str, int] = {}
    sample_uids = np.empty(len(sampled), dtype=np.int32)
    sample_outcomes = np.empty(len(sampled), dtype=np.float32)
    sample_phases = np.empty(len(sampled), dtype=np.uint8)
    for idx, (fen, ph, out_stm) in enumerate(sampled):
        uid = fen_to_uid.get(fen)
        if uid is None:
            uid = len(unique_fens)
            fen_to_uid[fen] = uid
            unique_fens.append(fen)
        sample_uids[idx] = uid
        sample_outcomes[idx] = out_stm
        sample_phases[idx] = ph

    t1 = time.monotonic()
    chunk = max(1, math.ceil(len(unique_fens) / max(1, workers * 4)))
    fen_chunks = [unique_fens[i : i + chunk] for i in range(0, len(unique_fens), chunk)]
    self_ckpt_str = str(player_ckpt) if (phase == 3 and self_depth is not None) else None
    grade_jobs = [(fc, teacher_depth, teacher_style_weight, self_depth if phase == 3 else None, play_style_weight) for fc in fen_chunks]

    parts = []
    if workers <= 1:
        _init_grade_worker(str(teacher_ckpt), self_ckpt_str)
        for gj in grade_jobs:
            parts.append(_grade_batch(gj))
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(workers, len(grade_jobs)),
            mp_context=ctx,
            initializer=_init_grade_worker,
            initargs=(str(teacher_ckpt), self_ckpt_str),
        ) as ex:
            futs = {ex.submit(_grade_batch, gj): idx for idx, gj in enumerate(grade_jobs)}
            ordered = [None] * len(grade_jobs)
            for fut in as_completed(futs):
                ordered[futs[fut]] = fut.result()
            parts = ordered

    u_feats = np.concatenate([p[0] for p in parts], axis=0)
    u_tv = np.concatenate([p[1] for p in parts], axis=0)
    u_tus = np.concatenate([p[2] for p in parts], axis=0)
    u_tuo = np.concatenate([p[3] for p in parts], axis=0)
    u_sv = np.concatenate([p[4] for p in parts], axis=0) if phase == 3 else None
    u_sus = np.concatenate([p[5] for p in parts], axis=0) if phase == 3 else None
    u_suo = np.concatenate([p[6] for p in parts], axis=0) if phase == 3 else None
    grade_sec = time.monotonic() - t1

    return {
        "features": u_feats[sample_uids],
        "outcome": sample_outcomes,
        "phase_id": sample_phases,
        "teacher_v": u_tv[sample_uids],
        "teacher_u": np.stack((u_tus[sample_uids], u_tuo[sample_uids]), axis=1),
        "self_v": u_sv[sample_uids] if u_sv is not None else None,
        "self_u": np.stack((u_sus[sample_uids], u_suo[sample_uids]), axis=1) if u_sus is not None else None,
        "meta": {
            "games_played": len(starts),
            "raw_positions": len(raw_rows),
            "raw_phase_counts": {PHASES[k]: int(raw_phase_counts[k]) for k in range(3)},
            "sampled_positions": len(sampled),
            "unique_graded_fens": len(unique_fens),
            "play_seconds": round(play_sec, 2),
            "grade_seconds": round(grade_sec, 2),
        },
    }


def _pack_features_batch(feat_slice: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    bags = feat_slice.reshape(2 * len(feat_slice), SLOT_COUNT)
    active = bags != PADDING
    lengths = active.sum(axis=1, dtype=np.int64)
    offsets = np.empty(len(lengths), dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths[:-1], out=offsets[1:])
    return torch.from_numpy(bags[active].astype(np.int64)), torch.from_numpy(offsets)


def train_selfplay_epoch(
    model: DualHeadNNUE,
    optimizer: torch.optim.Optimizer,
    sp_features: np.ndarray,
    sp_y_val: np.ndarray,
    sp_y_style: np.ndarray,
    anchor_ds: Phase1Dataset | None,
    anchor_ratio: float,
    batch_size: int,
    seed: int,
) -> dict:
    """Run one SGD epoch over self-play positions mixed with a historical Phase 1 replay anchor."""
    rng = np.random.default_rng(seed)
    feats_list = [sp_features]
    yv_list = [sp_y_val]
    ys_list = [sp_y_style]

    n_anchor = 0
    if anchor_ds is not None and anchor_ratio > 0.0:
        tr_pool = anchor_ds.indices["train"]
        n_anchor = min(len(tr_pool), max(1, round(len(sp_features) * anchor_ratio / max(1e-6, 1.0 - anchor_ratio))))
        pick = rng.choice(tr_pool, size=n_anchor, replace=False)
        global_idx = anchor_ds.pos_idx[pick]
        feats_list.append(np.array(anchor_ds.features[global_idx], dtype=np.uint16, copy=True))
        yv_list.append(anchor_ds.y_val[pick])
        ys_list.append(anchor_ds.y_style[pick])

    all_feats = np.concatenate(feats_list, axis=0)
    all_yv = np.concatenate(yv_list, axis=0)
    all_ys = np.concatenate(ys_list, axis=0)
    order = rng.permutation(len(all_feats))

    model.train(True)
    tot_loss = tot_v = tot_s = 0.0
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        ids, off = _pack_features_batch(all_feats[idx])
        yv = torch.from_numpy(all_yv[idx])
        ys = torch.from_numpy(all_ys[idx])
        optimizer.zero_grad(set_to_none=True)
        vl, sl = model(ids, off)
        v_loss = F.binary_cross_entropy_with_logits(vl, yv)
        s_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(sl[:, 0], ys[:, 0])
            + F.binary_cross_entropy_with_logits(sl[:, 1], ys[:, 1])
        )
        loss = 0.5 * v_loss + 0.5 * s_loss
        loss.backward()
        optimizer.step()
        nb = len(idx)
        tot_loss += float(loss.item()) * nb
        tot_v += float(v_loss.item()) * nb
        tot_s += float(s_loss.item()) * nb

    n = len(order)
    return {
        "total_positions": n,
        "selfplay_positions": len(sp_features),
        "anchor_positions": n_anchor,
        "total_loss": round(tot_loss / n, 6),
        "value_bce": round(tot_v / n, 6),
        "style_bce": round(tot_s / n, 6),
    }


def select_best_round(history: list[dict], baseline_style: float, style_tolerance: float = 0.015) -> dict:
    """Constrained Gate 4B selection: preserve style floor, then maximize match score + style lift."""
    if not history:
        raise ValueError("Empty round history")
    floor = baseline_style - style_tolerance
    eligible = [r for r in history if r["validation_match"].get("a_target_style_score", baseline_style) >= floor]
    pool = eligible if eligible else history
    return max(
        pool,
        key=lambda r: (
            r["validation_match"]["score_rate"]
            + 0.25 * r["validation_match"].get("target_style_delta", 0.0)
        ),
    )


def run_phases_2_and_3(
    *,
    teacher_ckpt: Path,
    phase1_ckpt: Path,
    phase1_labels: Path,
    starts_path: Path,
    out_dir: Path,
    target_axes_spec: str,
    play_depth: int = 2,
    teacher_depth: int = 3,
    self_depth: int = 3,
    play_style_weight: float = 0.5,
    teacher_style_weight: float = 0.6,
    p2_rounds: int = 4,
    p3_rounds: int = 5,
    epochs_per_round: int = 2,
    positions_per_round: int = 2400,
    anchor_ratio: float = 0.15,
    learning_rate: float = 0.03,
    batch_size: int = 128,
    max_plies: int = 140,
    diversity_plies: int = 4,
    workers: int = 8,
    seed: int = 20261212,
    prompt: str = "",
) -> dict:
    if teacher_depth <= play_depth or self_depth <= play_depth:
        raise ValueError(
            f"Gate 4B requires scoring_depth > play_depth (got play={play_depth}, teacher={teacher_depth}, self={self_depth})"
        )
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "progress.log"
    target_axes = parse_target_axes(target_axes_spec)
    sp_starts = load_starts(starts_path, "self_play")
    anchor_ds = Phase1Dataset(phase1_labels) if anchor_ratio > 0 else None
    if not prompt and anchor_ds is not None:
        prompt = anchor_ds.manifest.get("prompt", "")

    log_line(
        log_path,
        f"Stage 4 Phases 2-3 | starts={len(sp_starts)} play_d={play_depth} teacher_d={teacher_depth} "
        f"self_d={self_depth} pos/round={positions_per_round} anchor={anchor_ratio:.2f} axes={target_axes_spec}",
    )

    # Baseline self-check on validation panel so we know Phase 1's exact MECE target style floor
    baseline_val = evaluate_match(
        ckpt_a=phase1_ckpt,
        ckpt_b=phase1_ckpt,
        starts_path=starts_path,
        split="validation",
        depth_a=play_depth,
        style_a=play_style_weight,
        depth_b=play_depth,
        style_b=0.0,  # Compare Phase 1 styled vs Phase 1 value-only control!
        workers=workers,
        target_axes=target_axes,
    )
    baseline_style = baseline_val.get("a_target_style_score", 0.0)
    log_line(
        log_path,
        f"Phase 1 baseline on 20 val starts (styled vs style=0 control): score={baseline_val['score_rate']:.3f} "
        f"style={baseline_style:.5f} (vs control {baseline_val.get('b_target_style_score', 0.0):.5f}, "
        f"delta={baseline_val.get('target_style_delta', 0.0):+.5f}) in {baseline_val['wall_seconds']}s",
    )

    def _run_phase(phase_num: int, init_ckpt: Path, n_rounds: int, out_ckpt: Path) -> tuple[Path, list[dict], dict]:
        model = load_dual_model(init_ckpt)
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        phase_dir = out_dir / f"phase{phase_num}"
        phase_dir.mkdir(parents=True, exist_ok=True)
        cur_ckpt = init_ckpt
        history = []

        for r_idx in range(1, n_rounds + 1):
            round_data = generate_and_grade_round(
                starts=sp_starts,
                player_ckpt=cur_ckpt,
                teacher_ckpt=teacher_ckpt,
                phase=phase_num,
                round_idx=r_idx,
                target_n=positions_per_round,
                play_depth=play_depth,
                teacher_depth=teacher_depth,
                self_depth=self_depth if phase_num == 3 else None,
                play_style_weight=play_style_weight,
                teacher_style_weight=teacher_style_weight,
                max_plies=max_plies,
                diversity_plies=diversity_plies,
                workers=workers,
                seed=seed,
            )

            # Build Dual-Head Phase 2 / Phase 3 targets
            if phase_num == 2:
                y_val = (0.5 * round_data["teacher_v"] + 0.5 * round_data["outcome"]).astype(np.float32)
                y_style = round_data["teacher_u"].astype(np.float32)
                target_desc = "v: 0.5*teacher + 0.5*outcome | s: teacher"
            else:
                # Ramp Phase 3 self weight cleanly from 0.40/0.50 -> 0.45/0.45 per README
                frac = (r_idx - 1) / max(1, n_rounds - 1)
                w_self = 0.40 + 0.05 * frac
                w_out = 0.50 - 0.05 * frac
                y_val = (0.10 * round_data["teacher_v"] + w_self * round_data["self_v"] + w_out * round_data["outcome"]).astype(np.float32)
                y_style = (0.55 * round_data["teacher_u"] + 0.45 * round_data["self_u"]).astype(np.float32)
                target_desc = f"v: 0.10*teacher + {w_self:.3f}*self + {w_out:.3f}*outcome | s: 0.55*teacher + 0.45*self"

            ep_metrics = []
            for ep in range(1, epochs_per_round + 1):
                m = train_selfplay_epoch(
                    model,
                    optimizer,
                    round_data["features"],
                    y_val,
                    y_style,
                    anchor_ds,
                    anchor_ratio,
                    batch_size,
                    seed=seed + phase_num * 10000 + r_idx * 100 + ep,
                )
                ep_metrics.append(m)

            round_ckpt = phase_dir / f"round-{r_idx:02d}.pt"
            save_checkpoint(
                round_ckpt,
                model,
                stage=f"stage4_phase{phase_num}_student",
                prompt=prompt,
                meta={"phase": phase_num, "round": r_idx, "targets": target_desc},
            )
            cur_ckpt = round_ckpt

            # Validation-gameplay + MECE style evaluation on the 20 validation starts vs Phase 1 baseline!
            val_match = evaluate_match(
                ckpt_a=round_ckpt,
                ckpt_b=phase1_ckpt,
                starts_path=starts_path,
                split="validation",
                depth_a=play_depth,
                style_a=play_style_weight,
                depth_b=play_depth,
                style_b=play_style_weight,
                workers=workers,
                target_axes=target_axes,
            )
            compact_val = {k: v for k, v in val_match.items() if k not in ("engine_a", "engine_b")}
            compact_val["a_mece_summary"] = {
                s: {ax: round(val_match["engine_a"]["mece"][s][ax], 5) for ax in ("branch_checking", "branch_capture", "branch_quiet", "4a_defensive_consolidation", "4b_immediate_tactical_threat")}
                for s in ("white", "black")
            }
            rec = {
                "phase": phase_num,
                "round": r_idx,
                "cumulative_epochs": r_idx * epochs_per_round,
                "targets": target_desc,
                "selfplay": round_data["meta"],
                "train_epochs": ep_metrics,
                "validation_match": compact_val,
                "checkpoint": str(round_ckpt),
            }
            history.append(rec)
            write_json(out_dir / f"phase{phase_num}-history.json", history)
            log_line(
                log_path,
                f"Phase {phase_num} round {r_idx}/{n_rounds}: play={round_data['meta']['play_seconds']}s "
                f"grade={round_data['meta']['grade_seconds']}s (uniq={round_data['meta']['unique_graded_fens']}) "
                f"loss={ep_metrics[-1]['total_loss']:.5f} | val vs P1: score={val_match['score_rate']:.3f} "
                f"({val_match['wins']}W-{val_match['draws']}D-{val_match['losses']}L, Elo {val_match['elo_diff_vs_b']:+.1f}) "
                f"style={val_match.get('a_target_style_score', 0.0):.5f} (delta={val_match.get('target_style_delta', 0.0):+.5f})",
            )

        best = select_best_round(history, baseline_style)
        best_src = Path(best["checkpoint"])
        if out_ckpt.exists():
            out_ckpt.unlink()
        os.link(best_src, out_ckpt)
        log_line(
            log_path,
            f"Phase {phase_num} selected round {best['round']} -> {out_ckpt.name} "
            f"(val score={best['validation_match']['score_rate']:.3f}, "
            f"style={best['validation_match'].get('a_target_style_score', 0.0):.5f})",
        )
        return out_ckpt, history, best

    p2_ckpt, p2_hist, p2_best = _run_phase(2, phase1_ckpt, p2_rounds, out_dir / "student-phase2.pt")
    p3_ckpt, p3_hist, p3_best = _run_phase(3, p2_ckpt, p3_rounds, out_dir / "student-phase3.pt")

    report = {
        "finished": now_iso(),
        "prompt": prompt,
        "target_axes": target_axes_spec,
        "depths": {"play": play_depth, "teacher": teacher_depth, "self": self_depth},
        "style_weights": {"play": play_style_weight, "teacher": teacher_style_weight},
        "positions_per_round": positions_per_round,
        "anchor_ratio": anchor_ratio,
        "baseline_val_vs_neutral": {k: v for k, v in baseline_val.items() if k not in ("engine_a", "engine_b")},
        "phase2_selected_round": p2_best["round"],
        "phase2_val_match": p2_best["validation_match"],
        "phase2_checkpoint_sha256": sha256(p2_ckpt),
        "phase3_selected_round": p3_best["round"],
        "phase3_val_match": p3_best["validation_match"],
        "phase3_checkpoint_sha256": sha256(p3_ckpt),
        "wall_seconds": round(time.monotonic() - started, 2),
    }
    write_json(out_dir / "complete.json", report)
    log_line(log_path, f"Stage 4 Phases 2-3 finished in {report['wall_seconds']}s")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--phase1-ckpt", type=Path, required=True)
    parser.add_argument("--phase1-labels", type=Path, required=True)
    parser.add_argument("--starts", type=Path, default=DEFAULT_STARTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-axes", default="")
    parser.add_argument("--play-depth", type=int, default=2)
    parser.add_argument("--teacher-depth", type=int, default=3)
    parser.add_argument("--self-depth", type=int, default=3)
    parser.add_argument("--play-style-weight", type=float, default=0.5)
    parser.add_argument("--teacher-style-weight", type=float, default=0.6)
    parser.add_argument("--p2-rounds", type=int, default=4)
    parser.add_argument("--p3-rounds", type=int, default=5)
    parser.add_argument("--epochs-per-round", type=int, default=2)
    parser.add_argument("--positions-per-round", type=int, default=2400)
    parser.add_argument("--anchor-ratio", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-plies", type=int, default=140)
    parser.add_argument("--diversity-plies", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    run_phases_2_and_3(
        teacher_ckpt=args.teacher,
        phase1_ckpt=args.phase1_ckpt,
        phase1_labels=args.phase1_labels,
        starts_path=args.starts,
        out_dir=args.out,
        target_axes_spec=args.target_axes,
        play_depth=args.play_depth,
        teacher_depth=args.teacher_depth,
        self_depth=args.self_depth,
        play_style_weight=args.play_style_weight,
        teacher_style_weight=args.teacher_style_weight,
        p2_rounds=args.p2_rounds,
        p3_rounds=args.p3_rounds,
        epochs_per_round=args.epochs_per_round,
        positions_per_round=args.positions_per_round,
        anchor_ratio=args.anchor_ratio,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_plies=args.max_plies,
        diversity_plies=args.diversity_plies,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
