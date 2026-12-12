"""Stage 4 Phase 1 historical position labeler using Dual-Head Crazy Teacher PV search.

Labels historical positions from ../data/derived/frozen-v1/games.sqlite aligned with
../data/positions/ using parity-safe DualHeadNNUE alpha-beta search, saving compact
indexed targets (`pos_idx.npy`, `teacher_v.npy`, `teacher_u_stm.npy`, `teacher_u_opp.npy`).
Supports full 20,000-game labeling or deterministic split-stratified `--max-games`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
import csv
from datetime import datetime
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

import chess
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
from prepare_stage3_cache import sha256, verify_positions_dir


DEFAULT_RELEASE = PROJECT_ROOT / "data/derived/frozen-v1"
SPLITS = ("train", "validation", "test")

_WORKER_EV: DualNNUEEvaluator | None = None
_WORKER_DB_URI: str = ""
_WORKER_DEPTH: int = 2
_WORKER_STYLE_W: float = 0.6


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def replace_file(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="tmp-s4-", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        write_fn(staged)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def save_npy(path: Path, arr: np.ndarray) -> None:
    def _w(p: Path) -> None:
        with p.open("wb") as f:
            np.save(f, arr, allow_pickle=False)
    replace_file(path, _w)


def write_json(path: Path, data: dict) -> None:
    raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")
    replace_file(path, lambda p: p.write_bytes(raw))


def _init_worker(teacher_path: str, db_uri: str, depth: int, style_weight: float) -> None:
    global _WORKER_EV, _WORKER_DB_URI, _WORKER_DEPTH, _WORKER_STYLE_W
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _WORKER_EV = DualNNUEEvaluator(teacher_path, cache_size=32_768)
    _WORKER_DB_URI = db_uri
    _WORKER_DEPTH = depth
    _WORKER_STYLE_W = style_weight


def _label_shard(games: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Label a shard of (game_id, start_pos_idx, pos_count) tuples."""
    assert _WORKER_EV is not None
    total_pos = sum(c for _, _, c in games)
    pos_idx = np.empty(total_pos, dtype=np.int32)
    t_v = np.empty(total_pos, dtype=np.float32)
    t_ustm = np.empty(total_pos, dtype=np.float32)
    t_uopp = np.empty(total_pos, dtype=np.float32)
    nodes = 0
    cursor = 0

    with closing(sqlite3.connect(_WORKER_DB_URI, uri=True)) as db:
        for gid, start_idx, count in games:
            row = db.execute(
                """SELECT b.fen, g.ply_count FROM games g
                   JOIN boards b ON b.board_id = g.start_board_id
                   WHERE g.game_id = ?""",
                (gid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Game {gid} absent from frozen sqlite")
            fen, ply_count = row
            if ply_count + 1 != count:
                raise ValueError(f"Ply mismatch for game {gid}: {ply_count + 1} vs {count}")
            moves = [m for m, in db.execute("SELECT uci FROM moves WHERE game_id = ? ORDER BY ply", (gid,))]
            board = chess.Board(fen)
            for ply in range(count):
                res = search_dual(board, _WORKER_EV, depth=_WORKER_DEPTH, style_weight=_WORKER_STYLE_W)
                if res.value_root is None or res.u_white is None or res.u_black is None:
                    raise RuntimeError(f"Incomplete search result for game {gid} ply {ply}")
                pos_idx[cursor] = start_idx + ply
                t_v[cursor] = float(np.clip(0.5 * (res.value_root + 1.0), 0.0, 1.0))
                if board.turn == chess.WHITE:
                    t_ustm[cursor] = res.u_white
                    t_uopp[cursor] = res.u_black
                else:
                    t_ustm[cursor] = res.u_black
                    t_uopp[cursor] = res.u_white
                nodes += res.nodes
                cursor += 1
                if ply < len(moves):
                    board.push_uci(moves[ply])
    return pos_idx, t_v, t_ustm, t_uopp, nodes


def select_games_stratified(
    game_ids: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    split_map: dict[int, str],
    max_games: int | None,
    seed: int,
) -> list[tuple[int, int, int]]:
    """Return sorted list of (game_id, start_idx, count), stratified by split when max_games is set."""
    all_games = [(int(g), int(s), int(c)) for g, s, c in zip(game_ids, starts, counts, strict=True)]
    if max_games is None or max_games >= len(all_games):
        return all_games
    rng = np.random.default_rng(seed)
    by_split = {sp: [row for row in all_games if split_map[row[0]] == sp] for sp in SPLITS}
    total = len(all_games)
    chosen: list[tuple[int, int, int]] = []
    # Preserve exact split proportions with >= 1 game per split
    for sp in SPLITS:
        pool = by_split[sp]
        k = max(1, min(len(pool), round(max_games * len(pool) / total)))
        idx = rng.choice(len(pool), size=k, replace=False)
        chosen.extend(pool[int(i)] for i in idx)
    chosen.sort(key=lambda r: r[0])
    return chosen


def label_historical_positions(
    *,
    stage3_run: Path,
    stage3_cache: Path,
    release_dir: Path,
    out_dir: Path,
    teacher_depth: int = 2,
    style_weight: float = 0.6,
    max_games: int | None = None,
    workers: int = 8,
    shard_size: int = 25,
    seed: int = 20261212,
) -> dict:
    started = time.monotonic()
    teacher_path = (stage3_run / "teacher.pt").resolve()
    if not teacher_path.is_file():
        raise FileNotFoundError(f"Missing Stage 3 teacher: {teacher_path}")

    cache_manifest_path = stage3_cache / "manifest.json"
    cache_manifest = json.loads(cache_manifest_path.read_text(encoding="utf-8"))
    positions_dir = (stage3_cache / cache_manifest["positions_dir"]).resolve()
    verify_positions_dir(positions_dir)

    game_id_arr = np.load(positions_dir / "game_id.npy", mmap_mode="r", allow_pickle=False)
    unique_gids, starts, counts = np.unique(game_id_arr, return_index=True, return_counts=True)

    split_map: dict[int, str] = {}
    with (positions_dir / "game-split.csv").open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_map[int(row["game_id"])] = row["split"]

    selected = select_games_stratified(unique_gids, starts, counts, split_map, max_games, seed)
    shards = [selected[i : i + shard_size] for i in range(0, len(selected), shard_size)]
    total_target_pos = sum(c for _, _, c in selected)
    db_uri = f"{(release_dir / 'games.sqlite').resolve().as_uri()}?mode=ro"

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "progress.log"

    def log(msg: str) -> None:
        line = f"[{now_iso()}] {msg}\n"
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(line)
        print(line, end="", flush=True)

    log(
        f"Phase 1 labeling: {len(selected):,} games ({total_target_pos:,} positions) "
        f"at teacher_depth={teacher_depth}, style_weight={style_weight}, workers={workers}"
    )

    parts: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    total_nodes = 0
    done_pos = 0
    last_log = time.monotonic()

    if workers <= 1:
        _init_worker(str(teacher_path), db_uri, teacher_depth, style_weight)
        for idx, sh in enumerate(shards):
            pi, tv, tus, tuo, nd = _label_shard(sh)
            parts.append((idx, pi, tv, tus, tuo))
            total_nodes += nd
            done_pos += len(pi)
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(str(teacher_path), db_uri, teacher_depth, style_weight),
        ) as ex:
            futs = {ex.submit(_label_shard, sh): idx for idx, sh in enumerate(shards)}
            for fut in as_completed(futs):
                idx = futs[fut]
                pi, tv, tus, tuo, nd = fut.result()
                parts.append((idx, pi, tv, tus, tuo))
                total_nodes += nd
                done_pos += len(pi)
                now = time.monotonic()
                if now - last_log >= 20.0 or done_pos == total_target_pos:
                    rate = done_pos / max(now - started, 1e-6)
                    log(
                        f"Labeled {done_pos:,}/{total_target_pos:,} pos ({rate:,.0f} pos/s, "
                        f"{total_nodes / max(now - started, 1e-6):,.0f} nodes/s)"
                    )
                    last_log = now

    parts.sort(key=lambda x: x[0])
    pos_idx = np.concatenate([p[1] for p in parts])
    teacher_v = np.concatenate([p[2] for p in parts])
    teacher_u_stm = np.concatenate([p[3] for p in parts])
    teacher_u_opp = np.concatenate([p[4] for p in parts])

    if len(pos_idx) != total_target_pos:
        raise RuntimeError("Labeled position count mismatch")

    arrays = {
        "pos_idx.npy": pos_idx,
        "teacher_v.npy": teacher_v,
        "teacher_u_stm.npy": teacher_u_stm,
        "teacher_u_opp.npy": teacher_u_opp,
    }
    files_meta = {}
    for fname, arr in arrays.items():
        fp = out_dir / fname
        save_npy(fp, arr)
        files_meta[fname] = {
            "bytes": fp.stat().st_size,
            "sha256": sha256(fp),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }

    split_pos_counts = {sp: 0 for sp in SPLITS}
    split_game_counts = {sp: 0 for sp in SPLITS}
    for gid, _, c in selected:
        sp = split_map[gid]
        split_game_counts[sp] += 1
        split_pos_counts[sp] += c

    manifest = {
        "schema": "betal-stage4-phase1-labels-v1",
        "created_at": now_iso(),
        "prompt": cache_manifest["prompt"],
        "teacher_path": os.path.relpath(teacher_path, out_dir.resolve()),
        "teacher_sha256": sha256(teacher_path),
        "stage3_cache": os.path.relpath(stage3_cache.resolve(), out_dir.resolve()),
        "stage3_cache_manifest_sha256": sha256(cache_manifest_path),
        "teacher_depth": teacher_depth,
        "style_weight": style_weight,
        "max_games": max_games,
        "seed": seed,
        "games": len(selected),
        "positions": int(len(pos_idx)),
        "split_counts": {
            sp: {"games": split_game_counts[sp], "positions": split_pos_counts[sp]} for sp in SPLITS
        },
        "total_search_nodes": int(total_nodes),
        "wall_seconds": round(time.monotonic() - started, 2),
        "stats": {
            "teacher_v_mean": float(teacher_v.mean(dtype=np.float64)),
            "teacher_u_stm_mean": float(teacher_u_stm.mean(dtype=np.float64)),
            "teacher_u_opp_mean": float(teacher_u_opp.mean(dtype=np.float64)),
        },
        "files": files_meta,
    }
    write_json(out_dir / "manifest.json", manifest)
    log(f"Finished Phase 1 labeling in {manifest['wall_seconds']}s -> {out_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage3-run", type=Path, required=True)
    parser.add_argument("--stage3-cache", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-depth", type=int, default=2)
    parser.add_argument("--style-weight", type=float, default=0.6)
    parser.add_argument("--max-games", type=int, default=None, help="Optional stratified game cap")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    label_historical_positions(
        stage3_run=args.stage3_run,
        stage3_cache=args.stage3_cache,
        release_dir=args.release,
        out_dir=args.out,
        teacher_depth=args.teacher_depth,
        style_weight=args.style_weight,
        max_games=args.max_games,
        workers=args.workers,
        shard_size=args.shard_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
