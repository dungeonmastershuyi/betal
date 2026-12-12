"""Build a verified Stage 3 Dual-Head target cache reusing frozen HalfKP features.

Reads ../data/positions/{features.npy,game_id.npy,result.npy,game-split.csv} read-only
(without duplicating the 208 MB features array), pairs them with locked Stage 1 phase
labels, Stage 2 MECE counts (M2 ceta), and a Stage 2 prompt ranking, and writes compact
side-to-move / opponent style target arrays (`style_stm.npy`, `style_opp.npy`,
`phase_id.npy`) plus a checksummed `manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

STAGE1_DIR = Path(__file__).resolve().parents[1] / "stage1"
STAGE2_DIR = Path(__file__).resolve().parents[1] / "stage2"
STAGE3_DIR = Path(__file__).resolve().parent
for d in (STAGE1_DIR, STAGE2_DIR, STAGE3_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from ceta_mapping import (
    CETA_VERSION,
    DEFAULT_CETA_FLOOR,
    DEFAULT_PHASE_PRIOR_STRENGTH,
    DEFAULT_PROB_QUANTILE,
    load_phase_ceta_from_cache,
    normalize_probabilities,
)
from dual_nnue import FEATURE_SET
from phase_rules import PHASES, RULE_VERSION


DEC12_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = DEC12_ROOT.parent
DEFAULT_POSITIONS = PROJECT_ROOT / "data/positions"
DEFAULT_PHASES = DEC12_ROOT / "runs/stage1/cohort-20k.csv"
DEFAULT_MECE_CACHE = DEC12_ROOT / "runs/stage2/mece-cache-20k.sqlite"

CACHE_SCHEMA = "betal-stage3-dual-cache-v1"
STYLE_TARGET = f"{CETA_VERSION}:p_norm(Q_0.99)*ceta(g,side,phase)"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_file(path: Path, write_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="tmp-stage3-", delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        write_fn(staged)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_json(path: Path, payload: dict) -> None:
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    replace_file(path, lambda p: p.write_bytes(raw))


def verify_positions_dir(positions_dir: Path) -> tuple[dict, str]:
    manifest_path = positions_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing positions manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("feature_set") != FEATURE_SET:
        raise ValueError(f"Incompatible positions feature_set: {manifest.get('feature_set')}")
    for name in ("features.npy", "game_id.npy", "result.npy", "game-split.csv"):
        meta = manifest["files"][name]
        fp = positions_dir / name
        if fp.stat().st_size != meta["bytes"] or sha256(fp) != meta["sha256"]:
            raise ValueError(f"Positions file fingerprint mismatch: {fp}")
    return manifest, sha256(manifest_path)


def load_phase_boundaries(phases_csv: Path, ordered_game_ids: list[int]) -> dict[int, tuple[int, int | None, int | None]]:
    """Load Stage 1 (ply_count, middlegame_ply, endgame_ply) keyed by game_id."""
    expected = set(ordered_game_ids)
    out: dict[int, tuple[int, int | None, int | None]] = {}
    with phases_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["rule_version"] != RULE_VERSION:
                raise ValueError(f"Unexpected Stage 1 rule_version: {row['rule_version']} (expected {RULE_VERSION})")
            gid = int(row["game_id"])
            if gid not in expected:
                continue
            if gid in out:
                raise ValueError(f"Duplicate game_id {gid} in {phases_csv}")
            ply_count = int(row["ply_count"])
            mid = int(row["middlegame_ply"]) if row["middlegame_ply"] != "" else None
            end = int(row["endgame_ply"]) if row["endgame_ply"] != "" else None
            out[gid] = (ply_count, mid, end)
    if len(out) != len(ordered_game_ids):
        missing = len(ordered_game_ids) - len(out)
        raise ValueError(f"Stage 1 phase CSV missing {missing} games from positions cohort")
    return out


def load_ranking(ranking_csv: Path, ordered_game_ids: list[int]) -> tuple[np.ndarray, dict, str, str]:
    """Load Stage 2 ranking CSV and verify companion JSON receipt."""
    receipt_path = ranking_csv.with_suffix(".json")
    if not receipt_path.is_file():
        raise FileNotFoundError(f"Missing ranking receipt: {receipt_path}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    csv_digest = sha256(ranking_csv)
    if receipt.get("export_sha256") != csv_digest:
        raise ValueError(f"Ranking CSV SHA-256 disagrees with receipt {receipt_path}")

    places = {gid: i for i, gid in enumerate(ordered_game_ids)}
    probs = np.full(len(ordered_game_ids), -1.0, dtype=np.float64)
    seen = 0
    with ranking_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gid = int(row["game_id"])
            if gid not in places:
                raise ValueError(f"Unexpected game_id {gid} in {ranking_csv}")
            slot = places[gid]
            if probs[slot] >= 0.0:
                raise ValueError(f"Duplicate game_id {gid} in {ranking_csv}")
            val = float(row["softmax"])
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid softmax value for game {gid}: {val}")
            probs[slot] = val
            seen += 1
    if seen != len(ordered_game_ids):
        raise ValueError(f"Ranking CSV has {seen} games; expected {len(ordered_game_ids)}")
    if not math.isclose(float(probs.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError(f"Ranking probabilities sum to {probs.sum()}, expected ~1.0")
    return probs, receipt, csv_digest, sha256(receipt_path)


def build_stage3_cache(
    *,
    positions_dir: Path,
    phases_csv: Path,
    mece_cache: Path,
    ranking_csv: Path,
    out_dir: Path,
    prior_strength: float = DEFAULT_PHASE_PRIOR_STRENGTH,
    floor: float = DEFAULT_CETA_FLOOR,
    quantile: float = DEFAULT_PROB_QUANTILE,
) -> dict:
    started = time.monotonic()
    pos_manifest, pos_manifest_sha = verify_positions_dir(positions_dir)

    game_id = np.load(positions_dir / "game_id.npy", mmap_mode="r", allow_pickle=False)
    result = np.load(positions_dir / "result.npy", mmap_mode="r", allow_pickle=False)
    n_pos = int(pos_manifest["positions"])
    if game_id.shape != (n_pos,) or result.shape != (n_pos,):
        raise ValueError("Positions array length mismatch vs manifest")

    games, starts, game_slot, counts = np.unique(
        game_id, return_index=True, return_inverse=True, return_counts=True
    )
    game_slot = game_slot.ravel()
    if len(games) != int(pos_manifest["games"]):
        raise ValueError("Game count mismatch vs positions manifest")
    if len(games) > 1 and np.count_nonzero(game_slot[1:] != game_slot[:-1]) != len(games) - 1:
        raise ValueError("Positions for each game must form one contiguous ascending block")
    if not np.all(game_id[starts + counts - 1] == games):
        raise ValueError("Non-contiguous game IDs in positions array")

    ordered_ids = [int(g) for g in games]
    phases_map = load_phase_boundaries(phases_csv, ordered_ids)
    probs, ranking_receipt, ranking_csv_sha, ranking_receipt_sha = load_ranking(ranking_csv, ordered_ids)

    # Verify exact ply-count alignment and alternating White/Black outcome parity
    mid_ply = np.full(len(ordered_ids), np.iinfo(np.int32).max, dtype=np.int32)
    end_ply = np.full(len(ordered_ids), np.iinfo(np.int32).max, dtype=np.int32)
    for slot, gid in enumerate(ordered_ids):
        ply_count, mid, end = phases_map[gid]
        if int(counts[slot]) != ply_count + 1:
            raise ValueError(f"Game {gid}: positions has {counts[slot]} rows, Stage 1 has ply_count={ply_count}")
        if mid is not None:
            mid_ply[slot] = mid
        if end is not None:
            end_ply[slot] = end

    # Vectorized boundary index [0..ply_count], turn parity, and Stage 1 phase index [0, 1, 2]
    boundary = (np.arange(n_pos, dtype=np.int32) - starts[game_slot].astype(np.int32))
    is_black = (boundary & 1).astype(np.bool_)

    # Confirm boundary 0 is White-to-move and outcomes alternate r / 1-r cleanly
    white_res = result[starts]
    expected_res = np.where(is_black, 1.0 - white_res[game_slot], white_res[game_slot])
    if not np.allclose(result, expected_res, rtol=0.0, atol=1e-6):
        raise ValueError("Positions result.npy does not alternate White/Black outcomes cleanly across plies")

    phase_id = np.zeros(n_pos, dtype=np.uint8)
    phase_id[boundary >= mid_ply[game_slot]] = 1
    phase_id[boundary >= end_ply[game_slot]] = 2

    # Compute M2 ceta and Q_0.99 quantile-normalized game probability
    p_norm, prob_scale = normalize_probabilities(probs, quantile=quantile)
    ceta, tv, phase_priors = load_phase_ceta_from_cache(
        mece_cache, ordered_ids, prior_strength=prior_strength, floor=floor
    )

    p_pos = p_norm[game_slot]
    s_white = (p_pos * ceta[game_slot, 0, phase_id]).astype(np.float32)
    s_black = (p_pos * ceta[game_slot, 1, phase_id]).astype(np.float32)

    # Orient targets to match HalfKP input slots: [0] side-to-move, [1] opponent
    style_stm = np.where(is_black, s_black, s_white).astype(np.float32)
    style_opp = np.where(is_black, s_white, s_black).astype(np.float32)

    if not (
        np.isfinite(style_stm).all()
        and np.isfinite(style_opp).all()
        and 0.0 <= float(style_stm.min()) <= float(style_stm.max()) <= 1.0
        and 0.0 <= float(style_opp.min()) <= float(style_opp.max()) <= 1.0
    ):
        raise ValueError("Computed Stage 3 style targets fell outside [0, 1]")

    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "style_stm.npy": style_stm,
        "style_opp.npy": style_opp,
        "phase_id.npy": phase_id,
    }
    def _save_npy(target: Path, arr: np.ndarray) -> None:
        with target.open("wb") as stream:
            np.save(stream, arr, allow_pickle=False)

    file_records: dict[str, dict] = {}
    for fname, arr in arrays.items():
        fpath = out_dir / fname
        replace_file(fpath, lambda p, a=arr: _save_npy(p, a))
        file_records[fname] = {
            "bytes": fpath.stat().st_size,
            "sha256": sha256(fpath),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
        }

    phase_counts = {PHASES[i]: int(np.count_nonzero(phase_id == i)) for i in range(len(PHASES))}
    pos_rel = os.path.relpath(positions_dir.resolve(), out_dir.resolve())
    manifest = {
        "schema": CACHE_SCHEMA,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "feature_set": FEATURE_SET,
        "style_target": STYLE_TARGET,
        "ceta_version": CETA_VERSION,
        "phase_rule_version": RULE_VERSION,
        "prompt": ranking_receipt["prompt"],
        "games": len(ordered_ids),
        "positions": n_pos,
        "positions_dir": pos_rel,
        "positions_manifest_sha256": pos_manifest_sha,
        "phase_counts": phase_counts,
        "target_inputs": {
            "phases_csv": os.path.relpath(phases_csv.resolve(), out_dir.resolve()),
            "phases_csv_sha256": sha256(phases_csv),
            "mece_cache": os.path.relpath(mece_cache.resolve(), out_dir.resolve()),
            "mece_cache_sha256": sha256(mece_cache),
            "ranking_csv": os.path.relpath(ranking_csv.resolve(), out_dir.resolve()),
            "ranking_csv_sha256": ranking_csv_sha,
            "ranking_receipt_sha256": ranking_receipt_sha,
            "ranking_checkpoint_sha256": ranking_receipt.get("checkpoint_sha256"),
            "prior_strength": prior_strength,
            "ceta_floor": floor,
            "prob_quantile": quantile,
            "prob_scale": prob_scale,
        },
        "stats": {
            "p_norm_mean": float(p_norm.mean(dtype=np.float64)),
            "p_norm_std": float(p_norm.std(dtype=np.float64)),
            "p_norm_clipped_games": int(np.count_nonzero(p_norm >= 1.0)),
            "style_stm_mean": float(style_stm.mean(dtype=np.float64)),
            "style_stm_std": float(style_stm.std(dtype=np.float64)),
            "style_opp_mean": float(style_opp.mean(dtype=np.float64)),
            "style_opp_std": float(style_opp.std(dtype=np.float64)),
            "mean_ceta_by_phase": {
                PHASES[i]: round(float(ceta[:, :, i].mean(dtype=np.float64)), 6) for i in range(len(PHASES))
            },
            "mean_tv_by_phase": {
                PHASES[i]: round(float(tv[:, :, i].mean(dtype=np.float64)), 6) for i in range(len(PHASES))
            },
        },
        "code_sha256": {
            "prepare_stage3_cache.py": sha256(Path(__file__)),
            "ceta_mapping.py": sha256(STAGE3_DIR / "ceta_mapping.py"),
            "dual_nnue.py": sha256(STAGE3_DIR / "dual_nnue.py"),
        },
        "files": file_records,
        "wall_seconds": round(time.monotonic() - started, 3),
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=Path, default=DEFAULT_POSITIONS)
    parser.add_argument("--phases", type=Path, default=DEFAULT_PHASES)
    parser.add_argument("--mece-cache", type=Path, default=DEFAULT_MECE_CACHE)
    parser.add_argument("--ranking", type=Path, required=True, help="Stage 2 exported ranking.csv (with companion .json)")
    parser.add_argument("--out", type=Path, required=True, help="Output cache directory inside dec12run/runs/stage3/")
    parser.add_argument("--prior-strength", type=float, default=DEFAULT_PHASE_PRIOR_STRENGTH)
    parser.add_argument("--floor", type=float, default=DEFAULT_CETA_FLOOR)
    parser.add_argument("--quantile", type=float, default=DEFAULT_PROB_QUANTILE)
    args = parser.parse_args()
    manifest = build_stage3_cache(
        positions_dir=args.positions,
        phases_csv=args.phases,
        mece_cache=args.mece_cache,
        ranking_csv=args.ranking,
        out_dir=args.out,
        prior_strength=args.prior_strength,
        floor=args.floor,
        quantile=args.quantile,
    )
    print(json.dumps(manifest["stats"], indent=2))


if __name__ == "__main__":
    main()
