"""Per-game MECE phase-distinctiveness ceta mapping (betal-ceta-m2-tv).

Computes smooth, bounded per-(game, side, phase) multipliers in [floor, 1.0]
directly from the 13-leaf MECE move counts stored in mece-cache-20k.sqlite,
paired with Q_0.99 quantile-clipped probability normalization.
"""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

STAGE1_DIR = Path(__file__).resolve().parents[1] / "stage1"
STAGE2_DIR = Path(__file__).resolve().parents[1] / "stage2"
for d in (STAGE1_DIR, STAGE2_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from move_tree import EVALUATOR_VERSION, LEAVES, SIDES
from phase_rules import PHASES


CETA_VERSION = "betal-ceta-m2-tv"
DEFAULT_PHASE_PRIOR_STRENGTH = 6.0
DEFAULT_CETA_FLOOR = 0.25
DEFAULT_PROB_QUANTILE = 0.99


def normalize_probabilities(probs: np.ndarray, *, quantile: float = DEFAULT_PROB_QUANTILE) -> tuple[np.ndarray, float]:
    """Quantile-clipped ratio normalization into [0, 1]: min(1, p / Q_q(p))."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("Expected nonempty 1-D game probability array")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Probabilities must be finite and nonnegative")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("Quantile must lie in (0, 1]")
    scale = float(np.quantile(p, quantile))
    if scale <= 0.0:
        scale = float(p.max())
    if scale <= 0.0:
        raise ValueError("All probabilities are zero")
    normed = np.clip(p / scale, 0.0, 1.0).astype(np.float32)
    return normed, scale


def compute_phase_ceta(
    phase_leaf_counts: np.ndarray,
    *,
    prior_strength: float = DEFAULT_PHASE_PRIOR_STRENGTH,
    floor: float = DEFAULT_CETA_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute M2 per-(game, side, phase) ceta multipliers from counts [N, 2, 3, 13].

    Returns:
      ceta:           float32 [N, 2, 3] in [floor, 1.0]
      distinctiveness: float32 [N, 2, 3] TV distances in [0, 1]
      phase_priors:   float64 [3, 13] catalogue-wide leaf shares per phase
    """
    if phase_leaf_counts.ndim != 4 or phase_leaf_counts.shape[1:] != (2, len(PHASES), len(LEAVES)):
        raise ValueError(f"Expected shape (N, 2, {len(PHASES)}, {len(LEAVES)}), got {phase_leaf_counts.shape}")
    if prior_strength < 0 or not 0.0 <= floor <= 1.0:
        raise ValueError("Invalid prior_strength or floor")

    counts = phase_leaf_counts.astype(np.float64)
    # Catalogue-wide phase prior r_bar[ph, leaf]
    phase_totals = counts.sum(axis=(0, 1))  # [3, 13]
    phase_denoms = phase_totals.sum(axis=1, keepdims=True)  # [3, 1]
    if np.any(phase_denoms <= 0):
        raise ValueError("At least one game phase has zero total choices across the catalogue")
    phase_priors = phase_totals / phase_denoms  # [3, 13]

    # Shrunk per-(game, side, phase) leaf distributions r_hat[g, side, ph, leaf]
    n_choices = counts.sum(axis=3, keepdims=True)  # [N, 2, 3, 1]
    r_hat = (counts + prior_strength * phase_priors[None, None, :, :]) / (n_choices + prior_strength)

    # Total Variation distance from typical play in the same phase: 0.5 * sum |r_hat - r_bar|
    tv = 0.5 * np.abs(r_hat - phase_priors[None, None, :, :]).sum(axis=3)  # [N, 2, 3]

    # Normalize across phases per (game, side) into [floor, 1.0]
    tv_max = tv.max(axis=2, keepdims=True)  # [N, 2, 1]
    ratio = np.divide(tv, tv_max, out=np.ones_like(tv), where=tv_max > 0)
    ceta = floor + (1.0 - floor) * ratio
    return ceta.astype(np.float32), tv.astype(np.float32), phase_priors


def load_phase_ceta_from_cache(
    cache_path: Path,
    ordered_game_ids: list[int],
    *,
    prior_strength: float = DEFAULT_PHASE_PRIOR_STRENGTH,
    floor: float = DEFAULT_CETA_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load exact [N, 2, 3, 13] counts from mece-cache-20k.sqlite and compute M2 ceta."""
    places = {gid: i for i, gid in enumerate(ordered_game_ids)}
    leaf_cols = ", ".join(f'"{leaf}"' for leaf in LEAVES)
    counts = np.zeros((len(ordered_game_ids), 2, len(PHASES), len(LEAVES)), dtype=np.int32)
    uri = f"{cache_path.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        meta = dict(db.execute("SELECT key, value FROM metadata"))
        if meta.get("evaluator_version") != EVALUATOR_VERSION or tuple(json.loads(meta["leaves"])) != LEAVES:
            raise ValueError("MECE cache version or leaf schema mismatch")
        seen = {gid for gid, in db.execute("SELECT game_id FROM games")}
        if seen != set(ordered_game_ids):
            raise ValueError("MECE cache games disagree with requested game IDs")
        for gid, side, phase, *vals in db.execute(f"SELECT game_id, side, phase, {leaf_cols} FROM leaf_counts"):
            counts[places[gid], SIDES.index(side), PHASES.index(phase), :] = vals
    return compute_phase_ceta(counts, prior_strength=prior_strength, floor=floor)
