"""MECE 4-branch, 13-leaf move decision tree evaluator (betal-mece-v1).

Pure bitboard classification of every legal choice (>= 2 legal moves),
stratified by color and Stage 1 phase (betal-phase-v2-weighted).
See dec12run/stage2/EVALUATOR_STANDARD.md for exact definitions.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
import sys

import chess
import numpy as np

STAGE1_DIR = Path(__file__).resolve().parents[1] / "stage1"
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from phase_rules import PHASES, PhaseBoundaries


EVALUATOR_VERSION = "betal-mece-v1"
SIDES = ("white", "black")

LEAVES = (
    "1a_passive_recapture",
    "1b_active_neglect_recapture",
    "2a_checking_capture",
    "2b_quiet_check",
    "3a_free_or_winning_capture",
    "3b_active_equal_exchange",
    "3c_active_unequal_exchange",
    "4a_defensive_consolidation",
    "4b_immediate_tactical_threat",
    "4c_tactical_buildup_plan",
    "4d_positional_opening",
    "4e_positional_middlegame",
    "4f_positional_endgame",
)

BRANCHES = {
    "branch_recapture_opp": ("1a_passive_recapture", "1b_active_neglect_recapture"),
    "branch_checking": ("2a_checking_capture", "2b_quiet_check"),
    "branch_capture": (
        "3a_free_or_winning_capture",
        "3b_active_equal_exchange",
        "3c_active_unequal_exchange",
    ),
    "branch_quiet": (
        "4a_defensive_consolidation",
        "4b_immediate_tactical_threat",
        "4c_tactical_buildup_plan",
        "4d_positional_opening",
        "4e_positional_middlegame",
        "4f_positional_endgame",
    ),
}

# 17 per-side target axes (13 MECE leaves + 3 main parent branches + conditional recapture neglect)
AXES = (
    *LEAVES,
    "branch_checking",
    "branch_capture",
    "branch_quiet",
    "cond_neglect_recapture",
)

DEFAULT_PRIOR_CHOICES = 10.0
DEFAULT_PRIOR_RECAPTURE = 3.0

_PIECE_VALUE = (0, 1, 3, 3, 5, 9, 0)  # indexed by python-chess piece type


def attacks_mask_color(board: chess.Board, color: chess.Color) -> int:
    """Bitmask of all squares geometrically attacked by `color`."""
    mask = 0
    for sq in chess.scan_forward(board.occupied_co[color]):
        mask |= board.attacks_mask(sq)
    return mask


def king_zone_attacks(board: chess.Board, king_color: chess.Color, enemy_att: int) -> int:
    """Count of squares in `king_color`'s 9-square king zone attacked by enemy_att."""
    king = board.king(king_color)
    zone = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    return (zone & enemy_att).bit_count()


def hanging_non_pawns(board: chess.Board, color: chess.Color, own_att: int, enemy_att: int) -> int:
    """Bitmask of friendly non-pawn, non-king pieces attacked & undefended or attacked by an enemy pawn."""
    non_pawns = board.occupied_co[color] & ~(board.pawns | board.kings)
    attacked = non_pawns & enemy_att
    if not attacked:
        return 0
    undefended = attacked & ~own_att
    enemy_pawn_att = 0
    for sq in chess.scan_forward(board.pawns & board.occupied_co[not color]):
        enemy_pawn_att |= chess.BB_PAWN_ATTACKS[not color][sq]
    return undefended | (attacked & enemy_pawn_att)


def classify_game(
    start: chess.Board,
    moves: Iterable[chess.Move],
    middlegame_ply: int | None,
    endgame_ply: int | None,
) -> dict[tuple[str, str], dict[str, int]]:
    """Classify every legal choice in one game into the 13 MECE leaves per (side, phase)."""
    if type(start) is not chess.Board or start.chess960 or not start.is_valid():
        raise ValueError("Expected a valid standard-chess starting board")
    move_list = list(moves)
    for bound in (middlegame_ply, endgame_ply):
        if bound is not None and not 0 <= bound <= len(move_list):
            raise ValueError("Phase boundary outside the main line")
    if middlegame_ply is not None and endgame_ply is not None and middlegame_ply >= endgame_ply:
        raise ValueError("Middlegame boundary must precede endgame boundary")

    phases = PhaseBoundaries(len(move_list), middlegame_ply, endgame_ply, None, None)
    board = start.copy(stack=False)
    totals: dict[tuple[str, str], Counter[str]] = {}
    last_capture_sq: int | None = None

    own_att = attacks_mask_color(board, board.turn)
    opp_att = attacks_mask_color(board, not board.turn)

    for ply, move in enumerate(move_list):
        if not board.is_legal(move):
            raise ValueError(f"Illegal move {move} at ply {ply + 1}")
        mover = board.turn
        is_cap = board.is_capture(move)

        legal_iter = board.generate_legal_moves()
        next(legal_iter, None)
        has_choice = next(legal_iter, None) is not None

        phase = phases.phase_at(ply)
        mover_pt = board.piece_type_at(move.from_square)
        cap_pt = (
            (chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square))
            if is_cap
            else 0
        )

        recap_opp = False
        if has_choice and last_capture_sq is not None:
            sq_bb = chess.BB_SQUARES[last_capture_sq]
            if next(board.generate_legal_captures(to_mask=sq_bb), None) is not None:
                if any(m.to_square != last_capture_sq for m in board.generate_legal_moves()):
                    recap_opp = True

        pre_own_kz = pre_enemy_kz = pre_hanging = 0
        was_on_open_file = False
        if has_choice and not recap_opp and not is_cap:
            pre_own_kz = king_zone_attacks(board, mover, opp_att)
            pre_enemy_kz = king_zone_attacks(board, not mover, own_att)
            pre_hanging = hanging_non_pawns(board, mover, own_att, opp_att)
            if mover_pt in (chess.ROOK, chess.QUEEN):
                fmask = chess.BB_FILES[chess.square_file(move.from_square)]
                was_on_open_file = (fmask & board.pawns & board.occupied_co[mover]) == 0

        board.push(move)
        mover_att_after = attacks_mask_color(board, mover)
        opp_att_after = attacks_mask_color(board, not mover)

        if has_choice:
            if recap_opp:
                leaf = (
                    "1a_passive_recapture"
                    if move.to_square == last_capture_sq
                    else "1b_active_neglect_recapture"
                )
            elif board.is_check():
                leaf = "2a_checking_capture" if is_cap else "2b_quiet_check"
            elif is_cap:
                defended = bool(opp_att_after & chess.BB_SQUARES[move.to_square])
                if (not defended) or (_PIECE_VALUE[cap_pt] > _PIECE_VALUE[mover_pt]):
                    leaf = "3a_free_or_winning_capture"
                elif _PIECE_VALUE[cap_pt] == _PIECE_VALUE[mover_pt]:
                    leaf = "3b_active_equal_exchange"
                else:
                    leaf = "3c_active_unequal_exchange"
            else:
                post_own_kz = king_zone_attacks(board, mover, opp_att_after)
                post_hanging = hanging_non_pawns(board, mover, mover_att_after, opp_att_after)
                if (
                    (pre_own_kz > 0 and post_own_kz < pre_own_kz)
                    or (pre_hanging != 0 and post_hanging.bit_count() < pre_hanging.bit_count())
                ):
                    leaf = "4a_defensive_consolidation"
                else:
                    piece_att = board.attacks_mask(move.to_square)
                    enemy_non_pawns = board.occupied_co[not mover] & ~(board.pawns | board.kings)
                    hit_non_pawns = piece_att & enemy_non_pawns
                    undef_hit = hit_non_pawns & ~opp_att_after
                    higher_hit = False
                    if hit_non_pawns:
                        mv = _PIECE_VALUE[move.promotion or mover_pt]
                        for sq in chess.scan_forward(hit_non_pawns):
                            if _PIECE_VALUE[board.piece_type_at(sq)] > mv:
                                higher_hit = True
                                break
                    if bool(undef_hit) or higher_hit or (hit_non_pawns.bit_count() >= 2):
                        leaf = "4b_immediate_tactical_threat"
                    else:
                        post_enemy_kz = king_zone_attacks(board, not mover, mover_att_after)
                        pawn_break = (
                            mover_pt == chess.PAWN
                            and not move.promotion
                            and bool(
                                chess.BB_PAWN_ATTACKS[mover][move.to_square]
                                & board.pawns
                                & board.occupied_co[not mover]
                            )
                        )
                        open_file_push = False
                        if mover_pt in (chess.ROOK, chess.QUEEN) and not was_on_open_file:
                            fmask = chess.BB_FILES[chess.square_file(move.to_square)]
                            open_file_push = (fmask & board.pawns & board.occupied_co[mover]) == 0
                        if (post_enemy_kz > pre_enemy_kz) or pawn_break or open_file_push:
                            leaf = "4c_tactical_buildup_plan"
                        elif phase == "opening":
                            leaf = "4d_positional_opening"
                        elif phase == "middlegame":
                            leaf = "4e_positional_middlegame"
                        else:
                            leaf = "4f_positional_endgame"

            bucket = totals.setdefault((chess.COLOR_NAMES[mover], phase), Counter())
            bucket[leaf] += 1

        last_capture_sq = move.to_square if is_cap else None
        own_att, opp_att = opp_att_after, mover_att_after

    return {
        group: {leaf: int(counter[leaf]) for leaf in LEAVES}
        for group, counter in totals.items()
    }


def shrink_rate(counts: np.ndarray, denoms: np.ndarray, prior: float, strength: float) -> np.ndarray:
    """Empirical-Bayes Beta shrinkage: (count + m * prior) / (denom + m)."""
    if strength < 0:
        raise ValueError("Shrinkage strength must be nonnegative")
    num = counts.astype(np.float64) + strength * prior
    den = denoms.astype(np.float64) + strength
    return np.divide(num, den, out=np.full_like(num, prior, dtype=np.float64), where=den > 0)


def compute_axis_scores(
    leaf_counts: np.ndarray,
    *,
    prior_choices: float = DEFAULT_PRIOR_CHOICES,
    prior_recapture: float = DEFAULT_PRIOR_RECAPTURE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Convert raw leaf counts [N_games, 2_sides, 13_leaves] into shrunk [N_games, 2_sides, 17_axes].

    Returns (scores, priors_by_axis). Each axis uses its pooled catalogue prior across both sides.
    """
    if leaf_counts.ndim != 3 or leaf_counts.shape[1:] != (2, len(LEAVES)):
        raise ValueError(f"Expected shape (N, 2, {len(LEAVES)}), got {leaf_counts.shape}")
    idx = {name: i for i, name in enumerate(LEAVES)}
    choices = leaf_counts.sum(axis=2)  # [N, 2]
    total_choices = float(choices.sum())
    if total_choices <= 0:
        raise ValueError("Empty leaf count matrix")

    out = np.empty((leaf_counts.shape[0], 2, len(AXES)), dtype=np.float64)
    priors: dict[str, float] = {}

    for ax_i, axis in enumerate(AXES):
        if axis in idx:
            c = leaf_counts[:, :, idx[axis]]
            p = float(c.sum()) / total_choices
            out[:, :, ax_i] = shrink_rate(c, choices, p, prior_choices)
            priors[axis] = p
        elif axis in BRANCHES:
            cols = [idx[k] for k in BRANCHES[axis]]
            c = leaf_counts[:, :, cols].sum(axis=2)
            p = float(c.sum()) / total_choices
            out[:, :, ax_i] = shrink_rate(c, choices, p, prior_choices)
            priors[axis] = p
        elif axis == "cond_neglect_recapture":
            c_1a = leaf_counts[:, :, idx["1a_passive_recapture"]]
            c_1b = leaf_counts[:, :, idx["1b_active_neglect_recapture"]]
            denom = c_1a + c_1b
            tot_d = float(denom.sum())
            p = float(c_1b.sum()) / tot_d if tot_d > 0 else 0.0
            out[:, :, ax_i] = shrink_rate(c_1b, denom, p, prior_recapture)
            priors[axis] = p
        else:
            raise ValueError(f"Unknown axis: {axis}")
    return out, priors
