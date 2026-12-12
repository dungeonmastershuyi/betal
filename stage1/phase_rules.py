"""Standalone Stage 1 game phase splitter (betal-phase-v2-weighted).

Pure board-state, monotonic rules using weighted non-pawn material
(Q=4, R=2, B/N=1, max 24) and back-rank piece development.
See dec12run/stage1/PHASE_STANDARD.md for the full specification.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import chess


RULE_VERSION = "betal-phase-v2-weighted"
PHASES = ("opening", "middlegame", "endgame")

# Weighted non-pawn material thresholds (max 24 at standard start)
MIDDLEGAME_MAX_WEIGHT = 18
ENDGAME_MAX_WEIGHT = 8
ENDGAME_QUEENLESS_MAX_WEIGHT = 12
BACK_RANK_SINGLE_BELOW = 4
BACK_RANK_BOTH_MAX = 4

MIDDLEGAME_REASONS = ("material", "white_back_rank", "black_back_rank", "both_developed")
ENDGAME_REASONS = ("material", "queenless_material")


@dataclass(frozen=True)
class PhaseBoundaries:
    """First boundary ply reaching each phase (0 = starting board, ply_count = final board)."""

    ply_count: int
    middlegame_ply: int | None
    endgame_ply: int | None
    middlegame_reason: str | None
    endgame_reason: str | None

    def phase_at(self, boundary_ply: int) -> str:
        """Return the phase label at boundary_ply in [0, ply_count]."""
        if not 0 <= boundary_ply <= self.ply_count:
            raise ValueError(f"Boundary {boundary_ply} outside 0..{self.ply_count}")
        if self.endgame_ply is not None and boundary_ply >= self.endgame_ply:
            return "endgame"
        if self.middlegame_ply is not None and boundary_ply >= self.middlegame_ply:
            return "middlegame"
        return "opening"

    def phase_counts(self) -> dict[str, int]:
        """Count boundary occurrences in each phase from 0 through ply_count inclusive."""
        total = self.ply_count + 1
        end_start = total if self.endgame_ply is None else self.endgame_ply
        mid_start = end_start if self.middlegame_ply is None else self.middlegame_ply
        return {
            "opening": mid_start,
            "middlegame": end_start - mid_start,
            "endgame": total - end_start,
        }


def phase_weight(board: chess.Board) -> int:
    """Compute total non-pawn material phase weight: 4*Q + 2*R + 1*(B+N)."""
    return (
        4 * board.queens.bit_count()
        + 2 * board.rooks.bit_count()
        + (board.bishops | board.knights).bit_count()
    )


def _endgame_reason(board: chess.Board, weight: int) -> str | None:
    if weight <= ENDGAME_MAX_WEIGHT:
        return "material"
    if board.queens == 0 and weight <= ENDGAME_QUEENLESS_MAX_WEIGHT:
        return "queenless_material"
    return None


def _middlegame_reason(board: chess.Board, weight: int) -> str | None:
    if weight <= MIDDLEGAME_MAX_WEIGHT:
        return "material"
    white_home = (board.occupied_co[chess.WHITE] & chess.BB_RANK_1).bit_count()
    if white_home < BACK_RANK_SINGLE_BELOW:
        return "white_back_rank"
    black_home = (board.occupied_co[chess.BLACK] & chess.BB_RANK_8).bit_count()
    if black_home < BACK_RANK_SINGLE_BELOW:
        return "black_back_rank"
    if white_home <= BACK_RANK_BOTH_MAX and black_home <= BACK_RANK_BOTH_MAX:
        return "both_developed"
    return None


def _replay(start: chess.Board, moves: Iterable[chess.Move]) -> Iterator[chess.Board]:
    if type(start) is not chess.Board or start.chess960 or not start.is_valid():
        raise ValueError("Expected a valid standard-chess starting position")
    board = start.copy(stack=False)
    yield board
    for ply, move in enumerate(moves, start=1):
        if not board.is_legal(move):
            raise ValueError(f"Illegal move {move} at ply {ply}")
        board.push(move)
        yield board


def split_game(start: chess.Board, moves: Iterable[chess.Move]) -> PhaseBoundaries:
    """Replay a standard-chess game once and return monotonic phase boundaries."""
    middle = end = mid_reason = end_reason = None
    ply = 0
    for ply, board in enumerate(_replay(start, moves)):
        if end is not None:
            continue
        weight = phase_weight(board)
        reason = _endgame_reason(board, weight)
        if reason is not None:
            end, end_reason = ply, reason
        elif middle is None:
            reason = _middlegame_reason(board, weight)
            if reason is not None:
                middle, mid_reason = ply, reason
    return PhaseBoundaries(ply, middle, end, mid_reason, end_reason)


def split_uci_game(start_fen: str, uci_moves: Iterable[str]) -> PhaseBoundaries:
    """Convenience wrapper accepting a starting FEN and iterable of UCI strings."""
    return split_game(chess.Board(start_fen), (chess.Move.from_uci(u) for u in uci_moves))
