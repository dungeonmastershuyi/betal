"""Parity-safe alpha-beta search for DualHeadNNUE with PV value & style backup.

Eliminates odd/even-ply style cancellation by keeping the Value Head strictly
zero-sum while always orienting the root player's style score from the root
player's perspective across every ply.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import inf

import chess

from dual_nnue import DualEval


MATE_SCORE = 100_000.0
_PIECE_VALUE = (0, 1, 3, 3, 5, 9, 20)


@dataclass(frozen=True)
class DualSearchResult:
    move: chess.Move | None
    score: float | None          # Root player's combined objective J_root in [-1, 1] (or mate score)
    value_root: float | None     # Zero-sum value at PV leaf from root perspective in [-1, 1] (or +/-1 on mate)
    u_white: float | None        # Unsigned White style score at PV leaf in [0, 1]
    u_black: float | None        # Unsigned Black style score at PV leaf in [0, 1]
    depth: int
    nodes: int


class _SearchStopped(Exception):
    pass


def _move_priority(board: chess.Board, move: chess.Move) -> tuple[int, int]:
    victim = board.piece_type_at(move.to_square)
    if victim is None and board.is_en_passant(move):
        victim = chess.PAWN
    gain = _PIECE_VALUE[victim or 0]
    if move.promotion:
        gain += _PIECE_VALUE[move.promotion] - _PIECE_VALUE[chess.PAWN]
    attacker = board.piece_type_at(move.from_square) if gain else None
    return gain, -_PIECE_VALUE[attacker or 0]


def _terminal_score(board: chess.Board, ply: int, root_color: chess.Color) -> tuple[float, float] | None:
    """Return (negamax_score_for_stm, value_for_root) if automatic terminal board, else None."""
    outcome = board.outcome(claim_draw=False)
    if outcome is None:
        return None
    if outcome.winner is None:
        return 0.0, 0.0
    stm_score = (MATE_SCORE - ply) if outcome.winner == board.turn else (ply - MATE_SCORE)
    root_val = 1.0 if outcome.winner == root_color else -1.0
    return stm_score, root_val


def search_dual(
    board: chess.Board,
    evaluate: Callable[[chess.Board], DualEval],
    depth: int = 2,
    *,
    style_weight: float = 0.6,
    stop: Callable[[], bool] | None = None,
    root_moves: Iterable[chess.Move] | None = None,
    node_limit: int | None = None,
) -> DualSearchResult:
    """Iterative-deepening alpha-beta search with parity-safe root-perspective style scoring.

    At every nonterminal leaf s, for root player c = board.turn:
      v_root(s) = +v_stm(s) if s.turn == c else -v_stm(s)
      u_root(s) = u_white(s) if c == WHITE else u_black(s)
      J_root(s) = (1 - style_weight) * v_root(s) + style_weight * (2 * u_root(s) - 1)

    Negamax evaluates +J_root when s.turn == c and -J_root when s.turn != c,
    guaranteeing root player c ALWAYS maximizes +v_root and +u_root at every odd and even depth.
    """
    if depth < 1:
        raise ValueError("search depth must be at least 1")
    if not 0.0 <= style_weight <= 1.0:
        raise ValueError("style_weight must lie in [0, 1]")
    if node_limit is not None and node_limit < 0:
        raise ValueError("node_limit must be nonnegative")

    root_color = board.turn
    term = _terminal_score(board, 0, root_color)
    if term is not None:
        stm_score, root_val = term
        ev = evaluate(board)
        return DualSearchResult(None, stm_score, root_val, ev.u_white, ev.u_black, 0, 0)

    allowed = None if root_moves is None else set(root_moves)
    candidates = [m for m in board.legal_moves if allowed is None or m in allowed]
    candidates.sort(key=lambda m: _move_priority(board, m), reverse=True)
    if not candidates:
        return DualSearchResult(None, None, None, None, None, 0, 0)

    nodes = 0

    def negamax(
        remaining: int, ply: int, alpha: float, beta: float
    ) -> tuple[float, chess.Move | None, float, float, float]:
        nonlocal nodes
        if (node_limit is not None and nodes >= node_limit) or (stop and stop()):
            raise _SearchStopped
        nodes += 1
        if ply == 0:
            moves = candidates
        else:
            t = _terminal_score(board, ply, root_color)
            if t is not None:
                stm_score, root_val = t
                ev = evaluate(board)
                return stm_score, None, root_val, ev.u_white, ev.u_black
            if remaining == 0:
                ev = evaluate(board)
                if not (-1.0 <= ev.value_stm <= 1.0 and 0.0 <= ev.u_white <= 1.0 and 0.0 <= ev.u_black <= 1.0):
                    raise ValueError(f"Out-of-range DualEval: {ev}")
                same_as_root = board.turn == root_color
                v_root = ev.value_stm if same_as_root else -ev.value_stm
                u_root = ev.u_white if root_color == chess.WHITE else ev.u_black
                j_root = (1.0 - style_weight) * v_root + style_weight * (2.0 * u_root - 1.0)
                stm_obj = j_root if same_as_root else -j_root
                return stm_obj, None, v_root, ev.u_white, ev.u_black
            moves = sorted(board.legal_moves, key=lambda m: _move_priority(board, m), reverse=True)

        best_score = -inf
        best_move = None
        best_v = 0.0
        best_uw = 0.5
        best_ub = 0.5
        for move in moves:
            board.push(move)
            try:
                reply, _, pv_v, pv_uw, pv_ub = negamax(remaining - 1, ply + 1, -beta, -alpha)
            finally:
                board.pop()
            score = -reply
            if score > best_score:
                best_score, best_move, best_v, best_uw, best_ub = score, move, pv_v, pv_uw, pv_ub
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        return best_score, best_move, best_v, best_uw, best_ub

    best_move = candidates[0]
    best_score: float | None = None
    best_v: float | None = None
    best_uw: float | None = None
    best_ub: float | None = None
    completed = 0

    for iteration in range(1, depth + 1):
        try:
            best_score, best_move, best_v, best_uw, best_ub = negamax(iteration, 0, -inf, inf)
        except _SearchStopped:
            break
        completed = iteration
        candidates.remove(best_move)
        candidates.insert(0, best_move)

    return DualSearchResult(best_move, best_score, best_v, best_uw, best_ub, completed, nodes)
