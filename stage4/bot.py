"""Playable Betal Dual-Head NNUE chess bot adapter (UCI & Python API)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import chess

DEC12_ROOT = Path(__file__).resolve().parents[1]
STAGE3_DIR = DEC12_ROOT / "stage3"
if str(STAGE3_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_DIR))

from dual_nnue import DualNNUEEvaluator
from dual_search import DualSearchResult, search_dual


class BetalBot:
    """Parity-safe Dual-Head Betal chess engine with tunable style intensity."""

    def __init__(self, checkpoint: str | Path, *, depth: int = 3, style_weight: float = 0.5) -> None:
        self.checkpoint = Path(checkpoint)
        self.depth = depth
        self.style_weight = style_weight
        self.evaluator = DualNNUEEvaluator(self.checkpoint)

    def choose_move(self, board: chess.Board, *, depth: int | None = None, style_weight: float | None = None) -> DualSearchResult:
        return search_dual(
            board,
            self.evaluator,
            depth=self.depth if depth is None else depth,
            style_weight=self.style_weight if style_weight is None else style_weight,
        )


def run_uci(bot: BetalBot) -> None:
    board = chess.Board()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "uci":
            print("id name Betal-DualHead-v1", flush=True)
            print("id author Shuyi Liu", flush=True)
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            board = chess.Board()
            bot.evaluator.clear_cache()
        elif cmd == "position":
            if "startpos" in parts:
                board = chess.Board()
                idx = parts.index("startpos") + 1
            elif "fen" in parts:
                idx = parts.index("fen") + 1
                fen = " ".join(parts[idx : idx + 6])
                board = chess.Board(fen)
                idx += 6
            else:
                idx = len(parts)
            if idx < len(parts) and parts[idx] == "moves":
                for uci in parts[idx + 1 :]:
                    board.push_uci(uci)
        elif cmd == "go":
            d = bot.depth
            if "depth" in parts:
                d = max(1, int(parts[parts.index("depth") + 1]))
            res = bot.choose_move(board, depth=d)
            move_str = res.move.uci() if res.move is not None else "0000"
            print(f"bestmove {move_str}", flush=True)
        elif cmd == "quit":
            break


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--style-weight", type=float, default=0.5)
    parser.add_argument("--fen", help="Evaluate one FEN and print best move instead of starting UCI loop")
    args = parser.parse_args()
    bot = BetalBot(args.checkpoint, depth=args.depth, style_weight=args.style_weight)
    if args.fen:
        board = chess.Board(args.fen)
        res = bot.choose_move(board)
        print(
            f"bestmove={res.move.uci() if res.move else 'none'} "
            f"score={res.score:.4f} value_root={res.value_root:.4f} "
            f"u_white={res.u_white:.4f} u_black={res.u_black:.4f} nodes={res.nodes}"
        )
    else:
        run_uci(bot)


if __name__ == "__main__":
    main()
