"""Dual-Head HalfKP NNUE (strictly zero-sum Value Head + Per-Color Style Head)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from pathlib import Path

import chess
import numpy as np
import torch
from torch import Tensor, nn


FEATURE_COUNT = 64 * 10 * 64
FEATURE_SET = "HalfKP-40960-rotate180-v1"
ARCHITECTURE = "DualHeadHalfKP(256x2)-32-32-(1v+2s)-v1"
PADDING = 65535
SLOT_COUNT = 30


def halfkp(board: chess.Board, perspective: chess.Color) -> tuple[int, ...]:
    """Return sparse king/piece HalfKP feature IDs in [0, 40960)."""
    king = board.king(perspective)
    if king is None:
        raise ValueError("HalfKP requires a king for each perspective")
    rotation = 0 if perspective == chess.WHITE else 63
    king_offset = (king ^ rotation) * 10
    active = []
    for square, piece in board.piece_map().items():
        if piece.piece_type != chess.KING:
            kind = 2 * (piece.piece_type - 1) + int(piece.color != perspective)
            active.append((king_offset + kind) * 64 + (square ^ rotation))
    return tuple(sorted(active))


class DualHeadNNUE(nn.Module):
    """Return (value_logit [B], style_logits [B, 2]) for side-to-move boards.

    value_logit: sigmoid predicts side-to-move expected points (zero-sum).
    style_logits[:, 0]: sigmoid predicts side-to-move's style alignment in [0, 1].
    style_logits[:, 1]: sigmoid predicts opponent's style alignment in [0, 1].
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.EmbeddingBag(FEATURE_COUNT, 256, mode="sum", sparse=True)
        nn.init.uniform_(self.features.weight, -0.05, 0.05)
        self.feature_bias = nn.Parameter(torch.zeros(256))
        self.hidden1 = nn.Linear(512, 32)
        self.hidden2 = nn.Linear(32, 32)
        self.value_out = nn.Linear(32, 1)
        self.style_out = nn.Linear(32, 2)

    def forward(self, feature_ids: Tensor, offsets: Tensor) -> tuple[Tensor, Tensor]:
        accumulators = self.features(feature_ids, offsets) + self.feature_bias
        paired = accumulators.clamp(0.0, 1.0).reshape(-1, 512)
        h = self.hidden1(paired).clamp(0.0, 1.0)
        h = self.hidden2(h).clamp(0.0, 1.0)
        return self.value_out(h).squeeze(-1), self.style_out(h)


def load_dual_model(path: str | Path) -> DualHeadNNUE:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint.get("architecture"), checkpoint.get("feature_set")) != (ARCHITECTURE, FEATURE_SET):
        raise ValueError("Checkpoint uses a different DualHeadNNUE architecture or feature set")
    model = DualHeadNNUE()
    model.load_state_dict(checkpoint["model_state"])
    return model.eval()


@dataclass(frozen=True)
class DualEval:
    value_stm: float  # [-1, 1] strictly zero-sum side-to-move strength
    u_white: float    # [0, 1] unsigned White style score
    u_black: float    # [0, 1] unsigned Black style score


class DualNNUEEvaluator:
    """Cached side-to-move value + per-color style evaluator using fast float32 NumPy inference."""

    def __init__(self, weights_or_model: str | Path | DualHeadNNUE, *, cache_size: int = 32_768) -> None:
        self.model = (
            weights_or_model.eval()
            if isinstance(weights_or_model, DualHeadNNUE)
            else load_dual_model(weights_or_model)
        )
        self._w_emb = self.model.features.weight.detach().cpu().numpy().astype(np.float32, copy=True)
        self._b_emb = self.model.feature_bias.detach().cpu().numpy().astype(np.float32, copy=True)
        w1 = self.model.hidden1.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
        self._w1_stm = np.ascontiguousarray(w1[:256])
        self._w1_opp = np.ascontiguousarray(w1[256:])
        self._b1 = self.model.hidden1.bias.detach().cpu().numpy().astype(np.float32, copy=True)
        self._w2 = np.ascontiguousarray(self.model.hidden2.weight.detach().cpu().numpy().T.astype(np.float32, copy=True))
        self._b2 = self.model.hidden2.bias.detach().cpu().numpy().astype(np.float32, copy=True)
        self._wv = self.model.value_out.weight.detach().cpu().numpy().reshape(-1).astype(np.float32, copy=True)
        self._bv = float(self.model.value_out.bias.detach().cpu().item())
        self._ws = np.ascontiguousarray(self.model.style_out.weight.detach().cpu().numpy().T.astype(np.float32, copy=True))
        self._bs = self.model.style_out.bias.detach().cpu().numpy().astype(np.float32, copy=True)
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple, DualEval] = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def __call__(self, board: chess.Board) -> DualEval:
        key = (
            board.pawns, board.knights, board.bishops, board.rooks,
            board.queens, board.kings, board.occupied_co[chess.WHITE], board.turn,
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        us = list(halfkp(board, board.turn))
        them = list(halfkp(board, not board.turn))
        a_stm = self._w_emb[us].sum(axis=0) + self._b_emb if us else self._b_emb.copy()
        a_opp = self._w_emb[them].sum(axis=0) + self._b_emb if them else self._b_emb.copy()
        np.clip(a_stm, 0.0, 1.0, out=a_stm)
        np.clip(a_opp, 0.0, 1.0, out=a_opp)
        h = a_stm @ self._w1_stm + a_opp @ self._w1_opp + self._b1
        np.clip(h, 0.0, 1.0, out=h)
        h = h @ self._w2 + self._b2
        np.clip(h, 0.0, 1.0, out=h)

        vl = float(np.dot(h, self._wv)) + self._bv
        sl = h @ self._ws + self._bs
        sl0 = float(sl[0])
        sl1 = float(sl[1])
        if not (math.isfinite(vl) and math.isfinite(sl0) and math.isfinite(sl1)):
            raise ValueError("DualHeadNNUE produced non-finite evaluation")

        u_stm = 1.0 / (1.0 + math.exp(-sl0)) if sl0 >= 0.0 else math.exp(sl0) / (1.0 + math.exp(sl0))
        u_opp = 1.0 / (1.0 + math.exp(-sl1)) if sl1 >= 0.0 else math.exp(sl1) / (1.0 + math.exp(sl1))
        value_stm = math.tanh(vl * 0.5)
        if board.turn == chess.WHITE:
            out = DualEval(value_stm=value_stm, u_white=u_stm, u_black=u_opp)
        else:
            out = DualEval(value_stm=value_stm, u_white=u_opp, u_black=u_stm)

        if len(self._cache) >= self._cache_size:
            self._cache.popitem(last=False)
        self._cache[key] = out
        return out
