# Stage 3 · Dual-Head NNUE & Parity-Safe Search (`DualHeadHalfKP-v1`)

Architecture specification solving the zero-sum negamax parity bug identified in [../guideline.md](../guideline.md) (Gate 4A). Implemented in [dual_nnue.py](dual_nnue.py), [dual_search.py](dual_search.py), [prepare_stage3_cache.py](prepare_stage3_cache.py), and [train_crazy_teacher.py](train_crazy_teacher.py).

## 1. Root Cause of the Parity Bug (Old Single-Head Design)

In the earlier single-head teacher, both White-to-move (`s_W`) and Black-to-move (`s_B`) boards received the same unsigned positive style term `+0.6 * style(i)`. Because negamax negates scores at every ply (`score = -reply`), a single value head must satisfy $v(s_W) \approx -v(s_B)$. An unsigned positive style offset breaks zero-sum symmetry:
- At odd plies (e.g., depth 1, evaluating $s_B$ after White's move), White maximizes $-v(s_B)$ and actively **avoids** target-style boards.
- At even plies (e.g., depth 2, evaluating $s_W$ after Black's reply), White maximizes $+v(s_W)$ and **chases** target-style boards.

## 2. Dual-Head NNUE Solution

Keep the existing sparse HalfKP feature set (`HalfKP-40960-rotate180-v1`, side-to-move perspective first, opponent second) and shared trunk `HalfKP(256x2)-32-32`, branching into two decoupled heads:

1. **Zero-Sum Value Head (`value_out: 32 -> 1`)**: predicts side-to-move expected outcome $\hat{p}_v = \sigma(\text{logit}_v)$ (converted to $v_{\text{stm}}(s) = \tanh(\text{logit}_v / 2) \in [-1, 1]$). Trained strictly on zero-sum outcomes (`1 / 0.5 / 0`) and zero-sum minimax backups.
2. **Per-Color Style Head (`style_out: 32 -> 2`)**: predicts `(u_stm, u_opp)` in $[0, 1]^2$ — the side-to-move's style alignment and the opponent's style alignment — trained on `(s_stm(i), s_opp(i))` from [CETA_STANDARD.md](CETA_STANDARD.md).

### Crazy Teacher Training Loss

$$\mathcal{L}(i) = 0.4 \cdot \text{BCE}\!\bigl(\text{logit}_v(i),\; \text{outcome}_{\text{stm}}(i)\bigr) + 0.6 \cdot \frac{\text{BCE}(\text{logit}_{u,\text{stm}}(i),\, s_{\text{stm}}(i)) + \text{BCE}(\text{logit}_{u,\text{opp}}(i),\, s_{\text{opp}}(i))}{2}$$

## 3. Parity-Safe Root-Perspective Search

During alpha–beta search for root player $c \in \{\text{White}, \text{Black}\}$ with style intensity $w_s \in [0, 1]$ (Crazy Teacher uses $w_s = 0.6$):

1. At any leaf $s$, map zero-sum strength to root perspective: $v_c(s) = +v_{\text{stm}}(s)$ if `s.turn == c` else $-v_{\text{stm}}(s)$.
2. Read the root player's unsigned style score $u_c(s) \in [0, 1]$ (never negated by ply parity).
3. Form the root-consistent objective $J_c(s) = (1 - w_s)\, v_c(s) + w_s\, (2 u_c(s) - 1) \in [-1, 1]$, and negate only once for negamax's side-to-move convention when `s.turn != c`.

Result: at **every** depth (odd or even), root player $c$ consistently maximizes both strength $v_c$ and style $u_c$, and a single checkpoint natively supports both sides of a compound prompt (*"White attacks while Black defends"*). Principal-variation backup carries `(pv_value_root, pv_u_white, pv_u_black)` up the tree at zero extra search cost for Stage 4 distillation.
