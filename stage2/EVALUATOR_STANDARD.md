# Stage 2 · MECE Move-Category Evaluator Standard (`betal-mece-v1`)

Standalone specification for categorizing observable chess moves via a **Mutually Exclusive, Collectively Exhaustive (MECE)** 4-branch, 13-leaf decision tree. Implemented in [move_tree.py](move_tree.py) and cached by [build_mece_cache.py](build_mece_cache.py).

## 1. Design Principles

- **Observable move behavior only (no blunder filtering):** Measures pure style directly from board geometry. Tactical soundness and playing strength are handled downstream by game outcomes and minimax search (Stages 3–4).
- **Choice eligibility:** Only played moves where the mover had **at least two legal moves** are classified (forced single replies carry no stylistic choice).
- **Phase attribution:** Every choice is assigned to the Stage 1 phase (`opening`, `middlegame`, `endgame`) of the **before-move** board using [../stage1/phase_rules.py](../stage1/phase_rules.py) (`betal-phase-v2-weighted`).
- **Fast O(1) bitboard evaluation:** Every predicate uses bitboard masks only (one attack-mask update per ply; ~22 seconds for all 20,000 games on 1 CPU core).

## 2. Strict Priority Decision Tree

Evaluate branches strictly in order `1 → 2 → 3 → 4` and leaves strictly `a → b → …` within each branch. Piece values for capture comparisons are `P=1, N=3, B=3, R=5, Q=9, K=0`.

| Branch / Leaf | Priority Condition (after verifying ≥ 2 legal moves) |
|---|---|
| **`[1]` Recapture Opportunity** | Immediately preceding ply was a capture landing on square `s`, AND mover has both ≥ 1 legal capture on `s` and ≥ 1 legal move not landing on `s`. |
| `1a_passive_recapture` | Move lands on `s` (straightforward recapture). |
| `1b_active_neglect_recapture` | Move does not land on `s` (zwischenzug, counter-attack, gambit, or tempo move). |
| **`[2]` Checking Moves** | Otherwise, board is in check immediately after the move. |
| `2a_checking_capture` | Move is a capture giving check. |
| `2b_quiet_check` | Move is a non-capturing check. |
| **`[3]` Capture Moves** | Otherwise, move is a non-checking capture; `defended` means opponent attacks `move.to_square` on the after-board. |
| `3a_free_or_winning_capture` | Target square is not defended, OR `val(captured) > val(mover)`. |
| `3b_active_equal_exchange` | Target square is defended AND `val(captured) == val(mover)` (simplification / active trade seeking). |
| `3c_active_unequal_exchange` | Target square is defended AND `val(captured) < val(mover)` (exchange or material sacrifice / imbalance). |
| **`[4]` Quiet Moves** | All remaining non-checking, non-capturing moves. |
| `4a_defensive_consolidation` | Own king-zone attacked squares strictly decrease (from `> 0`), OR count of friendly hanging non-pawn pieces (attacked & undefended, or attacked by an enemy pawn) strictly decreases. |
| `4b_immediate_tactical_threat` | Moved piece directly attacks an undefended enemy non-pawn piece, attacks a strictly higher-value enemy piece, or attacks ≥ 2 enemy non-pawn pieces simultaneously. |
| `4c_tactical_buildup_plan` | Opposing king-zone attacked squares strictly increase, OR non-capturing pawn push attacks an enemy pawn (pawn break), OR rook/queen moves onto an open or half-open file (no friendly pawns) from a closed file. |
| `4d_positional_opening` | Remaining quiet move during Stage 1 `opening`. |
| `4e_positional_middlegame` | Remaining quiet move during Stage 1 `middlegame`. |
| `4f_positional_endgame` | Remaining quiet move during Stage 1 `endgame`. |

## 3. Storage & Per-Game Empirical-Bayes Scoring

The SQLite cache stores raw integer counts for all 13 leaves per `(game_id, side, phase)` so every leaf share, parent-branch share, and conditional ratio is exact and reproducible:

- **Unconditional leaf or parent-branch share** (for axis $k$, catalogue prior $\bar{p}_k$, prior pseudo-count $m = 10$):
  $$\hat{r}_{g,c,k} = \frac{n_{g,c,k} + m \cdot \bar{p}_k}{N_{g,c} + m}$$
- **Conditional recapture neglect rate** (among games with recapture opportunities $n_1 = n_{1a} + n_{1b}$, prior $\bar{p}_{1b \mid 1}$, $m_c = 3$):
  $$\hat{r}^{\text{cond}}_{g,c,1b} = \frac{n_{g,c,1b} + m_c \cdot \bar{p}_{1b \mid 1}}{n_{g,c,1a} + n_{g,c,1b} + m_c}$$

This exposes **17 clean axes per side** (13 leaves + 3 parent branches `branch_checking`, `branch_capture`, `branch_quiet` + `cond_neglect_recapture`) = **34 White/Black axes** directly per game for Stage 2 ranker supervision and Stage 3/4 analysis.
