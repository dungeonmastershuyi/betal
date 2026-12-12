# Pre-Build Design Guidelines (`dec12run/`)

Combining post-presentation feedback from the professor and a second-pass review of the design ([../README.md](../README.md)), the four items below must be resolved before implementing and training the formalized Betal pipeline. **All gates (1, 2, 3, 4A, and 4B) are locked.**

---

## 1. Stage 1 · Game Phase Split Standard & Standalone Code

**Status:** Locked — Option A (`betal-phase-v2-weighted`), implemented in [stage1/PHASE_STANDARD.md](stage1/PHASE_STANDARD.md), [stage1/phase_rules.py](stage1/phase_rules.py), and [stage1/split_phases.py](stage1/split_phases.py); verified on the 20k cohort ([runs/stage1/cohort-20k.manifest.json](runs/stage1/cohort-20k.manifest.json)).

**Requirement**
Define clear, explicit standards for splitting a chess game into `opening`, `middlegame`, and `endgame`, implemented in a dedicated, standalone Stage 1 module (usable identically on historical games and self-play).

**Review notes & options**
- The existing splitter ([../code/game_phases.py](../code/game_phases.py)) reproduces Lichess `scalachess` 18.0.1 (`Divider.scala`): opening → middlegame at `pieces <= 10`, back-rank `< 4`, or 2×2 `mixedness > 150`; endgame at `pieces <= 6`. It is deterministic and already precomputed across `../data/derived/phase-labels/frozen-v1.csv`, **but** the `mixedness` lookup table is opaque to defend in a paper, and raw `pieces <= 6` treats `2Q + 2R + 2B` as an endgame while leaving queenless `2R + 5N/B` in the middlegame.
- **Option A (Transparent material + development rule):** Use standard weighted non-pawn material (`Q=4, R=2, B/N=1`, max 24) plus back-rank development (e.g., middlegame when weighted material `<= 18` or back rank `< 4`; endgame when weighted material `<= 8`, or queenless `<= 12`), monotonic. Recomputing labels on the 20k catalogue takes under 15 seconds.
- **Option B (Formalized Lichess rule):** Isolate exact `scalachess` rules into a clean standalone file with an explicit spec document, preserving exact compatibility with existing `frozen-v1.csv` and `stage4-starts-v1`.

---

## 2. Stage 2 · Style Evaluator Specifics

**Status:** Locked — 4-branch / 13-leaf MECE move-category decision tree (`betal-mece-v1`, no blunder filtering) with direct per-game empirical-Bayes shrunk targets (34 White/Black axes) and local open-source LLM prompt bank (`Qwen/Qwen2.5-1.5B-Instruct`, 986 split-isolated prompts). See [stage2/EVALUATOR_STANDARD.md](stage2/EVALUATOR_STANDARD.md), [runs/stage2/mece-cache-20k.manifest.json](runs/stage2/mece-cache-20k.manifest.json), and [runs/stage2/llm-prompts/manifest.json](runs/stage2/llm-prompts/manifest.json).

**Requirement**
Determine the exact dimensions, measurement rules, and prompt-generation setup for the Stage 2 style evaluator.

**Review notes & options**
- Three concrete weaknesses in the current 9-dimension evaluator ([../code/style_features.py](../code/style_features.py)):
  1. **Sacrifices vs. blunders are confounded:** `material_concessions` counts any piece left en prise that remains down ≥ 2 material points two plies later—meaning a blundered queen scores identically to a deliberate Tal sacrifice. Separating sound sacrifices (e.g., conditioning on non-losing outcome or bounded Stockfish WDL drop) or refining the feature avoids rewarding blunders.
  2. **Axis coverage:** Key human style traits (overall piece-exchange/simplification rate, center control / piece mobility, tactical sharpness / opposite-side castling) are absent, while narrow features like `doubled_pawn_acceptance` carry limited stylistic signal.
  3. **Low-opportunity variance:** Sparse dimensions (`queen_trade_acceptance`, `endgame_king_activity`, `material_concessions`) frequently have only 1–2 opportunities in a game, making raw `1/1 = 1.0` noisy. Store raw `(sum, n)` counts, and apply empirical-Bayes shrinkage `(sum + m * prior) / (n + m)` when computing per-game standardized rates.
- **Prompt generation:** Decide whether to use a local **open-source LLM** (as specified in [../README.md](../README.md)) to generate a frozen, split-isolated paraphrase bank from evaluator buzzwords, versus deterministic templates.

---

## 3. Stage 2 → Stage 3 · Hyperparameter Mapping (`ceta`)

**Status:** Locked — Option M2 (`betal-ceta-m2-tv`): quantile-clipped probability scaling (`Q_0.99`) paired with per-(game, side, phase) MECE Total Variation distinctiveness in `[0.25, 1.0]` (`m=6` phase shrinkage). See [stage3/CETA_STANDARD.md](stage3/CETA_STANDARD.md) and [stage3/ceta_mapping.py](stage3/ceta_mapping.py).

**Requirement**
Determine how to construct and apply the `(evaluator_dimension, game_phase) -> ceta` mapping between Stage 2 rankings and Stage 3 targets.

**Review notes & options**
- **Prevent probability scale collapse:** Across 20,000 games, raw softmax probabilities `p(g)` average `5e-5` (max typically `1e-3` to `1e-2`). Multiplying raw `p(g)` by unscaled `ceta` around `1.0` shrinks the 60% style term to `~1e-4`, letting the 40% outcome term dominate completely. Normalize `p(g)` explicitly (e.g., `p(g) / max p(g)` or rank-percentile / temperature rescaling) before applying relative `ceta` weights, keeping final style scores cleanly bounded in `[0, 1]`.
- **Hard vs. soft dimension assignment:**
  - *Hard (`ceta[d(g), phase]`):* Assign one dominant standardized dimension `d(g)` per game (exact match to the original formulation).
  - *Soft (`sum_d w(g, d) * ceta[d, phase]`):* Weight `ceta` across each game's normalized multi-dimension profile `w(g, d)` (reduces strictly to hard assignment when `w` is one-hot, while avoiding winner-take-all noise on multi-trait games and compound prompts).
- **Setting the table values:** Derive phase weights from each dimension's empirical phase activity/variance across the 20k catalogue (with `0` for phase-inactive cells such as endgame king activity in the opening), or validate a compact parameterized table rather than hand-guessing all entries.

---

## 4. Two Core Architectural Issues to Resolve

### 4A. Zero-Sum Symmetry Violation in Negamax Search

**Status:** Locked — Option A (`DualHeadHalfKP(256x2)-32-32-(1v+2s)-v1` + parity-safe root-perspective search), implemented in [stage3/STAGE3_ARCHITECTURE.md](stage3/STAGE3_ARCHITECTURE.md), [stage3/dual_nnue.py](stage3/dual_nnue.py), [stage3/dual_search.py](stage3/dual_search.py), [stage3/prepare_stage3_cache.py](stage3/prepare_stage3_cache.py), and [stage3/train_crazy_teacher.py](stage3/train_crazy_teacher.py); verified with odd/even depth 1–4 parity invariance tests ([tests/test_stage3_dual_teacher.py](tests/test_stage3_dual_teacher.py)).

**Issue**
In [../code/stage3_data.py](../code/stage3_data.py), every position `i` in game `g` receives:

$$\text{target}(i) = 0.6 \cdot p(g) \cdot \text{ceta}[d(g), \text{phase}(i)] + 0.4 \cdot \text{outcome}(i)$$

with the **same positive style scalar** applied on both White-to-move (`s_W`) and Black-to-move (`s_B`) boards.

In negamax alpha–beta search (`score = -reply`), a value network must be zero-sum ($v(s_W) \approx -v(s_B)$). Giving a positive style bonus to both sides breaks zero-sum symmetry and makes odd and even search plies actively cancel each other out:

- At **ply 1** (evaluating $s_B$ after White's move), White maximizes $-v(s_B)$, so White prefers boards that look **less** like the target game.
- At **ply 2** (evaluating $s_W$ after Black's reply), White prefers boards that look **more** like the target game.

**Takeaway**
A single zero-sum board-evaluation value head should not absorb an unsigned game-level style score on both colors. Either orient the style target by which color's style is being rewarded (color-conditioned / asymmetric style reward), or separate playing strength (zero-sum value head) from style preference (move/policy prior or color-specific style head added during search).

**Review notes & options**
- **Option A — Dual-Head NNUE (Value + Style):** Share the HalfKP backbone, branching into a strictly zero-sum **Value Head** $v(s) \in [-1, 1]$ and a separate **Per-Color Style Head** $(u_W(s), u_B(s)) \in [0, 1]^2$. Value backups remain strictly zero-sum, style scores are never sign-flipped across plies, compound two-player prompts (*"White attacks while Black defends"*) map naturally onto $(u_W, u_B)$, and style intensity becomes adjustable at inference time without retraining.
- **Option B — Single-Head Color-Oriented Value:** For a chosen playing side (e.g., White), enforce strict zero-sum complementarity (`target_B = 1 - target_W`) so $v(s_B) = -v(s_W)$ holds at every ply. Minimal change to `search.py`, though one checkpoint models one side's style at a time.

---

### 4B. Stage 4 Phase 2 & 3 Self-Play Volume and Checkpoint Selection

**Status:** Locked — Dual-Head PV distillation (`play_depth=2, teacher_depth=3, self_depth=3`), stratified Phase 1 labeling (optional `--max-games`, deadline run uses 4,000 games / ~350k positions preserving exact game-level splits), refreshed self-play with controlled early-ply diversity (`2,400 pos/epoch` across 4 rounds in Phase 2 and 5 rounds in Phase 3, exact 45/50/5 and 30/30/40 Stage 1 phase ratios, plus 15% Phase 1 historical replay anchor), and 40-game validation-gameplay + Stage 2 MECE style checkpoint selection on the 20 held-out validation starts (keeping the 20 test starts locked). See [stage4/STAGE4_PROTOCOL.md](stage4/STAGE4_PROTOCOL.md).

**Issue**
In the prior run, Phase 2 and Phase 3 drew only **400 positions per epoch** from 81 static self-play games and selected checkpoints using **Phase 1's fixed historical validation loss**—which picked **epoch 2** in both phases.

- Evaluating Phase 2 and Phase 3 solely on Phase 1's target (`1/3 teacher + 2/3 outcome`) penalizes the student whenever self-play adapts toward Phase 2 (`50/50`) or Phase 3 (`10/45/45`), which prevented the Phase 3 schedule from ever taking effect.
- Phase 2 and Phase 3 checkpoints should be selected using **actual gameplay and style metrics on the 20 validation starts**, not historical Phase 1 BCE alone.

**Review notes & options**
- **Validation-gameplay selection:** Evaluate candidate Phase 2/3 checkpoints via paired color-reversed matches on the 20 held-out **validation** starts (40 games) plus optional Stockfish 19 move-regret checks, measuring both playing strength (match score vs. Phase 1 baseline) and Stage 2 evaluator style adherence on the played games. Select checkpoints via a constrained/Pareto rule (style floor + maximum strength), keeping the 20 **test** starts untouched until final evaluation.
- **Expand and refresh self-play draws:** Introduce small controlled opening/root move diversity during self-play generation so fresh games can be generated across epochs, expanding each epoch's draw from 400 to 2,000–4,000+ positions while preserving the 45/50/5 (Phase 2) and 30/30/40 (Phase 3) phase ratios (plus optional 10–15% historical replay anchor to prevent forgetting).
- **Explicit depth flags:** Parameterize `play_depth`, `teacher_depth`, and `self_depth` across all Stage 4 scripts, enforcing `scoring_depth > play_depth`.
