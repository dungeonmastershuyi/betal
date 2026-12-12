# Betal Formalization Diary (`dec12run/`)

Rule: keep notes for every stage strictly under 25 lines; summarize when exceeding. Plain path links only.

## Setup (2026-12-12)

- Created isolated `dec12run/` workspace with thin [AGENTS.md](AGENTS.md) and tidied [guideline.md](guideline.md).
- Kept parent workspace files untouched; all upstream datasets under `../data/` remain read-only.

## Stage 1 · Game Phase Split (`betal-phase-v2-weighted`)

- **Decision (Locked):** Option A — pure board-state, monotonic rules using weighted non-pawn material `P = 4Q + 2R + (B + N)` (max 24) and back-rank development, removing opaque `mixedness` weights and arbitrary ply caps.
- **Rules:** Endgame at `P <= 8` (`material`) or queenless `P <= 12` (`queenless_material`); middlegame at `P <= 18` (`material`), either back rank `< 4`, or both back ranks `<= 4` (`both_developed`).
- **Artifacts:** [stage1/PHASE_STANDARD.md](stage1/PHASE_STANDARD.md), [stage1/phase_rules.py](stage1/phase_rules.py), [stage1/split_phases.py](stage1/split_phases.py), [tests/test_stage1_phases.py](tests/test_stage1_phases.py).
- **Verification:** 9/9 unit tests pass (`0.003s`), including `2Q+2R+2B` non-endgame, queenless `P=12` endgame, and promotion monotonicity.
- **20k Cohort Run (`7.79s`):** Labeled 20,000 games / 1,737,043 positions into [runs/stage1/cohort-20k.csv](runs/stage1/cohort-20k.csv) + [runs/stage1/cohort-20k.manifest.json](runs/stage1/cohort-20k.manifest.json).
- **Measured shares:** `25.76%` opening (447,383), `42.78%` middlegame (743,062), `31.47%` endgame (546,598); 19,656 reached middlegame, 11,675 reached endgame (7,020 queenless, 4,655 material).

## Stage 2 · Move-Category Decision Tree & Evaluator

- **Paradigm shift:** Categorize observable move behaviors via a MECE decision tree rather than inventing fixed player archetypes; no blunder filtering (blunders do not change style; strength belongs to outcome + minimax).
- **Why the MECE tree works well:**
  1. *Clean probability partition*: every choice lands in one exact leaf so leaf shares sum to 100% and parent branches equal child sums, with unambiguous denominators.
  2. *Multi-resolution natural language*: broad style prompts map to parent branches (`quiet`, `checking`, `capture`) while specific phrases map to exact leaves (`active_neglect_recapture`, `tactical_buildup_plan`, `defensive_consolidation`).
  3. *Simplifies Stage 3 & auditing*: every game/phase has an exact move-category distribution rather than a forced single player type, and Stage 4 bots can be audited directly by leaf shifts.
- **Locked (2026-12-12):** 4-branch / 13-leaf MECE tree (`betal-mece-v1`) + direct per-game shrunk MECE targets (34 White/Black axes, `m=10` choices / `m=3` recapture) + `Qwen/Qwen2.5-1.5B-Instruct` prompt bank.
- **Artifacts:** [stage2/EVALUATOR_STANDARD.md](stage2/EVALUATOR_STANDARD.md), [stage2/move_tree.py](stage2/move_tree.py), [stage2/build_mece_cache.py](stage2/build_mece_cache.py), [stage2/build_llm_prompts.py](stage2/build_llm_prompts.py), [stage2/train_ranker_mece.py](stage2/train_ranker_mece.py).
- **20k Cache (`27.8s`):** 1,706,900 choices cached in [runs/stage2/mece-cache-20k.sqlite](runs/stage2/mece-cache-20k.sqlite) ([manifest](runs/stage2/mece-cache-20k.manifest.json)); all 17 axes show healthy variance (`std 0.014`–`0.123`).
- **LLM Prompt Bank:** 986 pure-ASCII, color-swap-verified prompts (`714` train / `136` val / `136` test, zero clause overlap) in [runs/stage2/llm-prompts/manifest.json](runs/stage2/llm-prompts/manifest.json); 22/22 unit tests pass.
- **Full Training Run (MPS):** BERT-Mini MLM (`276s`) dropped held-out test macro loss `3.5847 -> 2.8839` ([metrics](runs/stage2/encoder/metrics.json)); Direct-MECE Ranker (`255s`, `82.5%` player transfer) achieved held-out test balanced lift `0.1892` vs. TF-IDF `0.1530` (`0.1393` vs. `0.0434` on unseen compound prompts, `3.2×`; [complete](runs/stage2/ranker/complete.json)). Flagship compound prompt top-100 lifted White `4b` threat `+0.116` and Black `4a` consolidation `+0.134`.

## Stage 3 · `ceta` Mapping & Crazy Teacher

- **Gate 3 Locked (Option M2, `betal-ceta-m2-tv`):** Quantile-clipped game score `min(1, p(g) / Q_0.99(p))` × smooth per-(game, side, phase) MECE Total Variation distinctiveness normalized into `[0.25, 1.0]` (`m=6` phase shrinkage), with no hand-picked 39-entry table.
- **Gate 3 Artifacts & Verification (`0.138s`):** [stage3/CETA_STANDARD.md](stage3/CETA_STANDARD.md), [stage3/ceta_mapping.py](stage3/ceta_mapping.py), [tests/test_stage3_ceta.py](tests/test_stage3_ceta.py); peak `ceta = 1.0` falls in opening `20.8%`, middlegame `56.6%`, endgame `22.6%` (`mean_ceta`: `0.789` / `0.909` / `0.605`), producing per-side `s_W(i), s_B(i) in [0, 1]`.
- **Gate 4A Problem Identified (Zero-Sum Negamax Parity Bug):** Auditing `../code/stage3_data.py` against `../code/search.py` revealed that adding the same unsigned positive `+0.6 * style` term to both White-to-move (`s_W`) and Black-to-move (`s_B`) boards breaks negamax's zero-sum invariant (`v(s_W) = -v(s_B)`). Because negamax negates scores each ply (`score = -reply`), odd plies (evaluating `s_B` after White's move) maximize `-v(s_B)` and actively *avoid* target-style boards, while even plies maximize `+v(s_W)` and *chase* them—causing odd and even depths to cancel out.
- **Gate 4A Locked (Option 1 — Dual-Head NNUE `DualHeadHalfKP-v1`):** Keep the shared HalfKP backbone (`256x2-32-32`), decoupling a strictly zero-sum **Value Head** (`32 -> 1`, trained only on outcomes) from a **Per-Color Style Head** (`32 -> 2`, trained on unsigned `(s_stm, s_opp)` from M2 `ceta`), with loss `0.4 * BCE(v) + 0.6 * 0.5 * (BCE(u_stm) + BCE(u_opp))`.
- **How Root-Perspective Search Cleanly Solves It:** At every leaf, alpha–beta orients zero-sum value to the root player (`±v_stm`) while always reading the root player's unsigned style `u_root` without ply sign flips, forming `J_root = (1 - w_s)*v_root + w_s*(2*u_root - 1)`. Odd and even depths now agree identically, mate overrides style, one checkpoint handles both sides of compound prompts, and PV backup carries `(value_root, u_white, u_black)` up the tree for Stage 4 at zero extra search cost.
- **Gate 4A Artifacts & Verification:** [stage3/STAGE3_ARCHITECTURE.md](stage3/STAGE3_ARCHITECTURE.md), [stage3/dual_nnue.py](stage3/dual_nnue.py), [stage3/dual_search.py](stage3/dual_search.py), [stage3/prepare_stage3_cache.py](stage3/prepare_stage3_cache.py), [stage3/train_crazy_teacher.py](stage3/train_crazy_teacher.py), [tests/test_stage3_dual_teacher.py](tests/test_stage3_dual_teacher.py); exact NumPy evaluator matches PyTorch `< 6e-8` at `2×` speed.
- **Full Training Run (`65s`, `lr=0.04`, Epoch 6):** On locked test (`86,675` pos): `total_loss=0.5675` (const `0.5780`), `value_brier=0.1794`, `style_bce=0.4927` (`stm 0.4926 / opp 0.4927`), and per-game style correlation `r=0.4463` overall / `r=0.4432` within-outcome (`L 0.437 / D 0.463 / W 0.436`; [test-eval](runs/stage3/flagship-p1/cal-lr004/test-eval.json)).

## Stage 4 · Dual-Head Student Distillation, Self-Play & Final Audit

- **Gate 4B Locked (`betal-stage4-dual-v1`):** Decoupled PV distillation (`play=2, teacher=3, self=3`), refreshed self-play with 4-ply controlled diversity (`2,400 pos/round` in exact 45/50/5 and 30/30/40 Stage 1 phase quotas + `15%` Phase 1 replay anchor), and 40-game validation-gameplay + Stage 2 MECE style-floor selection on the 20 validation starts.
- **Artifacts:** [stage4/STAGE4_PROTOCOL.md](stage4/STAGE4_PROTOCOL.md), [stage4/label_phase1.py](stage4/label_phase1.py), [stage4/train_phase1.py](stage4/train_phase1.py), [stage4/eval_matches.py](stage4/eval_matches.py), [stage4/train_selfplay.py](stage4/train_selfplay.py), [stage4/run_final_audit.py](stage4/run_final_audit.py), [stage4/bot.py](stage4/bot.py), [tests/test_stage4_pipeline.py](tests/test_stage4_pipeline.py) (32/32 tests pass).
- **Phase 1 (`7m 12s` label + `25s` train):** Labeled `4,000` stratified games (`346,992` pos at `805 pos/s` across 8 workers); selected Epoch 11 (`val=0.5979`, `test=0.5929`, `style_rmse=0.0900`). Validation baseline (`w_s=0.5` vs `0.0`) shifted target MECE rate `0.0665 -> 0.0856` (`+28.7%`).
- **Phases 2 & 3 (`6m 27s`):** Phase 2 selected Round 2 (`0.550` vs. P1 / `+34.9 Elo`, style `0.0714`); Phase 3 selected Round 2 (`0.512` vs. P1, style restored to `0.0850`) while the Gate 4B style floor rejected late-round style drift in Rounds 4–5.
- **Locked 20-Start Test Audit (`40.8s`, 7×40 games + Stockfish 19):**
  - Strength progressed Phase 1 (`ACPL 337.3`) → Phase 3 `d=2` (`ACPL 294.2`, `+17.4 Elo` vs. P1) → Phase 3 `d=3` (`ACPL 201.4`, med `90.0 cp`, blunders `25.8%`).
  - Odd-depth (`d=3`) styled vs. value-only control proved Gate 4A in real play: **`0.500`** (`9W-22D-9L`, 0 Elo penalty) with **`+22.8%`** target MECE lift (`+32.9%` on Black defensive consolidation).
  - Full paper tables & honest limitations (4k vs. 20k Phase 1 coverage vs. Teacher, single-MHA color-swap margin) recorded in [runs/PAPER_RESULTS.md](runs/PAPER_RESULTS.md).
