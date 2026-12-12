# Stage 4 · Dual-Head Student Distillation & Self-Play Protocol (`betal-stage4-dual-v1`)

Implements Gate 4B from [../guideline.md](../guideline.md) on top of the parity-safe `DualHeadHalfKP-v1` architecture ([../stage3/STAGE3_ARCHITECTURE.md](../stage3/STAGE3_ARCHITECTURE.md)).

## 1. Decoupled Dual-Head Targets Across All Three Phases

Every PV minimax search returns `(value_root, u_white, u_black)` at zero extra search cost ([../stage3/dual_search.py](../stage3/dual_search.py)). Converting `value_root in [-1, 1]` to probability `v_prob = (value_root + 1) / 2` keeps the Value Head strictly zero-sum and the Style Head unsigned across all three phases:

| Phase | Source Pool | Phase Mix (Stage 1 rules) | Value Head Target (zero-sum) | Style Head Target `(u_stm, u_opp)` |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | Historical games (`../data/positions/`) | Empirical cohort distribution | `(1/3) * teacher_v + (2/3) * outcome` | `(1/2) * teacher_u + (1/2) * m2_ceta_style` |
| **Phase 2** | Refreshed self-play (`play=2`, `teacher=3`) + 15% Phase 1 anchor | `45%` open / `50%` mid / `5%` end | `0.50 * teacher_v + 0.50 * selfplay_outcome` | `teacher_u` |
| **Phase 3** | Refreshed self-play (`play=2`, `teacher=3`, `self=3`) + 15% Phase 1 anchor | `30%` open / `30%` mid / `40%` end | `0.10 * teacher_v + w_self * self_v + w_out * outcome` (ramps `0.40/0.50 -> 0.45/0.45`) | `0.55 * teacher_u + 0.45 * self_u` |

## 2. Self-Play Refresh & Replay Anchor

- Uses the 81 `selfplay` starts from `../data/derived/stage4-starts-v1/starts.jsonl`.
- Controlled early-ply diversity: during the first 4 plies of each self-play game, samples uniformly among top-3 moves within `0.15` of the best root score, then plays deterministically at `play_depth`.
- All played games are phase-classified strictly by locked Stage 1 [../stage1/phase_rules.py](../stage1/phase_rules.py) (`betal-phase-v2-weighted`).
- Refreshes self-play every 2 epochs (`2,400` self-play positions/round + `15%` Phase 1 historical replay anchor) across 4 rounds (Phase 2, 8 epochs) and 5 rounds (Phase 3, 10 epochs).

## 3. Validation-Gameplay + MECE Style Selection

- Replaces Phase 1 historical validation BCE for Phase 2 and Phase 3 selection.
- Evaluates every round checkpoint via 40 paired color-reversed games on the **20 held-out validation starts** against the Phase 1 baseline, measuring match win-rate and direct Stage 2 MECE move-tree adherence ([../stage2/move_tree.py](../stage2/move_tree.py)) on the prompt's target axes.
- The **20 test starts** remain untouched until final evaluation ([eval_matches.py](eval_matches.py)).

## 4. Modules

- [label_phase1.py](label_phase1.py): parallel depth-`k` Crazy Teacher historical PV labeling (supports full 20k or deterministic stratified `--max-games`).
- [train_phase1.py](train_phase1.py): fresh Student initialization and Phase 1 Dual-Head training.
- [eval_matches.py](eval_matches.py): parallel color-reversed match runner, Stage 2 MECE style audit, and Stockfish 19 move-quality check.
- [train_selfplay.py](train_selfplay.py): Phase 2 & Phase 3 refreshed self-play, deeper PV grading, replay-anchored training, and validation-gameplay selection.
- [bot.py](bot.py): standalone Dual-Head Betal player adapter.
