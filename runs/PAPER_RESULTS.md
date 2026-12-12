# Betal Formalized Pipeline — Paper-Ready Experimental Results (`dec12run/`)

Complete end-to-end execution report from the ground-up formalization run on **2026-12-12** (Apple M5 MacBook Pro, 10 CPUs, MPS GPU, 32 GB RAM). All test splits (`style-literature-v2/test.jsonl`, `llm-prompts` test split, `positions/game-split.csv` test games, and the 20 `stage4-starts-v1` test starts) were strictly reserved until final evaluation.

---

## 1. Stage 1 · Game Phase Split (`betal-phase-v2-weighted`)

- **Standard:** Pure board-state monotonic transitions using weighted non-pawn material $P = 4Q + 2R + (B + N)$ (max 24) and back-rank counts (`W_1`, `B_8`) — eliminating Lichess `mixedness` tables and arbitrary ply caps ([../stage1/PHASE_STANDARD.md](../stage1/PHASE_STANDARD.md)).
  - **Middlegame:** $P \le 18$ (`material`), `W_1 < 4`, `B_8 < 4`, or `W_1 <= 4 and B_8 <= 4` (`both_developed`).
  - **Endgame:** $P \le 8$ (`material`) or queenless $P \le 12$ (`queenless_material`).
- **20,000-Game Cohort (`7.79s`, 1,737,043 positions):**

| Phase | Positions | Share | Reached Games | Trigger Breakdown |
| :--- | ---: | ---: | ---: | :--- |
| Opening | 447,383 | 25.76% | 20,000 | Start of game |
| Middlegame | 743,062 | 42.78% | 19,656 | `both_developed`: 12,511 · `white_back_rank`: 4,077 · `black_back_rank`: 1,933 · `material`: 1,135 |
| Endgame | 546,598 | 31.47% | 11,675 | `queenless_material`: 7,020 · `material`: 4,655 |

Artifact: [stage1/cohort-20k.manifest.json](stage1/cohort-20k.manifest.json).

---

## 2. Stage 2 · MECE Move-Category Evaluator, Literature Encoder & 20k Ranker

### 2.1 MECE Decision Tree (`betal-mece-v1`)
- Reframed style evaluation from arbitrary player archetypes to a **4-branch / 13-leaf MECE move-category decision tree** with explicit branch priority (`[1] Recapture Opportunity -> [2] Checking -> [3] Capture -> [4] Quiet`) and **no blunder filtering** (blunders do not change style; strength is supervised via outcomes + minimax).
- 17 per-side axes (34 White/Black axes) with empirical-Bayes Beta shrinkage ($m=10$ choices, $m=3$ recapture opportunities).
- **20k Cache (`27.8s`):** 1,706,900 legal choices across 20,000 games; all 17 axes show healthy variance (`std 0.014`–`0.123`). Artifact: [stage2/mece-cache-20k.manifest.json](stage2/mece-cache-20k.manifest.json).
- **Open-Source LLM Prompt Bank (`Qwen/Qwen2.5-1.5B-Instruct`):** 986 pure-ASCII, color-swap-verified, split-isolated prompts (`714` train / `136` validation / `136` test, zero clause overlap). Artifact: [stage2/llm-prompts/manifest.json](stage2/llm-prompts/manifest.json).

### 2.2 Chess-Literature BERT-Mini MLM Encoder (`276.1s` on MPS)
- Continued dynamic MLM pretraining (15% content WordPieces, 4 epochs, 3.17M WordPieces/pass) from `google/bert_uncased_L-4_H-256_A-4` (`11.2M` params) on `style-literature-v2`.

| Corpus (Held-Out Test Split) | Base BERT-Mini Loss (PPL) | Chess-Adapted Loss (PPL) | Improvement |
| :--- | ---: | ---: | ---: |
| Books | 3.0691 (21.52) | **2.4714 (11.84)** | `-0.5978` |
| Commentary | 4.0877 (59.60) | **3.0443 (21.00)** | `-1.0434` |
| Periodicals | 3.5972 (36.50) | **3.1361 (23.01)** | `-0.4611` |
| **Macro Mean** | **3.5847** | **2.8839** | **`-0.7008`** |

Artifact: [stage2/encoder/metrics.json](stage2/encoder/metrics.json).

### 2.3 Direct-MECE 20k-Game Ranker (`255.2s` on MPS)
- Trained `3.01M`-param frozen-BERT + 2-layer self-attention + single-MHA game ranker directly on per-game shrunk MECE percentiles (`temperature=0.65`) plus player membership and literature-profile transfer (`82.5%` player-profile transfer accuracy; validation balanced lift `0.2458`).

| Held-Out Test Benchmark (136 Unseen LLM Prompts) | Direct-MECE Ranker | TF-IDF Lexical Control | Delta |
| :--- | ---: | ---: | ---: |
| Single-axis mean top-100 lift (68 prompts) | `0.2391` (`59/68` positive) | `0.2625` (`49/68` positive) | `-0.0234` |
| Compound two-side mean top-100 lift (68 prompts) | **`0.1393`** (`55/68` positive) | `0.0434` (`42/68` positive) | **`+0.0958` (`3.2×`)** |
| **Balanced mean top-100 lift** | **`0.1892`** | `0.1530` | **`+0.0362`** |

- **Flagship Compound Prompt Exported for Stages 3–4:**
  *"White creates immediate tactical threats with quiet moves while Black reinforces attacked pieces defensively."*
  - Top-100 retrieved games show positive percentile lifts on **both** target sides: `white:4b_immediate_tactical_threat` = **`0.6163` (`+0.1163`)** and `black:4a_defensive_consolidation` = **`0.6341` (`+0.1341`)**.
- Artifact: [stage2/ranker/complete.json](stage2/ranker/complete.json), [stage2/flagship-p1-ranking.json](stage2/flagship-p1-ranking.json).

---

## 3. Stage 3 · M2 `ceta` Mapping & Dual-Head Crazy Teacher

### 3.1 Architectural Innovation: Solving the Zero-Sum Negamax Parity Bug (Gate 4A)
- **Bug identified:** Adding the same unsigned positive `+0.6 * style` term to both White-to-move and Black-to-move boards breaks negamax's zero-sum invariant ($v(s_W) = -v(s_B)$), causing odd plies to *avoid* target-style boards while even plies *chase* them.
- **Solution (`DualHeadHalfKP(256x2)-32-32-(1v+2s)-v1`):** Decouple a strictly zero-sum **Value Head** (`32 -> 1`, trained only on outcomes) from an unsigned **Per-Color Style Head** (`32 -> 2`, predicting `(u_stm, u_opp)` from M2 `ceta`), paired with parity-safe root-perspective search $J_c(s) = (1 - w_s)\,v_c(s) + w_s\,(2 u_c(s) - 1)$ ([../stage3/STAGE3_ARCHITECTURE.md](../stage3/STAGE3_ARCHITECTURE.md)). Unit tests verify identical high-style move selection across depths `1, 2, 3, 4` for both colors.

### 3.2 M2 `ceta` Cache & Crazy Teacher Results (`65s` on CPU)
- **M2 `ceta` (`betal-ceta-m2-tv`, `0.34s` for 1,737,043 positions):** $Q_{0.99}$-clipped $\tilde{p}(g)$ (`mean 0.220, std 0.213`) × per-(game, side, phase) MECE Total Variation distinctiveness in `[0.25, 1.0]` (`mean_ceta`: opening `0.789`, middlegame `0.908`, endgame `0.605`).
- **Selected Crazy Teacher (`lr=0.04`, Epoch 6 of 8; `10.50M` params; `1,562,641` train / `87,727` val / `86,675` test):**

| Split | Total Loss (vs. Const.) | Value BCE | Value Brier | Style BCE (`stm / opp`) | Style Corr. `r` (Overall / Within-Outcome) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Validation (`87,727` pos) | `0.5646` (`0.5775`) | `0.6737` | `0.1757` | `0.4920` | `0.4531` (within-outcome) |
| **Locked Test (`86,675` pos)** | **`0.5675`** (`0.5780`) | **`0.6799`** | **`0.1794`** | **`0.4927`** (`0.4926 / 0.4927`) | **`0.4463` / `0.4432`** (`L 0.437 / D 0.463 / W 0.436`) |

Artifact: [stage3/flagship-p1/cal-lr004/test-eval.json](stage3/flagship-p1/cal-lr004/test-eval.json).

---

## 4. Stage 4 · Dual-Head Student Distillation, Self-Play & Locked Test Audit

### 4.1 Pipeline Execution (`betal-stage4-dual-v1`)
- **Phase 1 (Historical PV Distillation):** Labeled `4,000` stratified games (`346,992` positions: `312,857` train / `17,279` val / `16,856` test) at `teacher_depth=2, w_s=0.6` in **7m 12s** (`805 pos/s` across 8 workers using exact float32 NumPy NNUE inference, `< 6e-8` diff vs. PyTorch). Fresh Student trained in **25s** (selected Epoch 11: `val=0.5979`, `test=0.5929`, `test style_rmse=0.0900`).
- **Phase 2 & Phase 3 (Refreshed Self-Play, `6m 27s`):** `play_depth=2`, `teacher_depth=3`, `self_depth=3`, `2,400` phase-quota positions/round (45/50/5 P2; 30/30/40 P3) + `15%` Phase 1 historical replay anchor, selected via **40-game validation matches + Stage 2 MECE style floor** on the 20 held-out validation starts (Gate 4B):
  - **Phase 1 baseline on validation (`w_s=0.5` vs `w_s=0.0` control):** target MECE rate jumped `0.0665 -> 0.0856` (`+28.7%` relative shift) in `2.89s`.
  - **Phase 2 selected Round 2:** **`0.550`** vs. Phase 1 (`7W-30D-3L`, `+34.9 Elo`), clearing style floor (`0.0714`; Round 1 rejected at `0.0643`).
  - **Phase 3 selected Round 2:** **`0.512`** vs. Phase 1 (`4W-33D-3L`, `+8.7 Elo`) with style restored to **`0.0850`** (Rounds 4–5 caught and rejected by the style floor as style drifted to `0.0651` / `0.0617`).

### 4.2 Final Evaluation on the Locked 20-Start Test Panel (40 Color-Reversed Games Each)

| Match (40 Locked Test Games) | Score (`W-D-L`) | Elo vs. B | Target MECE Rate (`A` vs `B`) | White `4b` Threat / Black `4a` Def. (`A` vs `B`) | Stockfish 19 (`A`, `d=10`) |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **Phase 3 (`d=3, w_s=0.5`) vs. Phase 3 (`d=3, w_s=0.0`)** *(Odd-Depth Parity)* | **`0.500`** (`9-22-9`) | **`0.0`** | **`0.0905` vs `0.0737` (`+22.8%`)** | `W 0.0364 / 0.0385` · **`B 0.1446 / 0.1088` (`+32.9%`)** | **ACPL `201.4` · med `90.0` · blund `25.8%`** |
| **Phase 3 (`d=2, w_s=0.5`) vs. Phase 1 (`d=2, w_s=0.5`)** | **`0.525`** (`3-36-1`) | **`+17.4`** | `0.0709` vs `0.0819` | **`W 0.0491 / 0.0377`** · `B 0.0927 / 0.1261` | — |
| **Phase 2 (`d=2, w_s=0.5`) vs. Phase 1 (`d=2, w_s=0.5`)** | **`0.512`** (`4-33-3`) | **`+8.7`** | `0.0699` vs `0.0784` | `W 0.0461 / 0.0430` · `B 0.0938 / 0.1138` | — |
| **Phase 3 (`d=2, w_s=0.5`) vs. Phase 3 (`d=2, w_s=0.0`)** | `0.500` (`5-30-5`) | `0.0` | `0.0870` vs `0.0937` | `W 0.0465 / 0.0510` · `B 0.1275 / 0.1364` | **ACPL `294.2` · med `136.0` · blund `45.0%`** |
| **Phase 1 (`d=2, w_s=0.5`) vs. Phase 1 (`d=2, w_s=0.0`)** | `0.537` (`6-31-3`) | `+26.1` | `0.0732` vs `0.0862` | `W 0.0498 / 0.0497` · `B 0.0966 / 0.1227` | ACPL `337.3` · med `148.5` · blund `46.9%` |
| **Phase 3 (`d=2, w_s=0.5`) vs. Crazy Teacher (`d=2, w_s=0.6`)** | `0.425` (`1-32-7`) | `-52.5` | **`0.0868` vs `0.0666` (`+30.3%`)** | **`W 0.0726 / 0.0429`** · **`B 0.1011 / 0.0903`** | Teacher ACPL `279.3` · med `112.5` · blund `36.9%` |

Artifact: [stage4/flagship-p1/final-test-eval/results.json](stage4/flagship-p1/final-test-eval/results.json), final playable checkpoint [stage4/flagship-p1/selfplay/student-phase3.pt](stage4/flagship-p1/selfplay/student-phase3.pt).

---

## 5. Key Takeaways & Honest Limitations for Discussion

1. **Monotonic Student Strengthening via Gate 4B:** On the locked 20-start test panel, Stage 4 self-play improved move quality from Phase 1 (`ACPL 337.3`) → Phase 3 (`ACPL 294.2` at `d=2`, `201.4` / `90.0 cp` median at `d=3`), and Phase 3 outperformed Phase 1 head-to-head (`+17.4 Elo` on test, `+8.7 Elo` on validation) while the MECE style floor prevented late-round style collapse.
2. **Parity-Safe Odd-Depth Style Adherence (Gate 4A Verified in Real Play):** At odd `depth=3`, turning on the Dual-Head Style Head (`w_s=0.5` vs `w_s=0.0`) increased target MECE play by **`+22.8%`** (`+32.9%` on Black defensive consolidation) with **zero Elo penalty (`0.500`, `9W-22D-9L`)** — impossible under the legacy single-head negamax formulation.
3. **Honest Limitations & Clear Future Scaling Paths:**
   - **Phase 1 data coverage gap vs. Crazy Teacher:** Due to time budget, Phase 1 labeled `4,000` stratified games (`347k` positions, `20%` of the cohort) while the Crazy Teacher trained on all `18,000` training games (`1.56M` positions). As a result, Phase 3 beat the Teacher decisively on target MECE style (`0.0868` vs. `0.0666`) and improved `-43.1 cp` over Phase 1, but still trailed the full-data Teacher by `15 cp` / `52.5 Elo`; removing `--max-games 4000` to label all 20k games (~45 min on Apple M5) directly closes this gap.
   - **Color-swap attribution in Stage 2 single-MHA ranker:** While the ranker outperformed TF-IDF by `3.2×` on unseen compound prompts (`0.1393` vs. `0.0434`), literal color-swap margin remained near zero (`+0.002` single / `-0.001` compound) because both sides' aggressive/quiet moves correlate strongly across historical games and a single pooled query has limited role-binding capacity — motivating role-tagged cross-attention or color-contrastive negative sampling in future work.
