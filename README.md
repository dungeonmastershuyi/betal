# Betal

Betal takes a natural-language description of a chess style from the user and trains a chess engine to play in that style, built on standard chess database foundations.

## Stage 1: Data Labeling and Grouping

Group position data into **openings**, **middlegames**, and **endgames**. Some games will end without ever reaching a middlegame or an endgame.

## Stage 2: Classification Training for Scoring Engines

A **scoring engine** supplies the position score that accounts for $\lambda$ of the NNUE training loss (the remaining $1 - \lambda$ is the game result in $\{0, 1\}$).

1. **Game-ranking transformer**
   - Train a transformer on the annotated 20k-game dataset to take natural language and output softmax probabilities over all 20k games.
   - Adjust the attention formulation for tight-budget training so it focuses on style buzzwords and player–color attribution rather than spending capacity parsing full sentences:
     - *"in this game white attacks aggressively while black is defending like a brick wall"* → focus on `white-aggressive`, `black-defense`, `black-defense-great defense`.
     - *"Tal plays white and is being aggressive in this game, but a comeback is made with the splendid rook sacrifice"* → recognize that the rook sacrifice belongs to Black.
2. **Chess-literature prefix block**
   - Prepend a block trained on chess literature to expand the transformer's ability to link buzzwords and players—for example, knowing that `"sacrifice"` usually indicates an aggressive game and `"Ding"` usually indicates positional play, even if Ding's games are unannotated or absent from the database.
3. **Style-evaluator feedback loop**
   - Choose a chess-style evaluator and use an **open-source LLM** to turn the evaluator's style-dimension buzzwords into sentences.
   - Feed the dimension buzzwords and generated sentences separately into the transformer to produce softmax scores for all games in the database.
   - Split the games into **3 tiers** (upper, mid, lower) based on their softmax scores.
   - Randomly sample **100 games** at a time—**85** from the upper tier, **10** from the mid tier, and **5** from the lower tier—run them through the evaluator, attach that evaluation to all 100 games, and remove them from the pool while keeping the tier thresholds fixed.
   - Repeat without replacement until every game has an evaluation, then train the transformer again on this evaluation–game data.

*(Preparation stage complete.)*

## Stage 3: Crazy Teacher Training (After User Input)

The user enters their style preference (short, direct sentences are recommended so as not to overload the transformer), and the transformer outputs softmax scores for every game in the database.

- Following standard NNUE practice, deconstruct every game into positions and mix positions across games rather than training sequentially game by game.
- Each position initially inherits the softmax score of the game it came from.
- Apply a **hyperparameter mapping** (supplied based on the evaluator) from `(game's evaluator dimension, position's opening/middlegame/endgame phase)` to a coefficient `ceta`, and multiply `ceta` by the game's softmax score to get the position's **real score**.
- Train the **crazy teacher** NNUE with a loss weighted **0.6 real score + 0.4 game final result**. It is "crazy" because it prioritizes chasing the style score over winning.
- Refine the 0.6 style term by running the same prompt through the transformer multiple times to obtain additional sets of softmax scores.

## Stage 4: Actual NNUE Training

> **Note on minimax score:** Minimax search yields both a *decision* (which move to play) and a *score* for the current position (the maximum value across its branches). The stages below use this current-position **minimax score** as a training target.

### Phase 1

Initialize the student NNUE (referred to below simply as the NNUE) and train it on the database positions using the crazy teacher as the scoring engine:

- **Loss target:** `1/3` crazy teacher score + `2/3` final game result $\{0, 1\}$.
- **Schedule:** 20 epochs, saving checkpoints between epochs.

### Phase 2

Run self-play with the Phase 1 NNUE to build a Phase 2 database across **4 game types**:

- **Unrestricted**
- **Openings:** (a) open games (Italian, Ruy Lopez, Scotch); (b) Sicilian Defense variations; (c) French and Caro-Kann; (d) Queen's Gambit structures; (e) Indian defenses; (f) English and Réti
- **Middlegames:** (a) open-file exploitation (open/half-open files, rook activity, doubling rooks, 7th-rank penetration); (b) closed-center flank attacks (pawn storms, maneuvering, choosing the right wing); (c) isolated queen's pawn (IQP: dynamic piece activity vs. structural weakness); (d) minority attacks (creating weaknesses against a larger pawn chain); (e) outposts and weak squares (strong knights, weak-square complexes, positional domination); (f) opposite-side castling attacks (competing attacks, attacking tempo, king safety); (g) pawn breaks (opening a blocked position); (h) good vs. bad minor pieces (bishop/knight quality and exchanges); (i) space advantage (restriction and maneuvering); (j) initiative and sacrifices (dynamic compensation vs. material)
- **Endgames:** (a) king and pawn endings; (b) rook and pawn endings; (c) bishop and knight endings; (d) queen and mixed-piece endings

Tag each completed game with its source type and result (e.g., `"game 3307; opening; Italian; lost"`), deconstruct it into positions, and split positions into opening / middlegame / endgame using Stage 1 logic (more deterministic for themed starts, identical rules for unrestricted games).

- **Per-epoch draw:** Fresh random sample of **45% openings, 50% middlegames, 5% endgames**.
- **Loss target:** `0.5` crazy teacher minimax score + `0.5` final game result $\{0, 1\}$, trained for reasonably many epochs.
- **Search depth rule:** The self-play NNUE uses alpha–beta minimax at a shallower depth (e.g., depth 4), while the scoring crazy teacher searches deeper (e.g., depth 8).

### Phase 3

Run self-play with the Phase 2 NNUE on the same 4 starting types and deconstruct/split games the same way, adjusting both the sampling proportions and the scoring target:

- **Per-epoch draw:** **30% openings, 30% middlegames, 40% endgames**.
- **Loss target:** Add the NNUE itself as a second scoring engine (refreshed to the latest trained NNUE between epochs):
  - Hold the crazy teacher minimax score at **10%**.
  - Start at **40% same-NNUE minimax score + 50% final result**, and gradually shift to **45% same-NNUE minimax score + 45% final result**.
- **Search depth rule:** As in Phase 2, both scoring engines (crazy teacher and scoring NNUE) always search deeper than the trained playing NNUE.

At the end of Phase 3, we have the final Betal model.
