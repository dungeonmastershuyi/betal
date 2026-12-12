# Stage 1 · Game Phase Split Standard (`betal-phase-v2-weighted`)

Standalone specification for partitioning any standard-chess game (historical or self-play) into **opening**, **middlegame**, and **endgame** positions. Implemented in [phase_rules.py](phase_rules.py) and executed by [split_phases.py](split_phases.py).

## 1. Position Indexing Convention

- A game of $T$ half-moves (plies) has $T + 1$ board boundaries indexed $t \in \{0, 1, \dots, T\}$.
- Boundary $0$ is the starting board; boundary $t$ is the board immediately after ply $t$.
- Phase membership is a function of the board sequence from boundary $0$ through $T$ and is **strictly monotonic**: once a game enters `middlegame` it cannot return to `opening`, and once it enters `endgame` it cannot return to `opening` or `middlegame` (even after pawn promotion).

## 2. Weighted Non-Pawn Material

For any board $b$, define the total non-pawn, non-king material phase weight (standard engine tapered-evaluation weights, maximum $24$ at the standard start):

$$P(b) = 4 \cdot \#\text{Queens}(b) + 2 \cdot \#\text{Rooks}(b) + 1 \cdot \bigl(\#\text{Bishops}(b) + \#\text{Knights}(b)\bigr)$$

Let $W_1(b)$ be the count of White pieces (including king and pawns) on rank 1, and $B_8(b)$ be the count of Black pieces on rank 8.

## 3. Transition Rules

Scan boards in chronological order $t = 0, 1, \dots, T$. At the first board satisfying a transition condition, record that boundary ply and trigger reason:

| Transition | Condition (evaluated in order) | Reason label |
|---|---|---|
| **Enter Endgame** (`endgame_ply`) | $P(b_t) \le 8$ | `material` |
| **Enter Endgame** (`endgame_ply`) | $\#\text{Queens}(b_t) = 0$ and $P(b_t) \le 12$ | `queenless_material` |
| **Enter Middlegame** (`middlegame_ply`, only if not yet in middlegame or endgame) | $P(b_t) \le 18$ | `material` |
| **Enter Middlegame** | $W_1(b_t) < 4$ | `white_back_rank` |
| **Enter Middlegame** | $B_8(b_t) < 4$ | `black_back_rank` |
| **Enter Middlegame** | $W_1(b_t) \le 4$ and $B_8(b_t) \le 4$ | `both_developed` |

### Phase Lookup

Given `(ply_count, middlegame_ply, endgame_ply)` for a boundary $t \in [0, T]$:

- `endgame` if `endgame_ply is not None` and $t \ge \text{endgame\_ply}$
- else `middlegame` if `middlegame_ply is not None` and $t \ge \text{middlegame\_ply}$
- else `opening`

### Edge Cases

- **Short games**: If a game ends before meeting middlegame or endgame conditions, the unreached boundary is `None` (empty cell in CSV).
- **Direct endgame starts**: A custom starting FEN that already satisfies an endgame rule gets `endgame_ply = 0` and `middlegame_ply = None`.
- **Direct opening → endgame jump**: If a single capture drops a game straight from opening into endgame, `endgame_ply = t` and `middlegame_ply = None`.
- **Heavy-piece vs. queenless contrast**: `2Q + 2R + 2B` ($P = 14$, queens on) stays `middlegame`, whereas a queenless `2R + 2B + 2N` vs. `2R + 2B` ($P = 12$, queens off) enters `endgame`.

## 4. Output CSV Schema

Produced by [split_phases.py](split_phases.py) alongside a checksum manifest JSON:

`rule_version,source,source_sha256,game_id,pgn_game,ply_count,middlegame_ply,middlegame_reason,endgame_ply,endgame_reason`
