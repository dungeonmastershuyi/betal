# Stage 3 · Per-Game MECE `ceta` Mapping Standard (`betal-ceta-m2-tv`)

Standalone specification for bridging whole-game Stage 2 ranker probabilities $p(g)$ to phase-weighted, per-side position style targets $s_W(i), s_B(i) \in [0, 1]$. Implemented in [ceta_mapping.py](ceta_mapping.py).

## 1. Probability Normalization (`Q_0.99` Quantile-Clipped Ratio)

Across 20,000 games, raw softmax probabilities $p(g)$ average $5 \times 10^{-5}$. To prevent scale collapse while preserving probability ratios across the catalogue (and preventing a single outlier spike from crushing the top tier):

$$\tilde{p}(g) = \min\!\left(1.0,\; \frac{p(g)}{Q_{0.99}(p)}\right) \in [0, 1]$$

## 2. Per-Game, Per-Side MECE Phase Distinctiveness (`M2`)

Using the exact 13-leaf counts $n_{g,c,\text{ph},\ell}$ from [../stage2/EVALUATOR_STANDARD.md](../stage2/EVALUATOR_STANDARD.md) (`mece-cache-20k.sqlite`) and catalogue-wide phase priors $\bar{r}_{\text{ph},\ell}$:

1. **Shrunk per-phase move distribution** (empirical-Bayes prior pseudo-count $m_{\text{ph}} = 6$ so short phases do not explode):
   $$\hat{r}_{g,c,\text{ph},\ell} = \frac{n_{g,c,\text{ph},\ell} + m_{\text{ph}}\,\bar{r}_{\text{ph},\ell}}{N_{g,c,\text{ph}} + m_{\text{ph}}}, \qquad \sum_{\ell=1}^{13} \hat{r}_{g,c,\text{ph},\ell} = 1$$

2. **Phase distinctiveness** via Total Variation distance from typical play in the same phase:
   $$D(g, c, \text{ph}) = \frac{1}{2} \sum_{\ell=1}^{13} \bigl|\hat{r}_{g,c,\text{ph},\ell} - \bar{r}_{\text{ph},\ell}\bigr| \in [0, 1]$$

3. **Phase multiplier** normalized per `(game g, side c)` with floor $\alpha = 0.25$:
   $$\text{ceta}(g, c, \text{ph}) = \alpha + (1 - \alpha) \cdot \frac{D(g, c, \text{ph})}{\max_{\text{ph}'} D(g, c, \text{ph}')} \in [0.25, 1.0]$$
   *(If $\max_{\text{ph}'} D(g, c, \text{ph}') = 0$, set $\text{ceta} = 1.0$.)*

## 3. Position Style Targets

For position occurrence $i$ in game $g$ with locked Stage 1 phase $\text{phase}(i)$:

$$s_W(i) = \tilde{p}(g) \cdot \text{ceta}(g, \text{white}, \text{phase}(i)), \qquad s_B(i) = \tilde{p}(g) \cdot \text{ceta}(g, \text{black}, \text{phase}(i))$$

Both $s_W(i)$ and $s_B(i)$ are guaranteed finite and bounded in $[0, 1]$, cleanly separating White and Black phase emphasis for parity-safe Stage 3 NNUE training (Gate 4A).
