#counter(heading).update(0)
#set heading(numbering: "A.1")

= Technical Appendix

== Secant Allocation Across Clipped Integer Layers

For two opponent-piece placements $y_1, y_2$ sharing candidate white move destinations $(i, j)$, let $d_r^l$ denote the activation vector difference between destinations $i$ and $j$ after stage $l$ on row $r in \{1, 2\}$, starting from the matched raw feature-sum difference $d_1^0 = d_2^0$. At each quantized layer, define the per-coordinate secant slope as the change in clipped output divided by the change in preactivation (taking zero when the two preactivations coincide), and let $J_r^l$ be the layer weight matrix left-multiplied by this diagonal secant matrix (with identity weights at the feature transformer). Then $d_r^l = J_r^l d_r^(l-1)$ holds exactly across every rounding and `[0, 127]` clipping boundary.

Setting $A^l = (J_1^l + J_2^l) slash 2$ and $g^l = ((J_1^l - A^l) d_1^(l-1) - (J_2^l - A^l) d_2^(l-1)) slash 2$, the half-difference $q^l = (d_1^l - d_2^l) slash 2$ satisfies $q^l = A^l q^(l-1) + g^l$ with $q^0 = 0$. The positional score half-difference before final division by `16` therefore decomposes exactly as
$ w^top (A^3 A^2 g^1 + A^3 g^2 + g^3) / 16, $
where $w$ is the final positional output vector, isolating contributions from the feature transformer ($g^1$), `H1` ($g^2$), and `H2` ($g^3$). Because the direct `PSQT` term cancels identically across $y_1$ and $y_2$, any remaining discrepancy in the integer score contrast arises solely from final division rounding.

== Sampling, Matching, and Resampling Protocols

*Synthetic and game sampling.* For `4–6` piece synthetic promotion comparisons, we place distinct kings, a defending knight, bishop, rook, or queen, a penultimate-rank black pawn, and `0–2` white pawns on ranks 2–6 (or requiring at least one seventh-rank pawn in the stress stratum), then sample two quiet moves by the defending piece prior to consulting Syzygy WDL (`139,960` retained comparisons, `48,696` strict). Capture-free five-piece defended fork (`KRPvKN`, `KQPvKN`, `n = 2,554`, of which `2,033` have `x_def` favorable to White) and skewer (`KBPvKR`, `KRPvKR`, `n = 2,032`, of which `1,461` have `x_def` favorable to White) pairs require both candidate children to have zero legal Black capture replies and are collected on held-out king orbits prior to WDL probing. Game comparisons scan `4,861,993` Jan–Jun 2014 and `6,716,411` Jul–Dec 2014 rated Lichess records [11] via uniform reservoir sampling per game, deduplicated under horizontal reflection and excluding discovery/validation pairs.

*Nearest-neighbor matching and logit replay.* On four-piece clear/off-line comparisons, we match each Lichess game pair to up to three synthetic pairs with replacement, fixing defender type, oriented pawn file, capture side, and lower WDL sign. Candidate matches minimize $2 d_W + 2 d_B + d_D + 4 abs(m_s - m_g) slash c$, where $d_W, d_B, d_D$ are Manhattan distances for the two kings and off-line destination (primary calipers `4, 4, 5`) and $c = max(24, 0.25 abs(m_g))$ bounds the native signed-margin difference $abs(m_s - m_g) <= c$ with matching sign. Tighter (`3, 3, 4`, $c = max(16, 0.15 abs(m_g))$, `n = 42` / `49`) and wider (`6, 6, 7`, $c = max(48, 0.40 abs(m_g))$, `n = 115` / `162`) calipers yield differences of `+27.78` / `+15.48` pp and `+9.31` / `+10.55` pp, respectively. Two-way uncertainty estimates draw `2,000` exponential multiplier weights independently by game and synthetic king orbit. For a margin $m$ and one-sided patch shifts $d = (d_H, d_L)$, letting $F(m, d) = (C(m + d_H) + C(m + d_L)) slash 2 - C(m)$ defines symmetric margin ($M = (F_(s s) - F_(g s) + F_(s g) - F_(g g)) slash 2$) and patch-response ($D = (F_(s s) - F_(s g) + F_(g s) - F_(g g)) slash 2$) components summing to $F_(s s) - F_(g g)$. Logit replay applies the same algebra when sending the four-channel `H1` logit change $W_1 (a_H - a_L)$ through each receiver's own quantizers.

== Extended Unenriched Capture-Rule Transfer

#figure(
  placement: none,
  caption: [*Frozen surviving-capture rule on unenriched and exposure-sampled 4–6 piece corpora.* Entries show native ordering credit (%) and percentage-point gain from the discovery-fitted surviving-capture indicator (`528`, `2,800`, and `2,560` native units across releases).],
  table(
    columns: (1.55fr, 0.62fr, 0.92fr, 0.92fr, 0.92fr),
    align: (left, right, right, right, right),
    stroke: none,
    inset: (x: 4pt, y: 2.3pt),
    table.hline(stroke: 0.9pt + black),
    table.header(
      text(weight: "bold")[Cohort],
      text(weight: "bold")[Pairs],
      text(weight: "bold")[SF12],
      text(weight: "bold")[SF14.1],
      text(weight: "bold")[SF18],
    ),
    table.hline(stroke: 0.5pt + black),
    [4 pieces, random], [3,832], [72.85 +2.51], [93.49 +4.29], [93.03 +3.71],
    [5 pieces, random], [7,595], [71.99 +3.28], [84.87 +4.51], [85.52 +4.85],
    [6 pieces, random], [7,160], [70.57 +3.96], [79.51 +5.50], [79.34 +5.21],
    table.hline(stroke: 0.35pt + luma(150)),
    [4 pieces, Lichess games], [4,525], [75.48 +0.62], [93.45 +0.67], [91.09 +0.45],
    [5 pieces, Lichess games], [3,976], [80.94 +0.35], [93.22 +0.30], [93.75 +0.23],
    table.hline(stroke: 0.35pt + luma(150)),
    [4 pieces, exposed games], [1,415], [73.50 +26.43], [73.78 +26.22], [83.64 +16.36],
    [5 pieces, exposed games], [655], [70.38 +26.56], [80.61 +19.39], [86.87 +13.13],
    table.hline(stroke: 0.9pt + black),
  ),
) <tab:expanded-static>

== Engine Revisions and Reproducibility

Experiments use pinned Stockfish commits `c306d83869` (Stockfish 12, `nn-82215d0fd0df.nnue`), `7262fd5d14` (Stockfish 14.1, `nn-13406b1dcbe0.nnue`), and `cb3d4ee9b4` (Stockfish 18, `nn-c288c895ea92.nnue` and `nn-37f18f62d772.nnue`). Instrumented builds verify native integer parity before every activation patch; Stockfish 18's `raw18` and `gate18` big-network evaluators agree in ordering on `98.81%` of all `68,310` cohort-row evaluations (`63,724` primary pairs; `1.19%` disagreement from post-network scaling). The CSV tables underlying the figures and tables are embedded as PDF attachments.
