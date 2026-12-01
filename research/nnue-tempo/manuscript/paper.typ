#let author-name = "Daoyu Dong"
#let author-affil = "University of Electronic Science and Technology of China"

#set document(
  date: datetime(year: 2026, month: 12, day: 1),
  title: "Static Tactical Proxies and Their Failure Boundaries in Stockfish NNUE",
  author: author-name,
)
#set page(
  paper: "us-letter",
  columns: 2,
  margin: (left: 0.70in, right: 0.70in, top: 0.71in, bottom: 0.74in),
  header: context if counter(page).get().first() > 1 [
    #set text(size: 8pt, fill: luma(90))
    #align(right)[Static Tactical Proxies and Their Failure Boundaries in Stockfish NNUE]
  ],
  footer: context align(center, text(size: 8.5pt, fill: black, counter(page).display())),
)
#set columns(gutter: 0.28in)
#set text(font: "Libertinus Serif", size: 9pt, fill: black, lang: "en")
#set par(leading: 0.48em, spacing: 0.41em, first-line-indent: 0.8em, justify: true)
#set place(clearance: 8.5pt)
#show raw.where(block: false): set text(font: "Liberation Mono", size: 7.7pt)
#show link: set text(fill: black)
#set list(indent: 0.8em, body-indent: 0.45em, spacing: 0.38em)
#set enum(indent: 0.8em, body-indent: 0.45em, spacing: 0.38em)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => block(
  above: 10pt,
  below: 4pt,
  sticky: true,
  {
    set par(first-line-indent: 0pt, justify: false)
    set text(font: "Libertinus Serif", size: 10.5pt, weight: "bold", fill: black)
    if it.numbering != none {
      counter(heading).display(it.numbering)
      h(0.65em)
    }
    it.body
  },
)
#show heading.where(level: 2): it => block(
  above: 8pt,
  below: 3pt,
  sticky: true,
  {
    set par(first-line-indent: 0pt, justify: false)
    set text(font: "Libertinus Serif", size: 9.6pt, weight: "bold", fill: black)
    if it.numbering != none {
      counter(heading).display(it.numbering)
      h(0.55em)
    }
    it.body
  },
)

#show figure.where(kind: table): set figure.caption(position: top)
#set figure(gap: 5.5pt)
#show figure.caption: it => {
  set text(size: 8.3pt, fill: black)
  set par(leading: 0.43em, first-line-indent: 0pt, justify: true)
  align(left)[*#it.supplement #context it.counter.display(it.numbering):* #it.body]
}

#let booktabs(cols, aligns, headers, rows, size: 7.8pt, midrules: (), ypad: 2.5pt) = {
  set text(size: size, fill: black)
  set par(leading: 0.39em, first-line-indent: 0pt, justify: false)
  let body = ()
  for (i, row) in rows.enumerate() {
    if i in midrules {
      body.push(table.hline(stroke: 0.35pt + luma(150)))
    }
    body += row
  }
  table(
    columns: cols,
    align: aligns,
    stroke: none,
    inset: (x: 4pt, y: ypad),
    table.hline(stroke: 0.9pt + black),
    table.header(..headers.map(h => text(weight: "bold", h))),
    table.hline(stroke: 0.5pt + black),
    ..body,
    table.hline(stroke: 0.9pt + black),
  )
}

#let refitem(n, body) = block(above: 0pt, below: 2.7pt)[
  #set par(first-line-indent: 0pt, hanging-indent: 2.0em, leading: 0.40em, justify: true)
  #box(width: 2.0em)[[#n]]#body
]

#place(top + center, scope: "parent", float: true, clearance: 12pt)[
  #set par(first-line-indent: 0pt, justify: false)
  #set align(center)
  #block(width: 100%)[
    #text(font: "Libertinus Serif", size: 17.5pt, weight: "bold")[
      #set par(leading: 0.31em)
      Static Tactical Proxies and Their Failure Boundaries in Stockfish NNUE
    ]
    #v(6pt)
    #text(size: 10pt, weight: "semibold")[#author-name]
    #linebreak()
    #text(size: 8.8pt, fill: luma(60))[#author-affil]
  ]
]

#heading(numbering: none, outlined: false)[Abstract]
#par(first-line-indent: 0pt)[
Unlike deep chess transformers that resolve multi-move threats across successive attention layers, Stockfish's efficiently updatable neural network (NNUE) evaluates positions statically from an additive king-relative piece-square accumulator followed by two small clipped-linear layers (`8` and `32` hidden units). Using exact Syzygy tablebases, legal move deletions, and bidirectional sibling activation patching across common-parent move pairs tied under Stockfish's classical evaluation, we trace how Stockfish 14.1 approximates three 1- to 2-ply chess tactics—pawn promotions, knight forks, and rook skewers—and identify where those approximations break down across Stockfish 12, 14.1, and 18. Because pre-activation accumulator differences cancel opponent piece coordinates across candidate moves, tactical sensitivity emerges only at clipping boundaries, producing internal proxies ranging from file-specific promotion-ray detectors and co-localized knight-fork features routed through hidden units 0, 1, and 4 to a broad piece-exposure readout in layer 2 unit 2 that a material-induced clipping floor silences in queen endings. Because these proxies evaluate static alignment without testing move legality, the same circuits reverse sign when a piece defends a straight promotion square while permitting a diagonal capture-promotion, or creates a fork alignment while pinning the opposing knight, and five- and six-piece positions introduce counter-promotions and pawn-defended squares. Across 63,724 held-out move pairs, Stockfish 18's occupied-square `FullThreats` inputs raise accuracy over Stockfish 14.1 on 1-ply occupied traps (+22.1 percentage points on four-piece capture-promotions; +9.5 on pinned phantom forks), provide no horizon extension over Stockfish 14.1 on capture-free 2-ply tactics despite co-adapted ablation sensitivity, and degrade five- and six-piece counter-promotion races (-14.3 and -16.8 points under threat ablation), leaving shallow search to resolve 1-ply traps at depth 1, 2-ply forks and skewers at depths 2–4, and counter-promotion races by depth 8.
]

#heading(numbering: none, outlined: false)[Keywords]
#par(first-line-indent: 0pt)[Mechanistic interpretability, Stockfish NNUE, chess endgames, activation patching, Syzygy tablebases]

= Introduction

Chess neural networks face two starkly different computational budgets. Deep value-and-policy transformers such as AlphaZero and Leela Chess Zero pass board representations through dozens of attention or residual blocks, allowing internal activations to represent multi-ply continuations and learned look-ahead [1, 2, 3]. By contrast, classical alpha-beta engines rely on ultra-fast leaf evaluation inside a tree search. Stockfish's efficiently updatable neural network (NNUE) replaces hand-crafted positional tables with an integer accumulator over king-relative piece-square features (`HalfKA`) followed by two tiny quantized dense layers of widths `8` and `32` [4]. A forward pass takes microseconds, yet it must evaluate tactical dangers—such as an unstoppable pawn advance, an imminent knight fork, or a rook skewer—without unrolling the game tree.

This architecture poses a clean mechanistic puzzle. Before clipping, a piece move changes the king-relative accumulator linearly by $u(i) - u(j)$, where $i$ and $j$ are the candidate destinations. That raw difference is algebraically identical regardless of where the opponent's pieces stand, so any ability to distinguish a safe move from a tactical blunder must originate in nonlinear threshold crossings at the clipped activations. How does such a narrow bottleneck encode future opponent replies, how specific are its internal pathways to individual chess tactics, and where do those static approximations inevitably fail?

#figure(
  placement: top,
  scope: "parent",
  caption: [*Static tactical proxies and three predictable failure modes in Stockfish NNUE.* *(a)* Architectural flow from king-relative inputs through `[0, 127]` clipped activations to shallow tree search; raw move differences cancel opponent coordinates until clipping. *(b–d)* Verified endgame counterexamples from the four- and five-piece corpora (all scores from Black's perspective, where more negative values favor White). Teal arrows indicate the better move for White; rust arrows indicate the move favored or misordered by static proxies.],
  image("paper-overview.svg", width: 100%, alt: "NNUE architecture pipeline and three concrete chess board traps: capture-promotion, pinned phantom fork, and counter-promotion race."),
) <fig:overview>

@fig:overview illustrates three concrete positions where static geometric cues mislead Stockfish NNUE relative to exact Syzygy endgame tablebases [5]. In @fig:overview(b), White can move the queen to `f1` or `e4` against a black pawn on `g2`. Playing `Qf1` places the queen on the straight promotion line and strongly triggers Stockfish 14.1's promotion-blockade features, earning a static evaluation of `−2403` (predicting a decisive White win) compared with `+77` after `Qe4`. Yet `Qf1` walks into the diagonal capture-promotion `...gxf1=Q#` and loses, whereas `Qe4` draws. Conversely, in @fig:overview(c), `Ra3` creates a geometric knight-fork alignment on `c2` with the white king on `a1` and the black knight on `e3`. Stockfish 14.1 penalizes `Ra3` (`−10` vs. `−12` for drawing `Ra6`) even though `Ra3` pins the black knight to its king on `h3` and wins immediately. Finally, in @fig:overview(d), `Nh1` permits the capture-promotion `...gxh1=Q` on an occupied square—a threat directly visible to Stockfish 18's pairwise `FullThreats` inputs—while White's counter-promotion `e8=Q` lands on an empty square `e8` that `FullThreats` ignores, turning a correct `+163` vs. `−1313` preference without threats into a reversed `+163` vs. `+309` error.

By pairing exact endgame outcomes with move-deletion counterfactuals in the chess tree and bidirectional activation patching across sibling child boards, we map both the capabilities and the structural limits of NNUE's tactical approximations. Our investigation makes four linked contributions:

1. *A specificity spectrum across three endgame motifs.* Using held-out king placements in Stockfish 14.1, we show that NNUE builds file-specific promotion-ray detectors across all eight files, routes knight-fork evaluations selectively through co-localized input weights into first-layer (`H1`) units `0`, `1`, and `4`, and uses second-layer (`H2`) unit `2` as a broad piece-exposure readout silenced in queen endings by a material-induced clipping floor.
2. *Mechanistic reversal on off-template continuations.* Because these circuits match local geometry independently of legal replies, the same promotion channels reverse sign when capture-promotions decide the outcome, and silencing the `H1` knight-fork pathway *improves* move ordering by `+3.37` percentage points (`n = 13,704`) on pinned-knight phantom forks.
3. *Distribution shift between synthetic boards and played games.* Across 11.6 million rated Lichess games from 2014, patching the promotion channels yields near-zero average change (`−0.74` and `−0.18` percentage points) versus `+21.16` points synthetically; geometry-and-margin matching reveals that both higher baseline accuracy and smaller incoming activation differences in human play explain this gap.
4. *Explicit occupied-square threats vs. shallow search.* Across 63,724 pairs spanning Stockfish 12, 14.1, and 18, Stockfish 18's `FullThreats` inputs yield large cross-generation gains over Stockfish 14.1 on 1-ply occupied traps (`+22.14` points on capture-promotions; `+9.51` on pinned phantom forks), show no horizon gain over Stockfish 14.1 on capture-free 2-ply tactics, and degrade five- and six-piece counter-promotion races (`−14.29` and `−16.77` points under threat ablation), whereas shallow alpha-beta search cleanly stratifies 1-ply traps (depth 1), 2-ply tactics (depths 2–4), and counter-promotion races (depth 8).

= Related Work

Concept probing and representation studies have documented substantial chess knowledge inside deep evaluation networks. Pálsson and Björnsson [3] extracted human concepts such as forks and king safety from Stockfish 14.1's `H1` layer via linear probes, McGrath et al. [1] tracked concept emergence during AlphaZero training, and Schut et al. [6] identified transferable concepts that improve play. Closer to our causal approach, Jenner et al. [2] used activation patching in Leela Chess Zero's transformer to locate look-ahead representations encoding candidate future moves several plies ahead.

We examine the opposite architectural extreme: a shallow, integer-quantized network designed for leaf evaluation inside an alpha-beta search tree. Starting directly from ground-truth preferences between two legal sibling moves from a common parent position, isolate the decisive chess reply via move-tree deletion, and measure causal attribution directly through Stockfish's own weights. Classical search literature separates tactical resolution in quiescence from quiet positional evaluation [7]; our cross-release and shallow-search measurements test that boundary empirically. Because activation patching results depend on donor construction and target metric [8, 9], we construct donors strictly from legal sibling moves, average both patching directions, match activation-magnitude controls, and cross-check every mechanistic explanation against board-only indicators and exact tablebase outcomes.

= Architecture and Counterfactual Design

== Three Generations of Stockfish NNUE

Stockfish 12 (`HalfKP`) encodes each piece square jointly with the king square of each side, excluding kings from the feature plane [10]. Stockfish 14.1 (`HalfKAv2_hm`, network `nn-13406b1dcbe0.nnue`) generalizes this encoding to include king placements and horizontal symmetry mirroring, projecting active features into two `1,024`-dimensional accumulators—one from Black's king view (coordinates `0–1023`) and one from White's king view (`1024–2047`) [4]. Each coordinate is clipped to `[0, 127]` (`ClippedReLU`) before passing through two dense quantized layers (`H1` with `8` units and `H2` with `32` units, each scaled by `1/64` with downward integer rounding and clipped to `[0, 127]`) to a scalar positional output, which sums with an additive direct piece-square table (`PSQT`) term before final division by `16`. We use zero-based indices throughout: `FT1424` denotes coordinate `1424` of the concatenated transformer output (index `400` of White's view).

Stockfish 18 augments `HalfKAv2_hm` with a large (`1,024`-unit accumulator) and a small (`128`-unit accumulator) network governed by a fast material selector (`use_smallnet`, triggered when static material imbalance exceeds `962` unless the small-network score falls below `277`), and introduces `Full_Threats(Friend)` (`FullThreats`, `79,856` dimensions) into the large network [10]. Crucially, inspection of `full_threats.cpp` shows that Stockfish 18 generates active threat features by intersecting pawn and piece attack bitboards with the *occupied* board mask (`& occupied`). Consequently, `FullThreats` directly encodes attacks and defenses targeting currently occupied squares—such as captures, pins onto an occupied piece, or pawn defenses of an occupied rook—while leaving threats or defenses aimed at *empty* target squares unrepresented at the input layer.

== Why Interactions Require Clipping

Consider a fixed pair of kings, a white moving piece, and a single opposing black piece on square $y$. Before clipping, feature coordinate $k$ in a king-relative accumulator takes the linear sum
$ R_k (x, y) = c_k + u_k (x) + v_k (y), $
where $c_k$ combines bias and king terms, $u_k (x)$ is the moving piece's weight at destination $x$, and $v_k (y)$ is the opposing piece's weight at $y$. Across two candidate destinations $i$ and $j$, the raw pre-clipping difference is $Delta R_k = u_k (i) - u_k (j)$, which cancels $v_k (y)$ identically. Any additive score of the form $f(x) + g(y)$—including Stockfish's classical piece-square table and NNUE's direct `PSQT` branch—therefore assigns the same move margin $S(i, y) - S(j, y)$ regardless of $y$. Across the entire four-piece Syzygy atlas (`214,063,938` legal boards, or `107,031,969` under horizontal reflection), there are `1,313,752` four-board configurations in which moving the black piece reverses the true outcome ranking of two legal White moves while Stockfish's classical score ties both rows. Stockfish 14.1's NNUE captures both opposing directions on `663,639` of those configurations (`50.5%`), whereas its additive `PSQT` branch resolves zero.

NNUE achieves this interaction solely because $v_k (y)$ shifts the baseline accumulator relative to the `[0, 127]` clipping thresholds, and analogous shifts alter integer division by `64` and clipping in `H1` and `H2`. To isolate state-dependent interactions across two opponent placements $y$ and $z$, we hold the move destinations $(i, j)$ fixed and measure the signed contrast
$ q = (D(y) - D(z)) / 2, quad "where" quad D(y) = S(i, y) - S(j, y), $
so any fixed destination preference cancels while opponent-induced score sensitivity remains. Appendix A.1 derives an exact secant accounting that allocates $q$ across the feature transformer, `H1`, and `H2`.

== Data Splits, Metrics, and Counterfactuals

*Pair selection and ordering credit.* Unless stated otherwise, each comparison starts from a legal White-to-move parent position and evaluates two legal quiet moves by the same white piece (`a in {N, B, R, Q}`) whose child positions have strictly distinct three-valued Syzygy win/draw/loss (WDL) outcomes [5] at a fresh halfmove clock, with no checks, captures, promotions, or en passant replies on the candidate move. Four-piece atlas pairs additionally tie in Stockfish 14.1's unrounded classical score (with lazy cutoffs disabled and specialized endgame rules active). All static scores are oriented from Black's perspective (`h` denotes the child with higher Black WDL, `l` the lower), so a positive margin $m = S(h) - S(l)$ is correct. We score each pair by *ordering credit*: `1` for $m > 0$, `0.5` for $m = 0$, and `0` for $m < 0$, reporting 95% bootstrap confidence intervals resampled over whole king-layout symmetry orbits (`2,000` draws) for synthetic data or over whole games for human play.

*Disjoint splits.* We partition all `(White king, Black king)` placements under dihedral symmetry and king interchange into disjoint discovery and validation orbits before any material or outcome filtering. All channel rankings, regression weights, and correction terms are frozen on discovery orbits and tested strictly out-of-sample on held-out orbits or independent game archives.

*Tree and network counterfactuals.* We pair two interventions on the exact same move pairs:
1. *Chess move deletion:* To test which legal continuation causes an outcome difference, we delete all Black replies matching a chess predicate (e.g., straight promotions, capturing promotions, direct captures, or checking forks/skewers), re-probe Syzygy on the remaining replies, and label the continuation class *decisive* when deleting it erases the strict WDL preference between `h` and `l`.
2. *Bidirectional sibling patching:* To measure causal reliance on selected internal units, we swap those coordinates' clipped activations (or specific outgoing edge differences) from `h` into `l` and from `l` into `h`, recompute downstream layers with native integer arithmetic, and average the resulting ordering credits. Because hybrid activations can momentarily leave the natural manifold, we corroborate every key finding with board-only predictors and single-coordinate tests.

= Static Tactical Proxies Across a Specificity Spectrum

How does NNUE approximate future tactics across its tiny dense head? Probing promotion, knight-fork, and rook-skewer panels reveals a clear gradient in circuit specialization, from file-localized input detectors to shared multi-motif output readouts.

== File-Specific Promotion-Ray Detectors

In four-piece pawn endgames where Black has a pawn on the third rank (`f3`) escorted by its king, matching both kings, white move squares, and WDL outcomes across `2,830` rook-to-queen pairs (`23` king-king-pawn layouts) reveals a sharp material split: rooks route ordering primarily through `H1` unit `2`, whereas queens route through `H1` units `6` and `7`. On `2,586` rook escort comparisons across ranks 3–7, retaining only `H1` unit `2` achieves `76.28%` credit versus `77.88%` natively. Inspecting a matched geometry (`White Kd4, Re6; Black Kh1, Pf3`, moves `e7` vs. `f6`) traces this switch to Black's king view: `FT625` activates for the rook (`+39` into unit `2`, `−29`/`−41` into units `6`/`7`) and vanishes for the queen, while `FT961` flips from `0` to `127`. Transplanting just `FT625`, `FT961`, and `FT333` from the queen into the rook drops unit-2 ordering accuracy from `91.24%` to `49.81%`.

Advancing the black pawn from the third rank to the second rank (ready to promote) shifts activation sharply into promotion-line channels. Across `2,487` paired rank-edits holding all other squares fixed, the mean absolute move difference at `H1` unit `7` jumps from `0.17` to `104.64` activation units. On White-oriented `c2`, `FT1424` fires strongly when the white piece stands off the ray to `c1` (`100.69` mean activation) or when a king blocks the ray (`123.49`), and drops to `2.14` when the piece gains a clear line to the promotion square (@fig:promotion-inputs(a)); sliding the white king one square to clear the ray reduces `FT1424` in all `641` eligible edits.

#figure(
  placement: top,
  scope: "parent",
  caption: [*Promotion-ray proxies across all eight files.* *(a)* Mean activation of `FT1424` in legal rook-versus-pawn placements with the pawn on White-oriented `c2`: clearing the defending ray suppresses the feature, whereas placing a king in the way restores it. *(b)* Ordering credit lost on `13,523` held-out promotion-decisive pairs (`1,497–1,819` per file) when equalizing the top discovery-ranked channel, the top four channels, or four activity-matched controls. Bars show 95% king-orbit bootstrap intervals.],
  image("paper-promotion.svg", width: 100%, alt: "FT1424 suppression on clear promotion rays and ordering loss across all eight files after equalizing top promotion channels."),
) <fig:promotion-inputs>

A single-view screen requiring unique pawn-square weight maxima across all 32 White-king buckets and strong off-ray vs. clear-ray contrasts across knights, bishops, rooks, and queens recovers dedicated channels on files `a`, `c`, `d`, `e`, and `f`, while missing `b`, `g`, and `h` (`FT1869` on `b` shows only a `13.4`-unit contrast for queens vs. `42.8–72.4` for minor pieces and rooks, and `g`/`h` candidates satisfy the maximum-weight test in `29` and `31` of `32` buckets). Examining Black's king view resolves `b` and `g`: both map to Black-oriented `b2` via `FT273`, which drops from `110.20` to `0` on `6,454` `b`-file king relocations across the `d`/`e` symmetry boundary and from `100.08` to `0` on `5,583` `g`-file relocations. On `h`, the signal distributes across coordinates (`FT1282`, `FT1166`, `FT1867`, `FT1192`). Equalizing the top four discovery-ranked channels per oriented file across `13,523` held-out promotion-decisive pairs reduces ordering credit by `10.79–28.33` percentage points on every file, compared with near-zero change (`−0.32` to `+0.17` points) for four activity-matched controls (@fig:promotion-inputs(b)). On `1,314` promotion-decisive move pairs sampled from rated 2013 Lichess games, the same four channels account for `12.44` percentage points of ordering credit.

== Co-Localized Weight Routing for Knight Forks

Unlike promotion rays, a checking knight fork in `KRvKN` requires coordinating three pieces: the black knight (`y`), the white king (`w`), and the white rook (`x`) must jointly admit a safe empty fork square $f in N(w) inter N(x) inter N(y)$. In `2,051` matched rook-vs-queen fork comparisons, retaining just `H1` units `0`, `1`, and `4` reproduces `72.17%` of the `72.21%` native rook accuracy. Ranking all `2,048` transformer coordinates on discovery orbits by their signed contribution through `H1` units `{0, 1, 4}` yields eight top channels, seven in White's king view.

#figure(
  placement: bottom,
  scope: "parent",
  caption: [*Co-localized feature routing and phantom-fork reversal.* *(a)* Empirical CDF of cross-piece weight correlation over potential checking squares across all White-view features; six of the seven selected White-view fork inputs lie in the 96.1st–99.8th percentiles (ticks). *(b)* Ordering credit lost when removing the eight selected inputs along `H1` units `{0, 1, 4}`, along complementary `H1` units, or using eight activity-matched controls. On true rook forks, silencing the `{0, 1, 4}` pathway degrades ordering (`+8.38` pp loss); on pinned-knight phantom forks, silencing the exact same edges *improves* ordering (`−3.37` pp loss, i.e., `+3.37` pp gain).],
  image("paper-fork.svg", width: 100%, alt: "High cross-piece weight correlation in selected knight-fork features and bidirectional sign reversal between true forks and pinned phantom forks."),
) <fig:fork>

Holding the king bucket fixed, we compute for each White-view channel the correlation between weights on knight squares that attack a king-checking square and weights on rook squares attacked from that same checking square. Six of the seven selected White-view features fall in the `96.1`st–`99.8`th percentiles across all `1,024` channels (@fig:fork(a)). To test whether this co-localization acts causally through clipping, we construct `18,181` legal 2×2 crossover configurations (`225` king orbits) in which both pieces stay two knight jumps from the white king on all four corners, so simple king proximity is identical everywhere and raw mixed differences vanish identically (`0`). Clipping turns this zero raw interaction into positive activations on all eight selected channels and a final score contrast of `+83.66` native units (`95%` CI `+75.02` to `+92.68`).

Causal interventions confirm narrow tactical routing (@fig:fork(b)). On `972` held-out `KRvKN` fork comparisons, removing the eight selected input differences solely on edges entering `H1` units `{0, 1, 4}` reduces ordering credit from `75.15%` to `66.77%` (`8.38` points lost, `95%` CI `6.48–10.27`), whereas removing their edges into the remaining five `H1` units leaves credit unchanged at `75.15%` (`0.00` loss), and activity-matched controls on `{0, 1, 4}` lose just `0.28` points. Applying the identical edge ablation to `34,180` held-out non-fork `KRvKN` comparisons costs only `0.20` points. Under queen substitution (`KQvKN`, `n = 16,454`), the effect broadens slightly (`4.99` points through `{0, 1, 4}` and `2.20` points through complementary edges).

== Material-Gated Exposure Readouts in Rook Skewers

A rook skewer checks the white king along a rank or file with a more valuable white piece behind it. On `3,029` geometry- and outcome-matched `KBvKR` vs. `KQvKR` comparisons where deleting checking skewers erases the WDL preference in both materials, equalizing `H2` unit `2` drops bishop ordering credit from `70.86%` to `50.21%` (`20.65` points lost), while queen credit moves from `69.10%` to `69.02%` (`0.07` points lost).

#figure(
  placement: top,
  scope: "parent",
  caption: [*A material-shifted clipping floor silences `H2` unit `2` in queen endings.* *(a)* Distribution of `H2` unit-2 preactivations (scaled to `[0, 127]`) across `3,029` matched bishop and queen pairs. Replacing the bishop with a queen shifts `H1` units `1` and `3` from near zero to saturation, pushing unit `2` below the zero clipping floor. *(b)* Share of pairs with zero difference at unit `2`, nonzero difference leaving both donor orders unchanged, or altered ordering verdicts.],
  image("paper-skewer.svg", width: 100%, alt: "H2 unit 2 preactivations shift below the zero floor for queens, eliminating ordering sensitivity when unit 2 is equalized."),
) <fig:skewer>

Tracing the upstream weights explains this asymmetry without invoking distinct tactical detectors (@fig:skewer). In `3,029` matched bishop pairs, `H1` units `1` and `3` average `1.88` and `3.07` and feed `H2` unit `2` with weights `−34` and `−17`, leaving unit `2`'s scaled preactivation comfortably positive (mean `+73.77`). Substituting a queen reverses `FT1691`, `FT577`, and `FT961` (`79.75 -> 0.57`, `2.54 -> 34.10`, `0 -> 123.84`), saturating `H1` units `1` and `3` (`125.33` and `126.99`) and pushing `H2` unit `2`'s mean preactivation down to `−8.43`. Consequently, `69.2%` of queen pairs (`2,096 / 3,029`) clip both move endpoints to an identical zero difference at `H2` unit `2` (versus `23.7%` for bishops), and in another `919` pairs the small surviving difference is swamped by larger margins (median `107` vs. `11`). Transplanting just `H1` units `1` and `3` from queen to bishop clips `97.67%` of endpoints to zero and erases unit `2`'s effect; the reverse transplant reopens unit `2` on the queen (`15.37`-unit gap).

#figure(
  placement: bottom,
  scope: "parent",
  caption: [*Action-controlled ablations show `H2` unit `2` is a general exposure readout.* Ordering credit lost on `18,000` held-out pairs per defending piece when equalizing `H2` unit `2` across disjoint chess-deletion strata: direct captures, skewers, and quiet pairs lacking both tactics. *(a)* All margins. *(b)* Small native margins (`1–31` units), ruling out margin swamping as the sole cause of queen insensitivity.],
  image("paper-rook-controls.svg", width: 100%, alt: "H2 unit 2 affects direct captures, skewers, and quiet controls similarly in minor-piece endings while remaining silent for queens even at small margins."),
) <fig:readout>

Does `H2` unit `2` encode skewers specifically, or general vulnerability to rook attacks? First, across `2,576` 2×2 configurations contrasting a bishop skewer row against an equal-WDL direct-capture control row (`Ra2` moved to `g5`), unit `2` supplies `+32.14` units to the skewer margin yet `−7.05` relative to the control. Second, sampling `72,000` held-out pairs across knights, bishops, rooks, and queens (`18,000` per material) and separating pure direct captures, pure skewers, and quiet positions lacking both reveals that equalizing `H2` unit `2` hurts bishop accuracy substantially across *all three* regimes (`13.35` points on direct captures, `19.60` on skewers, and `17.73` on quiet controls; @fig:readout(a)). Even when restricting to small native margins (`1–31` units, @fig:readout(b)), `H2` unit `2` stays near zero for queens—where both endpoints still clip to zero on `70.1%` of small-margin skewers versus `0.3%` for bishops—establishing `H2` unit `2` as a broad, material-gated piece-exposure readout shared across direct captures, skewers, and quiet positions.

= Predictable Failure Boundaries of Static Proxies

Static geometric proxies carry an inherent vulnerability: they recognize piece alignments without checking whether an immediate tactical refutation overrides the geometry. Across promotions, forks, skewers, and multi-pawn endgames, this blind spot produces predictable sign reversals.

== Self-Defeating Promotion Defense

Returning to @fig:overview(b) (`White Ka1, Qe1; Black Kb3, Pg2`), `Qf1` guards the straight promotion square `g1` (`−2403` vs. `+77` for `Qe4` from Black's view), creating a signed interaction contrast of `(−2480 − (−423)) / 2 = −1028.5` relative to moving the black pawn to `d2` (where `Qf1` genuinely wins). Because the unclipped feature sums cancel the pawn coordinate identically (`0` residual), our exact secant decomposition attributes `−60.86`, `−1215.32`, and `+247.47` score units to clipping in the feature transformer, `H1`, and `H2`, with `FT273` and `FT1282` dropping from `(127, 127)` on `Qe4` to `(56, 0)` on `Qf1` while remaining zero on both `d2` endpoints.

#figure(
  placement: top,
  scope: "parent",
  caption: [*Opposite-signed channel effects and a board-only capture repair.* *(a)* Bidirectional channel patching across `13,523` held-out pairs partitioned by chess deletion: equalizing the four promotion channels harms straight-promotion decisions (`−23.30` pp) while *improving* capture-promotion decisions where the better move allows a clear promotion line and the worse move sits off-line (`+12.60` pp). *(b)* Ordering credit before and after adding a discovery-fitted constant (`2,800` units) when Black has a surviving queen or rook capture-promotion.],
  image("paper-capture.svg", width: 100%, alt: "Promotion channels show opposite intervention signs across straight vs capture-promotion regimes, and a board-only surviving-capture term repairs four-piece errors."),
) <fig:capture>

Across all `1,840` held-out validation pairs where deleting capture-promotions alone erases the WDL preference, equalizing the four promotion channels appears nearly neutral overall (`+0.63` points, `50.76% -> 51.39%`). Stratifying by whether the defending piece sits on or off the straight promotion ray exposes why (@fig:capture(a)): when both moves offer clear rays, removing the channels *loses* `13.23` points (`n = 548`); when the higher-WDL child clears the straight ray and the lower-WDL child lies off-line (`n = 837`), removing those exact same channels *gains* `12.60` points (`29.99% -> 42.59%`). The channels reward blocking `g1` even when stepping onto `f1` permits `...gxf1=Q`.

To verify this mechanism without hybrid donor activations, we construct a board-only indicator marking positions where Black possesses a legal capturing promotion to a queen or rook that avoids stalemate and survives immediate recapture. In four-piece endgames, this locally verifiable action eliminates White's sole non-king piece and guarantees a winning rook or queen ending across all `74,195` canonical representatives in the adjacent-capture geometry (whereas simply having *any* legal capture-promotion includes `3,971` draws). Fitting a single nonnegative bonus on discovery pairs selects `+2,800` native units. Applied frozen to all `16,518` four-piece validation pairs (@fig:capture(b) and @tab:correction), the surviving-capture indicator raises ordering credit by `4.84` percentage points (`91.08% -> 95.92%`, `95%` CI `4.51–5.19`), rescuing `805` errors with `0` harms; on the targeted clear/off-line capture-promotion slice (`n = 731`), credit jumps from `24.62%` to `100.0%`. Using any legal capture-promotion rescues `906` pairs (`96.30%`) at the cost of `38` false alarms.

#figure(
  placement: bottom,
  caption: [*Ordering credit after adding the frozen `+2,800`-unit surviving-capture indicator across four- and five-piece cohorts.*],
  booktabs(
    (1.55fr, .65fr, .70fr, .72fr),
    (left, right, right, right),
    ([Cohort], [Pairs], [Native], [Adjusted]),
    (
      ([Four-piece validation], [16,518], [91.08%], [95.92%]),
      ([Played games, Apr–Sep 2013], [870], [97.18%], [98.16%]),
      ([Played games, Oct–Dec 2013], [809], [97.59%], [98.58%]),
      ([Five-piece added pawn (ranks 2–6)], [18,129], [95.84%], [97.29%]),
      ([Five-piece seventh-rank stress], [3,589], [56.03%], [92.39%]),
      ([Seventh-rank stress + reply filter], [3,589], [56.03%], [72.19%]),
    ),
  ),
) <tab:correction>

== Phantom Knight Forks and Pinned-Rook Alignments

Just as straight-ray detectors fire blindly on capture-promotion traps, the knight-fork pathway fires blindly on geometric alignments whose fork square is legally blocked. On `13,704` held-out `KRvKN` pairs (`56` king orbits) where White's move pins Black's knight to its king while creating a geometric fork square against a classically tied drawing alternative without a fork alignment, silencing the eight fork inputs along `H1` units `{0, 1, 4}` reverses its sign completely, *raising* ordering credit from `87.95%` to `91.32%` (`+3.37` percentage points gained, `95%` CI `2.27–4.58`, @fig:fork(b)), while complementary `H1` edges shift by only `+0.22` points (`−0.01` to `+0.52`) and activity-matched controls on `{0, 1, 4}` shift by `+0.48` points (`−0.03` to `+0.98`). Sampling strictly one drawing sibling per pinned target board (`n = 384`) reproduces the exact dissociation: silencing `{0, 1, 4}` gains `+4.43` points (`87.37% -> 91.80%`, `95%` CI `2.61–6.32`), versus `+0.13` on complementary edges and `−0.20` on activity controls. A smaller effect holds when Black's own king occupies the sole geometric fork square (`n = 272`, `+1.75` points gained, `76.10% -> 77.85%`).

By contrast, in `KBvKR` positions where White's bishop diagonally pins Black's rook while creating a geometric rank/file skewer alignment (`n = 1,784`, `39` orbits), Stockfish 14.1 scores only `34.30%`, yet removing `H2` unit `2` drops credit further to `27.63%` (`−6.67` points, `95%` CI `3.88–9.53`). Because `H2` unit `2` scores general exposure of the bishop on the unpinned drawing alternative, the pin misjudgment originates outside unit `2`.

== Competing Replies and Pawn-Defended Squares in Five- and Six-Piece Endgames

When a fifth piece enters the board, local 1-ply conditions cease to certify endgame outcomes. Adding a white pawn on ranks 2–6 to the four-piece capture-promotion pairs yields `1,188` boards offering a surviving black capture-promotion (out of `40,668` valid children), which already include `136` draws and `1` Black loss; nevertheless, the frozen `+2,800` term rescues `262` of `18,129` unequal-WDL pairs (`95.84% -> 97.29%`) with zero harms. Requiring a white pawn on its seventh rank (`n = 3,589` strict pairs sampled prior to checking outcomes) exposes systematic failure: the surviving-capture option points to the worse Black outcome on `273` pairs, and applying the frozen bonus rescues `1,547` pairs while overturning `241` correct native rankings (`56.03% -> 92.39%`, @fig:transfer). In `8/4P1K1/8/k7/8/8/5Np1/8 w - - 0 1`, `Nh1` permits the surviving capture-promotion `...gxh1=Q`, yet White immediately counter-promotes `e8=Q` to draw while `Nd3` loses; the local capture rule reverses the correct native order. Restricting the bonus to boards where White lacks an immediate counter-promotion eliminates all `241` harms while keeping `580` rescues (`72.19%`).

#figure(
  placement: top,
  scope: "parent",
  caption: [*Rescues and harms when transferring the four-piece capture rule to five pieces.* Horizontal bars plot strict rescues (teal) and strict harms (rust) as shares of each cohort, with raw counts printed at bar ends. Adding a seventh-rank white pawn introduces counter-promotion replies that cause `241` harms under the local rule, which an immediate-counter-promotion filter trades against rescue coverage.],
  image("paper-transfer.svg", width: 100%, alt: "Four-piece capture rule rescues pairs cleanly on four pieces and non-7th-rank pawns, but causes 241 harms on seventh-rank counter-promotion stress pairs."),
) <fig:transfer>

Adding a white pawn on ranks 2–6 also creates *defended* 2-ply tactics, where a square targeted by a fork or skewer is covered by a white pawn. Generating held-out, capture-free `KRPvKN`/`KQPvKN` pairs (`n = 2,033`) and `KBPvKR`/`KRPvKR` pairs (`n = 1,461`) in which one quiet move permits a pawn-defended tactical alignment that favors White over the sibling move, Stockfish 14.1 achieves `78.73%` and `75.26%` ordering credit—below its `97.83%` straight-promotion reliability, leaving roughly a fifth to a quarter of defended tactical pairs misranked.

== Synthetic vs. Played-Game Distribution Shift

Across `1,314` promotion-decisive pairs from rated 2013 Lichess games, patching the four promotion channels causes a substantial `12.44`-point drop, confirming circuit activity in human play. Yet on four-piece clear/off-line capture-promotion pairs—where patching *improves* synthetic pairs (`n = 2,016`) by `+21.16` percentage points (`17.09% -> 38.24%`)—the same intervention produces virtually zero net shift in two independent six-month 2014 Lichess samples (`4,861,993` Jan–Jun games giving `n = 235`, `−0.74` points; `6,716,411` Jul–Dec games giving `n = 271`, `−0.18` points, `95%` CI `−3.32` to `+2.77`).

Two factors separate human play from synthetic enumeration (@tab:match-stages). First, baseline accuracy starts much higher in games (`80.64%` and `72.88%`) than in synthetic pairs (`17.09%`, where queens dominate `92.9%` vs. `42.1%` and `37.3%` in games), leaving far fewer wrong native margins available for repair; even within already-wrong native pairs, patching gains `+5.56` and `+16.44` points in games versus `+28.89` synthetically, while overturning `6.22` points of initially correct replication pairs. Second, matching each game pair to up to three synthetic pairs on defender type, oriented pawn file, capture side, lower WDL sign, king/piece coordinates, and signed native margin (`n = 68` supported Jan–Jun games; `n = 98` Jul–Dec games; mean absolute margins `259` vs. `254` and `374` vs. `376`) balances repair opportunity yet leaves a persistent `+16.05`-point (`1.72–39.96`) and `+14.29`-point (`3.10–30.61`) synthetic-minus-game gap. Crossing native margins with geometry-matched patch responses assigns `+12.07` and `+8.16` points of that gap to weaker score responses in games. Activation inspection traces this weaker response directly to the transformer output: across the four selected features, absolute activation differences average `41.0` vs. `64.5` (Jan–Jun) and `58.9` vs. `76.3` (Jul–Dec), yielding smaller signed margin shifts (`88.2` vs. `154.0` and `146.6` vs. `250.4`), with logit replay attributing `+79.3` (`27.8–146.2`) and `+63.8` (`10.4–128.7`) score units directly to the smaller incoming input change.

#figure(
  placement: none,
  caption: [*Matched synthetic vs. Lichess game patching gains (pp) on shared support.* Holding identical game pairs fixed across stages, matching defender, local geometry, and native score margin leaves a `14.3–16.1` pp gap.],
  booktabs(
    (1.65fr, 1.0fr, 1.0fr),
    (left, right, right),
    ([Matching stage], [#box[Jan–Jun ($n=68$)]], [#box[Jul–Dec ($n=98$)]]),
    (
      ([Defender type only], [+17.97], [+17.32]),
      ([Local geometry + defender], [+10.78], [+8.42]),
      ([Geometry + native margin sign], [+15.20], [+10.80]),
      ([Geometry + signed margin size], [+16.79], [+14.54]),
      ([Observed Lichess game gain], [+0.74], [+0.26]),
    ),
    midrules: (4,),
  ),
) <tab:match-stages>

= Occupied-Square Threat Inputs vs. Shallow Tree Search

If `HalfKA` clipping creates fragile geometric proxies, can explicit pairwise threat inputs in Stockfish 18 (`FullThreats`) close the gap—or where must static evaluation hand off to tree search?

== What Stockfish 18's Occupied-Square Threats Fix and Break

Evaluating all `63,724` held-out pairs across the eleven cohorts in @tab:cross-release on Stockfish 12, Stockfish 14.1, Stockfish 18's release selector (`SF18 Rel`), Stockfish 18's forced large network (`SF18 Big`), and Stockfish 18's large network with `FullThreats` zeroed (`SF18 NoThr`) cleanly isolates two distinct effects (@fig:threats-search(a)): genuine *cross-generation capability gains* (`SF18 Big − SF14.1`) versus *within-network co-adaptation* (`SF18 Big − SF18 NoThr`).

#figure(
  placement: bottom,
  scope: "parent",
  caption: [*Cross-release static evaluation across 1-ply occupied traps, 2-ply empty-square tactics, and multi-ply races.* All scores report ordering credit (%). `SF18 Big` forces Stockfish 18's large network; `NoThr` zeroes `FullThreats`; `ΔGen` (`SF18 Big − SF14.1`) and `ΔThr` (`SF18 Big − NoThr`) are in percentage points with 95% king-orbit intervals in text.],
  booktabs(
    (1.85fr, 0.62fr, 0.56fr, 0.58fr, 0.62fr, 0.62fr, 0.62fr, 0.62fr, 0.62fr),
    (left, right, right, right, right, right, right, right, right),
    ([Cohort], [Pairs], [SF12], [SF14.1], [SF18 Rel], [SF18 Big], [NoThr], [ΔGen], [ΔThr]),
    (
      ([1p: Capture-promotion (4p)], [4,527], [75.78], [50.03], [57.22], [72.18], [37.06], [+22.14], [+35.12]),
      ([1p: Pinned phantom fork (4p)], [384], [36.07], [87.37], [97.01], [96.88], [87.24], [+9.51], [+9.64]),
      ([1p: Direct capture (4p)], [4,223], [51.02], [59.76], [60.56], [60.69], [57.45], [+0.93], [+3.24]),
      ([2p: Straight promotion (4p)], [11,659], [73.50], [97.83], [96.55], [97.37], [88.36], [−0.47], [+9.01]),
      ([2p: Rook fork (4p)], [972], [80.56], [75.15], [78.70], [78.70], [77.88], [+3.55], [+0.82]),
      ([2p: Bishop skewer (4p)], [3,979], [65.73], [81.30], [70.33], [70.86], [68.47], [−10.44], [+2.39]),
      ([2p: Queen skewer (4p)], [33,828], [64.14], [71.64], [61.53], [72.14], [58.46], [+0.50], [+13.68]),
      ([2p: Defended fork (5p)], [2,033], [77.27], [78.73], [72.31], [73.19], [66.43], [−5.53], [+6.76]),
      ([2p: Defended skewer (5p)], [1,461], [73.31], [75.26], [70.29], [71.87], [65.95], [−3.39], [+5.92]),
      ([Race: Counter-promo (5p)], [336], [82.44], [84.82], [84.38], [80.06], [94.35], [−4.76], [−14.29]),
      ([Race: Counter-promo (6p)], [322], [82.30], [84.47], [80.75], [79.19], [95.96], [−5.28], [−16.77]),
    ),
    midrules: (3, 9),
  ),
) <tab:cross-release>

Three structural patterns govern @tab:cross-release:

1. *Occupied-square 1-ply traps improve across generations.* On four-piece capture-promotions (`4,527` pairs), `SF18 Big` jumps `+22.14` points over `SF14.1` (`50.03% -> 72.18%`, `95%` CI `20.27–24.03`) and `+35.12` points over `SF18 NoThr` (`37.06%`). Likewise, on pinned-knight phantom forks (`384` pairs), `SF18 Big` reaches `96.88%`, beating `SF14.1` (`87.37%`) by `+9.51` points (`5.63–13.83`) and `SF18 NoThr` (`87.24%`) by `+9.64` points (`6.75–12.62`). Note that Stockfish 18's release selector routes `78.5%` of four-piece capture-promotion pairs through the small network (which lacks `FullThreats`), forfeiting `14.86` points overall (`57.22%` vs. `72.08%` scaled big network, `22.44` points on queen endings `40.53% -> 62.97%`); similarly, forcing the small network off raises four-piece exposed game ordering from `83.64%` to `91.06%` and queen skewers from `61.53%` to `71.58%` (`+10.05` points).
2. *Capture-free 2-ply tactics gain nothing over Stockfish 14.1.* Because `FullThreats` intersects attack masks with `& occupied`, it cannot directly see empty fork squares, empty counter-promotion squares, or unplayed skewer rays. Across every capture-free 2-ply cohort, `SF18 Big` fails to match or barely matches `SF14.1`: `−0.47` points on straight promotions, `+0.50` on queen skewers, `−10.44` on bishop skewers, `−5.53` on capture-free pawn-defended forks, and `−3.39` on capture-free pawn-defended skewers. Notice that zeroing `FullThreats` still drops `SF18 NoThr` substantially on queen skewers (`−13.68` points) and straight promotions (`−9.01`), because Stockfish 18's jointly trained weights offload general piece-interaction capacity onto `FullThreats`—illustrating why within-model ablations must be read alongside cross-release baselines.
3. *Counter-promotion races actively degrade with `FullThreats`.* On five- and six-piece seventh-rank counter-promotion races where Black's capture-promotion lands on an occupied piece but White's immediate reply lands on an empty promotion square (`n = 336` and `322`), `FullThreats` overweights the visible occupied threat: `SF18 Big` drops `−4.76` and `−5.28` points below `SF14.1` and falls `−14.29` (`−18.60` to `−10.59`) and `−16.77` (`−21.46` to `−12.42`) points below `SF18 NoThr` (`94.35%` and `95.96%`). In random 4–6 piece synthetic and 2014 Lichess game panels (@tab:expanded-static in Appendix A.3), Stockfish 18 matches or modestly lags behind Stockfish 14.1 (`93.03%`, `85.52%`, `79.34%` vs. `93.49%`, `84.87%`, `79.51%` synthetically; `91.09%` vs. `93.45%` on four-piece games).

== Tactical Resolution Horizons Under Shallow Search

#figure(
  placement: top,
  scope: "parent",
  caption: [*Cross-generation threat gaps and shallow-search resolution horizons.* *(a)* Paired comparison of cross-generation capability change (`SF18 Big − SF14.1`, navy circles) against within-model threat ablation (`SF18 Big − NoThr`, rust diamonds) with 95% king-orbit bootstrap intervals. *(b)* Static evaluation (`S`) and fixed-depth UCI search (`1, 2, 4, 8` plies, tablebases disabled, normal quiescence retained) on identical paired subsets (`n = 384` or full adverse cohorts).],
  image("paper-threats-search.svg", width: 100%, alt: "Cross-generation vs threat ablation comparison and depth 1 to 8 search curves across 1-ply, 2-ply, and counter-promotion cohorts."),
) <fig:threats-search>

Running Stockfish 12, 14.1, and 18 (`1` thread, `8` MiB hash, Syzygy disabled, normal quiescence active) at depths `1, 2, 4, 8` across identical 384-pair samples reveals crisp depth separation (@fig:threats-search(b)):

- *1-ply traps resolve at depth 1.* On four-piece capture-promotions, quiescence search immediately spots the recapture/promotion, lifting all three releases from `52.34%–75.13%` statically to `97.79%–100.0%` at depth `1` (and `99.87%–100.0%` on exposed four-piece games). Similarly, on pinned phantom forks, depth `8` reaches `98.31%–100.0%`.
- *2-ply empty-square tactics stall at depth 1 in Stockfish 18 and resolve across depths 2–4.* Because Stockfish's depth-1 quiescence restricts expansion to captures and promotions, omitting quiet 2-ply checks, Stockfish 18 stays flat from static to depth `1` on bishop skewers (`70.44% -> 69.40%`), rook forks (`80.21% -> 80.21%`), capture-free five-piece defended forks (`73.18% -> 73.31%`), and capture-free five-piece defended skewers (`70.57% -> 72.79%`). Stepping to depth `2` immediately brings Stockfish 18 to `98.44%`, `88.80%`, `96.09%`, and `90.23%`, and depth `4–8` clears `97.7%–100.0%`.
- *Counter-promotion races require greater depth.* On six-piece adverse counter-promotion pairs (`n = 322`), shallow search initially misfires at depth `1` (`58.07%` in SF12, `70.03%` in SF14.1, `80.12%` in SF18) and requires depth `8` for all three releases to reach `91.61%–96.58%`. Across `768` full-root four-piece ordinary and exposed game positions (without restricting candidate moves), depth `8` preserves WDL optimality on `97.27%–100.0%` of ordinary games (`94.79%` human rate) and `96.35%–100.0%` of exposed games.

= Discussion

Our findings frame Stockfish NNUE's behavior as an architectural trade-off between inference latency and tactical completeness. Whereas deep chess transformers synthesize multi-step look-ahead inside hidden layers [2, 3], Stockfish NNUE computes raw move differences linearly and relies on `[0, 127]` threshold crossings to assemble static geometric proxies. Those proxies are computationally cheap and remarkably effective on template alignments—straight promotion rays, co-localized knight-fork squares, and exposed pieces—yet they fail systematically whenever legality or tactical horizon diverges from local alignment.

Adding explicit occupied-square `FullThreats` inputs in Stockfish 18 illustrates both the power and the boundary of input-level feature engineering: it substantially improves 1-ply occupied-square traps over Stockfish 14.1, leaves empty-square 2-ply tactics unimproved across generations, and actively misorders counter-promotion races when an occupied capture hides an empty-square promotion reply. Even within a single network, high ablation sensitivity (`SF18 Big − NoThr`) on queen skewers and straight promotions reflects weight co-adaptation within Stockfish 18's jointly trained parameters, underscoring why mechanistic ablations require cross-release controls.

Several scope boundaries apply. Our feature-level causal identifications describe Stockfish 14.1's `nn-13406b1dcbe0.nnue` weights, and our cross-release, threat-ablation, and search-horizon benchmarks cover `4–6` piece non-check endgame families alongside 2013–2014 rated Lichess play. Extending these paired move-deletion and circuit diagnostics to complex middlegame pawn structures and deeper search pruning interactions remains open for future work.

#include "paper-appendix.typ"

#heading(numbering: none, outlined: false)[References]
#text(size: 7.9pt)[
  #refitem(1)[McGrath, T., Kapishnikov, A., Tomašev, N., Pearce, A., Wattenberg, M., Hassabis, D., Kim, B., Paquet, U., and Kramnik, V. (2022). #link("https://doi.org/10.1073/pnas.2206625119")[Acquisition of Chess Knowledge in AlphaZero]. *PNAS*, 119(47).]
  #refitem(2)[Jenner, E., Kapur, S., Georgiev, V., Allen, C., Emmons, S., and Russell, S. (2024). #link("https://papers.nips.cc/paper_files/paper/2024/hash/37d9f19150fce07bced2a81fc87d47a6-Abstract-Conference.html")[Evidence of Learned Look-Ahead in a Chess-Playing Neural Network]. *NeurIPS*.]
  #refitem(3)[Pálsson, A. and Björnsson, Y. (2023). #link("https://doi.org/10.24963/ijcai.2023/541")[Unveiling Concepts Learned by a World-Class Chess-Playing Agent]. *IJCAI*, 4864–4872.]
  #refitem(4)[Stockfish developers. #link("https://github.com/official-stockfish/Stockfish/tree/sf_14.1/src")[Stockfish 14.1 evaluation and NNUE source], network `nn-13406b1dcbe0.nnue`.]
  #refitem(5)[de Man, R. #link("https://github.com/syzygy1/tb")[Syzygy endgame tablebase generator].]
  #refitem(6)[Schut, L., et al. (2025). #link("https://pmc.ncbi.nlm.nih.gov/articles/PMC12002201/")[Bridging the human–AI knowledge gap through concept discovery and transfer in AlphaZero]. *PNAS*, 122.]
  #refitem(7)[Marsland, T. A. (1986). #link("https://doi.org/10.3233/ICG-1986-9102")[A Review of Game-Tree Pruning]. *ICCA Journal*, 9(1), 3–19.]
  #refitem(8)[Zhang, F. and Nanda, N. (2024). #link("https://proceedings.iclr.cc/paper_files/paper/2024/hash/06a52a54c8ee03cd86771136bc91eb1f-Abstract-Conference.html")[Towards Best Practices of Activation Patching in Language Models]. *ICLR*.]
  #refitem(9)[Heimersheim, S. and Nanda, N. (2024). #link("https://arxiv.org/abs/2404.15255")[How to use and interpret activation patching]. *arXiv:2404.15255*.]
  #refitem(10)[Stockfish developers. #link("https://github.com/official-stockfish/Stockfish/tree/sf_12/src")[Stockfish 12 source] and #link("https://github.com/official-stockfish/Stockfish/tree/sf_18/src")[Stockfish 18 source and evaluation].]
  #refitem(11)[Lichess Open Database. #link("https://database.lichess.org/")[Rated standard games, 2013–2014].]
]

#for name in (
  "unified-phantom-circuits",
  "unified-phantom-witnesses",
  "unified-cross-release",
  "unified-search-horizons",
  "expansion-static",
  "expansion-sf18-selector",
  "expansion-root",
  "promotion",
  "capture-regimes",
  "prediction-promotion",
  "prediction-five-piece",
  "prediction-five-piece-reply-filter",
  "prediction-five-piece-stress",
  "fork-colocalization",
  "fork-controls",
  "skewer-specificity",
  "prediction-skewer-controls",
  "played",
  "promotion-matched",
  "promotion-match-strata",
) {
  let filename = name + ".csv"
  pdf.attach(filename, read("results/" + filename, encoding: none),
    relationship: "data", mime-type: "text/csv")
}
