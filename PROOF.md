# Robust material certificates for a forced exchange

**Question.** How far can all five piece prices move before a single recapture policy loses its guarantee? A signed inventory at each stopping leaf suffices. In particular, matching gains and losses of the same piece type cancel *before* taking absolute values.

### Model

Fix a legal orthodox position and a legal first capture or promotion. Play this move. Each subsequent player may stop, even in check, or make any legal capture onto the destination square. Thus “stop” terminates a material model; checkmate, a repetition claim and game-clock outcomes belong to the surrounding engine. Each continuation removes a piece, so the tree is finite. Occupancy and move legality depend on the board alone. Count promotion as gaining the promoted piece and losing one pawn. From the initial mover's perspective, each stopping leaf has a vector of net piece counts $c_l\in\mathbb Z^5$ in pawn, knight, bishop, rook, queen order. For prices $w$, its payoff is $c_l\cdot w$. Fix a real target $t$, central price vector $v$, and simultaneous independent uncertainty $\|w-v\|_\infty\le r$. The same price vector applies to the entire exchange. Every policy here is pure and may use the played history.

### A sharp radius for a price-blind policy

Give each leaf the label

$$
q_l=(c_l\cdot v-t)/\|c_l\|_1 .
$$

For a zero vector use $+\infty$ when $t\le0$ and $-\infty$ otherwise. Back up these labels with maximum at the initial mover's decisions and minimum at the opponent's decisions, including the stop action at each. Write $Q$ for the answer after the forced move.

**Proposition.** For every real $r\ge0$, one price-blind policy ensures payoff at least $t$ against every reply and every price vector in the closed box exactly when $r\le Q$. A negative $Q$ means failure even at the center. For finite nonnegative $Q$, equality is included.

**Proof.** At a leaf the smallest payoff in the box is $c_l\cdot v-r\|c_l\|_1$, attained by choosing perturbation $-r\operatorname{sign}(c_l)$ coordinatewise. Thus the feasible nonnegative radii form a closed initial interval, possibly empty or unbounded. Choosing a reply takes the union of its child intervals; facing an opponent takes their intersection. Initial intervals are nested, so union takes the largest endpoint and intersection the smallest, with all negative labels representing the empty set. Induction gives the equivalence. Selecting maximizing children constructs one policy at the limiting radius. For any larger radius and any proposed policy, choose a reachable failing leaf and its adverse corner. The quantifiers permit the corner to depend on the proposed policy. ∎

**Cost.** With five types, a depth-first backup takes linear time in the number of expanded tree nodes and linear stack space in the exchange length. Branching can make the tree large. Rational prices and targets admit exact comparisons by cross multiplication.

**Two concrete checks.** With prices $(100,320,335,500,950)$ and target zero, in `7k/8/4p3/3n4/4P3/8/8/K7 w - - 0 1`, after `e4d5` the opponent can stop or recapture. The two inventories are $N$ and $N-P$; the radius is $\min(320,(320-100)/2)=110$ cp. Replacing the black knight by a pawn gives $P$ and the zero vector: the exact radius becomes 100 cp. Charging a separate uncertainty penalty on the two pawn transactions would incorrectly reject every positive radius in the second example. These are algebraic boxes in real price space; applications requiring positive prices may intersect the certified radius with that restriction.

### What changes if prices are revealed?

Here the mover may select a different policy for each price vector. For each complete opponent policy $s$, let $C_s$ be the finite set of inventories reachable by varying the mover's decisions. For fixed $r$, the exact worst-price value of the price-aware game is

$$
\min_s\ \max_{c\in\operatorname{conv} C_s}\big(c\cdot v-r\|c\|_1\big).
$$

**Proof.** For a known $w$, backward induction gives a pure saddle value, equal to $\min_s\max_{c\in C_s} c\cdot w$. The two minima (opponent policy and price vector) commute. For each fixed $s$, replace the finite set by its convex hull inside the linear maximum. Bilinear minimax on the compact convex hull and the price box exchanges the price minimum and inventory maximum. Minimizing the linear form on the box gives the displayed expression. Equivalently, apply the finite matrix-game minimax theorem to leaf inventories versus box corners; mixed corners generate exactly the box. ∎

Convexification takes place **within each opponent policy**. It expresses a dual certificate for a continuum of price vectors; actual play at known prices still admits a pure optimal policy. The same proof applies to any compact convex price region, using its minimum linear functional in place of the box formula.

### A seven-piece separation under a fixed minor-piece budget

Set up `3qn1k1/2p5/8/1N6/5B2/8/8/6K1 w - - 0 1` and fix White’s `b5c7`. Price a pawn at 100, a queen at 950, a knight at $320-s$, and a bishop at $335+s$, where $|s| \le r \le 150$. This one-dimensional uncertainty set keeps the combined price of the minor pieces fixed. Both players see the board. Compare White choosing a policy before learning $s$ with White choosing it afterwards. Black may choose any reply.

**Proposition.** The price-blind guaranteed payoff is $-220-r$ cp. The price-aware worst-case payoff is $-220-\min(r,7.5)$ cp. The exact gain from observing the price is $\max(0,r-7.5)$ cp.

**Proof by complete exchange tree.** Black can stop for a White payoff of 100, or recapture with the queen or the knight. After the queen recapture, White can take the queen with the bishop; Black may then capture that bishop with the knight. This guarantees $100-N+950-B=395$ throughout the segment, where $N$ and $B$ denote the two prices. After the knight recapture, stopping gives White $100-N$. Continuing with the bishop lets Black take that bishop with the queen, giving $100-B$; Black prefers this to stopping for 100. These exhaust the legal recaptures on c7. Hence Black chooses the knight line in both models. A fixed White choice must withstand either endpoint, giving $\max(-220-r,-235-r)=-220-r$. At known $s$, White achieves $\max(-220+s,-235-s)$. Its minimum on the segment lies at $s=-7.5$ when available and at $s=-r$ otherwise. Subtraction gives the formula. ∎

At $r=150$, the two guarantees are $-370$ and $-227.5$ cp. The forced exchange is materially unfavorable in both models. The separation measures exactly how much the ability to switch recapture policy is worth. For a target between the two guarantees, every price admits a successful policy while every fixed policy fails at some price. Correlation matters here: independent upward perturbations of both minor-piece prices permit a different adverse corner. The minimum number of chess pieces permitting a strict separation is open.

**Provenance and implementation.** The ingredients are box support functions, backward induction and bilinear minimax. [Marichal's weighted lattice polynomials](https://arxiv.org/abs/0706.0570) give background on min/max composition. The application here is the inventory-sensitive certificate and its quantifier comparison for the explicit exchange tree. Priority of this application requires further literature review. The executable checker below targets the price-blind proposition; the convex-hull identity is analytical.

```sh
python scripts/exchange_radius.py '7k/8/4p3/3n4/4P3/8/8/K7 w - - 0 1' e4d5
```

## Preference cycles and interaction in NNUE endgames

At fixed material, kings, source square, classical score and reply signature, orient each strict Syzygy comparison from its lower-WDL destination to its higher-WDL destination. A shared destination score is a potential on this graph. For observed margins $m_e$, the greatest common margin attainable by adding a potential is the smallest directed cycle mean of $m$. The minimum number of strict comparisons lost by a shared destination score is the minimum feedback arc set size. The quantitative forms admit separate maximum-error and squared-error budgets for comparison-specific interaction. The latter has an exact dual certificate given by a nonnegative circulation. A graph Hodge projection removes potential differences before measuring agreement and cancellation between network layers.

The full statements, proofs and scope are in [the manuscript's technical notes](research/nnue-tempo/manuscript/TECHNICAL.md). The [census and rational certificates](research/nnue-tempo/manuscript/README.md) include 225 cyclic preference graphs with no directed two-cycle. Their shortest directed cycles have length three or four.

### Separating native ordering from the response to a donor edit

For a strict tablebase comparison let $m$ be the network score of the higher-WDL child minus that of the lower-WDL child. Write $C(m)=(1+\operatorname{sgn}m)/2$. If the two one-sided donor edits change the margin by $d_1,d_2$, the effect is

$$
F(m,d)=\tfrac12[C(m+d_1)+C(m+d_2)]-C(m).
$$

For $m<0$ the effect is nonnegative, and for $m>0$ it is nonpositive. An edit changes strict ordering credit only if it reaches or crosses the zero margin. Thus cohorts with the same distribution of score responses may have different mean ordering effects when their native margins differ.

For a matched synthetic and played comparison, set $F_{ij}=F(m_i,d_j)$. The sum of the symmetric margin component $(F_{ss}-F_{gs}+F_{sg}-F_{gg})/2$ and response component $(F_{ss}-F_{sg}+F_{gs}-F_{gg})/2$ equals $F_{ss}-F_{gg}$ by cancellation. The same identity applies to the continuous margin shift when crossing the incoming logit change and the receiver computation. [Matched cohorts and results](research/nnue-tempo/manuscript/README.md)
