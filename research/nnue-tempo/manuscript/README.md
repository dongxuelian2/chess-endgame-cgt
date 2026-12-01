# Static Tactical Proxies and Their Failure Boundaries in Stockfish NNUE

This directory contains the manuscript source, figure generators, and unified experimental pipeline for *"Static Tactical Proxies and Their Failure Boundaries in Stockfish NNUE"* (`Daoyu Dong`, University of Electronic Science and Technology of China).

## Thesis Overview

Deep learned look-ahead networks require sequential computation to evaluate multi-ply chess tactics, whereas Stockfish NNUE compresses its static evaluator through an additive input accumulator, elementwise clipping (`ClippedReLU`), and a shallow quantized multilayer perceptron. Across 4–6 piece Syzygy endgames and Lichess game transitions, we isolate a specificity spectrum of static tactical proxies inside Stockfish 14.1 (`HalfKAv2_hm`), test out-of-sample capture-promotion and phantom-circuit repairs, audit natural play, and map the architectural boundary introduced by Stockfish 18's pairwise `FullThreats` input features (`SF12`, `SF14.1`, `SF18`) against shallow UCI search (`d = 1, 2, 4, 8`).

## Key Scripts & Outputs

### 1. Unified Phantom-Circuit, Cross-Release, and Search Pipeline
- Script: `unified_tactics.sh` / `unified_tactics.py`
- Scratch cache directory expected by default: `../../../.scratch/nnue` (containing compiled engines `sf12`, `sf141`, `sf18` and 3–5 piece Syzygy tables under `manuscript/expansion/tables/`).
- Outputs in `results/`:
  - `results/unified-phantom-circuits.csv` — Equalizing activation-patching ablations on true vs. pinned phantom knight forks (`n = 13,704` pinned, `n = 384` single-source balanced, `n = 272` king-blocked, `n = 9,576` queen forks) and true vs. pinned rook skewers (`n = 3,979` true bishop skewer, `n = 1,784` pinned rook).
  - `results/unified-phantom-witnesses.csv` — Concrete FEN witnesses and exact raw static evaluations across `SF12`, `SF14.1`, `SF18_Rel`, `SF18_Big_Raw`, and `SF18_NoThreats_Raw`.
  - `results/unified-cross-release.csv` — Cross-release and `FullThreats`-ablation ordering credit (`63,724` pairs across the 11 primary cohorts; `68,310` total cohort-row evaluations across 1–ply and 2–ply cohorts) with `2,000`-draw king-orbit bootstrap confidence intervals.
  - `results/unified-search-horizons.csv` — UCI tree search at depths `1, 2, 4, 8` across `SF12`, `SF14.1`, and `SF18` (`Threads=1`, `Hash=8`, `SyzygyProbeLimit=0`).

### 2. Earlier Mechanistic, Prediction, Matching, and Expansion Scripts
- `run.sh`, `promotion.py`, `tactical.py`, `capture_regimes.py`, `specificity.py`, `transfer.py`: core `HalfKAv2_hm` (`FT1424`, `H1_{0,1,4}`, `H2_2`) attribution and intervention sweeps (`results/promotion.csv`, `results/capture-regimes.csv`, `results/promotion-specificity.csv`, `results/fork-colocalization.csv`, `results/fork-controls.csv`, `results/fork-rectangles.csv`, `results/skewer-specificity.csv`, `results/tactical-switch.csv`, `results/verdicts.csv`).
- `prediction.sh`, `promotion_prediction.py`, `promotion_census.py`, `promotion_residuals.py`, `promotion_extension.py`, `promotion_stress.py`, `skewer_controls.py`: out-of-sample capture-promotion repairs and 5-piece seventh-rank counter-promotion stress tests (`results/prediction-promotion.csv`, `results/prediction-promotion-census.csv`, `results/prediction-promotion-residuals.csv`, `results/prediction-five-piece.csv`, `results/prediction-five-piece-options.csv`, `results/prediction-five-piece-reply-filter.csv`, `results/prediction-five-piece-stress.csv`, `results/prediction-five-piece-stress-witnesses.csv`, `results/prediction-skewer-controls.csv`).
- `promotion_match.py`: Lichess 2013 played transitions (`results/played.csv`) and 2014 exact piece-matched legal move pairs (`results/promotion-matched.csv`, `results/promotion-match-strata.csv`, `results/promotion-match-swap.csv`, `results/promotion-match-path.csv`).
- `expansion.sh`, `expansion.py`, `expansion_donors.py`, `expansion_root.py`, `expansion_search.py`, `expansion_classical.py`, `expansion_modern.py`: multi-release SF12–SF18 static and root-search evaluation (`results/expansion-static.csv`, `results/expansion-root.csv`, `results/expansion-sf18-selector.csv`).

### 3. Figures & Manuscript Compilation
- `overview_figure.py` generates `paper-overview.svg` (Figure 1: NNUE pipeline and three witness traps).
- `paper_figures.py` generates `paper-promotion.svg`, `paper-fork.svg`, `paper-skewer.svg`, `paper-rook-controls.svg`, `paper-capture.svg`, `paper-transfer.svg`, and `paper-threats-search.svg` (Figures 2–8, plus `paper-search.svg`).
- `paper.typ` includes `paper-appendix.typ` and compiles to `paper.pdf`.

## Reproduction Commands

```bash
# Run unified phantom-circuit, cross-release, and search experiments
bash unified_tactics.sh ../../../.scratch/nnue all

# Regenerate manuscript figures
python3 overview_figure.py
python3 paper_figures.py

# Compile the Typst manuscript
typst compile paper.typ paper.pdf
cp paper.pdf ../../../../output/pdf/stockfish-nnue-promotion-revision.pdf
```
