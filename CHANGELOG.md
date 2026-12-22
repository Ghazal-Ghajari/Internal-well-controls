# Changelog

## 0.1.0 (2026-12-22)

Release for the paper *Internal well controls and the identifiability of perturbation responses in multiplexed
single-cell screens*.

Package `iwc`, extracted from the analysis notebooks of the paper:

- `iwc.well_mean`, `iwc.signature`, `iwc.flag`, `iwc.correct`: within-well estimators (leave-one-out well mean;
  signature from the other non-responders with per-gene slopes; flags for entries with too few internal controls).
- `iwc.robust_signature` (`iwc.correct(..., method="robust")`): robust (Huber) well signature that needs no responder
  calls, with the leave-one-out correction and its variance, as in the pre-specified test D1.
- `iwc.discover_responders`: responder calls within each unit, refined with a low-rank well effect.
- `iwc.decompose`, `iwc.cross_fitted_g`, `iwc.correct_gt`: separation of a shared drug response from the position
  effect across plates, with cross-fitting.
- `iwc.drug_position_graph`, `iwc.resistance_to_anchors`, `iwc.summarize_layout`: identifiability of a layout
  (connectedness to the controls, effective resistance).
- `iwc.predicted_leakage`, `iwc.mean_response_norm`: leakage of the well mean.
- `iwc.simulate_screen` and 17 tests (pytest), run on GitHub Actions.

Notebooks:

- `aim2_released_labels.ipynb`: final run of every 14-plate analysis with the released plate-13 labels, the source
  of the reported values, including the plate-13 checks, bootstrap intervals, the greedy layout search, the
  semi-synthetic benchmark, the false-call rate of the responder rule, the shrinkage estimators, the robust signature
  (pilot C3, held-out test D1), the coverage with missed responders (L2) and the analyses by well position.
- `aim2_mixseq.ipynb`, `aim2_emeraldbay.ipynb`: robust signature on MIX-Seq (D2) and EmeraldBay (D3).
- `aim2_extend_analysis.ipynb`: OP3, less expressed genes (L1), pooling baselines and pathway footprints (P0, P1).
- `aim2_plate13_rerun.ipynb`, `aim2_plate13_min8.ipynb`: sensitivity analysis with the plate-13 DMSO labels swapped.
- The earlier notebooks of the analysis, including the registered confirmatory test (tag `prespecification`) and the
  rule for the minimum number of internal controls (tag `prespec-min-controls`).
- Folder `prespecified/`: the cells whose criteria were fixed before they were run, each uploaded before its run
  (B47 after; see the paper, Table S24).
- `scripts/fig1_problem.py`: Figure 1.
