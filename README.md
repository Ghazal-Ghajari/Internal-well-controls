# Internal well controls

Code for the paper

> Ghajari G., Thirunarayan K., Amsaad F. *Plate layout limits which perturbation responses can be separated from well effects in multiplexed single-cell screens.* (preprint link to be added)

In multiplexed single-cell screens, several cell types or cell lines share a well. The paper shows that a technical signal shared by everything in a well is present in Parse PBMC and Tahoe-100M. It then asks what within-well centering removes, when it removes biology, and which perturbation responses the plate layout can separate from well effects at all.

## Contents

```
src/iwc/     the estimators as a package (see Package)
tests/       tests on simulated screens
notebooks/   analysis notebooks (one per part of the paper, see below)
scripts/     stand-alone scripts
data/        small derived inputs (large data are downloaded, see below)
```

Each notebook writes its figures and tables to `results/cache/<notebook name>/`.

| Notebook | What it does |
|---|---|
| `aim2_download.ipynb`, `aim2_extend_download.ipynb` | Download of Tahoe-100M plates and metadata (run first) |
| `aim2_parse_shared_well_effect.ipynb` | Shared well signal in Parse PBMC (Tests A to D), ambient RNA, doublets, noise ceiling |
| `aim2_tahoe_shared_well_effect.ipynb` | Shared well signal in Tahoe-100M (plates 6, 13, 14), ambient RNA |
| `aim2_model_simulation.ipynb` | First simulator (low-rank prototype) |
| `aim2_model_simulation_v2.ipynb` | Main simulator, calibration of calls, misspecified simulator |
| `aim2_model_real_data.ipynb` | Estimators on Parse and Tahoe-100M, two-part signature, independent tests |
| `aim2_baselines.ipynb` | Comparison with ComBat, Harmony, RUV, scVI, a mixed model and the well mean; leakage theory; ComBat diagnosis |
| `aim2_extend_analysis.ipynb` | OP3; all 14 Tahoe plates; identifiability and variance test; confirmatory test |

`notebooks/fig1b_inert_size.csv` lists the inert cytokines and their response sizes from the companion paper (its Figure 1B); `aim2_parse_shared_well_effect.ipynb` and `aim2_model_real_data.ipynb` read it.

| Figure | Notebook | Output file |
|---|---|---|
| 1 | `aim2_tahoe_shared_well_effect` | `aim2_tahoe_shared_well_effect.png` |
| 2 | `aim2_model_simulation_v2` | `aim2_model_simulation_v2.png` |
| 3 | `aim2_model_real_data` | `independent_tests.png` |
| 4 | `aim2_extend_analysis` (B26c, then B6) | `aim2_tahoe_all_plates.png` in `aim2_extend_analysis_min8/` |
| 5 | `aim2_extend_analysis` (B30, threshold 8) | `drug_position_graph.png` in `aim2_extend_analysis_min8/` |
| S1 | `aim2_parse_shared_well_effect` | `aim2_shared_well_effect.png`, `aim2_testD_robustness.png` |
| S2 | `aim2_parse_shared_well_effect`, `aim2_tahoe_shared_well_effect` | `aim2_parse_ambient_check.png`, `aim2_tahoe_ambient_check.png` |
| S3 | `aim2_model_simulation` | `aim2_model_simulation.png` |
| S4 | `aim2_model_simulation_v2` | `simulation_v3_misspecified.png` |
| S5 | `aim2_model_simulation_v2`, `aim2_model_real_data` | `aim2_calibration.png`, `aim2_two_part_calibration_variants.png` |
| S6 | `aim2_baselines` (B7, after B1 to B6) | `aim2_baselines.png` |
| S7 | `aim2_model_real_data` | `real_data.png` |
| S8 | `aim2_baselines` | `leakage_theory.png` |
| S9 | `aim2_extend_analysis` | `aim2_op3_tests.png` |
| S10 | `aim2_extend_analysis` (nine-plate option in the first cells, threshold 5) | `aim2_tahoe_nine_plates.png` |
| S11 | `aim2_extend_analysis` | `variance_test.png` |
| S12 | `aim2_extend_analysis` (B26) | `min_controls_sensitivity.png` |

**Mixed model and scVI.** Cells B1 to B7 at the end of `aim2_baselines.ipynb` add two baselines to Table 3: a linear mixed model with the well as a random effect (B1, B2) and scVI with the well as batch (B3 to B6), and redraw Figure S6 (B7). scVI runs in a separate Python environment that has `scvi-tools` (the paper used scvi-tools 0.14.6 with Python 3.9); set `SCVI_PY` in B3 to its Python. The fits run on a GPU if one is available (21 fits, about 3 minutes) and otherwise on the CPU (several hours).

**Threshold for internal controls.** The Tahoe-100M threshold was raised from five to eight by a sensitivity analysis fixed in advance (B26, tag `prespec-min-controls`). Cell B26c of `aim2_extend_analysis.ipynb` reruns the two-stage analyses at eight from the notebook's own cells and writes to `results/cache/aim2_extend_analysis_min8/`; the registered confirmatory test (B20) and the variance test (B23) stay at five, as specified.



### ComBat example

`scripts/combat_singular_design_mre.py` shows that `scanpy.pp.combat` with a categorical covariate leaves the well effect in Tahoe-100M plate 6. With the same covariate encoded as k − 1 numeric columns (a full-rank design for the same model) it is removed. Input: `data/combat_mre_plate6.npz`.

```
python scripts/combat_singular_design_mre.py
```

## Package

The estimators of the paper are also available as a small Python package, `iwc` (13 tests with pytest on
simulated screens; the notebooks remain the record of the analyses in the paper).

```
pip install git+https://github.com/Ghazal-Ghajari/Internal-well-controls@v0.1.0
```

```python
import iwc

# Y: log pseudobulk [units, wells, cell types, genes], NaN where a cell type is missing; ref: control wells [units, wells]
Y1, info = iwc.correct(Y, ref, method="signature", min_controls=8)   # NaN = flagged; the paper uses 8 for Tahoe-100M, 2 for Parse and OP3
R = iwc.treated_median_reference(Y1, ref)                              # or iwc.contrast(Y1, ref) for the DMSO reference
Y_wm = iwc.well_mean(Y)                                                # the simplest internal-control estimator

# Is a layout able to separate a shared drug response from the position? (edges = one per well)
iwc.summarize_layout([("drugA", "B3"), ("drugA", "C5"), ("DMSO", "C5")], ref_keys={"DMSO"})
```

| Function | What it does |
|---|---|
| `well_mean` | Leave-one-out mean of the other cell types of the well, removed with slope one |
| `discover_responders` | Responder calls within each unit, refined with a low-rank well effect |
| `signature`, `flag`, `correct` | Signature from the other non-responders, per-gene slopes; entries with too few internal controls are flagged |
| `decompose`, `cross_fitted_g`, `correct_gt` | Shared drug response `g` and position effect `t` across plates, `g` cross-fitted from other plates |
| `drug_position_graph`, `resistance_to_anchors`, `summarize_layout` | Connectedness of drugs to the controls and effective resistance |
| `predicted_leakage`, `mean_response_norm` | Leakage of the well mean into the internal controls |
| `simulate_screen` | Small simulator used by the tests |

Run the tests with `pip install -e ".[test]"` and `pytest`.

## Data

| Data set | Source |
|---|---|
| Parse PBMC cytokine screen (10M cells) | Parse Biosciences, https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/ |
| Tahoe-100M | HuggingFace `tahoebio/Tahoe-100M`; h5ad files from the Arc Institute Virtual Cell Atlas bucket |
| OP3 compound screen | GEO GSE279945 |

## Requirements

Python 3.12. Exact versions used for the paper are in `requirements.txt`.

```
pip install -r requirements.txt
```

Related package: [donorvar](https://github.com/Ghazal-Ghajari/plate-perturbation-confounders) (companion paper).

## Pre-specification

The confirmatory test on Tahoe plates 4, 5 and 7 to 9 was fixed before it was run: commit `02bcb19` (26 October 2026, 21:05), tagged [`prespecification`](../../tree/prespecification). The same files were sent by e-mail to a co-author before the new plates were processed. The rule for the minimum number of internal controls is commit `1bc2550` (tag `prespec-min-controls`), and the rerun of the headline numbers commit `608b24b` (tag `recompute-threshold8`). Table S23 of the paper lists every analysis that was or was not specified in advance.

## Citation

Please cite the paper above (details to be added on publication). An archived copy with a DOI will be on Zenodo.

## License

MIT (see `LICENSE`).
