# Internal well controls

Code for the paper

> Ghajari G., Thirunarayan K., Amsaad F. *Internal Well Controls and the Identifiability of Perturbation Responses in Multiplexed Single-Cell Screens.* bioRxiv preprint (link to be added).

In multiplexed single-cell screens, several cell types or cell lines share a well. The paper shows that a technical signature shared by everything in a well is present in Parse PBMC and Tahoe-100M, and that the cell types that do not respond to a perturbation are internal controls for their own well. It then asks what a correction built on them removes, when the plain well mean leaks responses, and which shared responses the plate layout can separate from well effects at all (the drug–position graph, computed from the plate map alone).

## Contents

```
src/iwc/     the estimators as a package (see Package)
tests/       tests on simulated screens
notebooks/   analysis notebooks (one per part of the paper, see below)
scripts/     stand-alone scripts (ComBat example, Figure 1)
prespecified/ analysis cells whose criteria were fixed before the run (see Pre-specification)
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
| `aim2_baselines.ipynb` | Comparison with ComBat, Harmony, RUV, scVI, a mixed model and the well mean; single-cell Harmony2 and scVI; leakage theory; ComBat diagnosis |
| `aim2_extend_analysis.ipynb` | OP3; all 14 Tahoe plates (first run); identifiability and variance test; pre-specified held-out test (B20), minimum number of internal controls (B26), the drug–position graph of OP3 (B45), shrinkage on OP3 (B49), count-splitting feasibility (C2), the less expressed genes (L1) and the pathway footprints (P0, P1; post hoc P1b) |
| `aim2_released_labels.ipynb` | **Final run of every 14-plate analysis with the released plate-13 labels** (threshold 8; variance test at 5): Figures 2, 3, S12, S14, S15 and S17, Table 5, parts of Tables 1, 3 and 4, Tables S18 to S20 and S26 to S29, the plate-13 checks (B37, B38), bootstrap intervals (B21c, B21d), the greedy layout search (B39), the semi-synthetic benchmark (B40, B40b), the false-call rate of the responder rule (B41), the shrinkage estimators (B46 to B48), the robust signature (pilot C3, held-out test D1; post hoc D1b, without responder calls at any step), the coverage with missed responders (L2; post hoc L2b, L2c), Figure 2D split by position (post hoc B50, B51), the bootstrap over plates of the held-out test (post hoc B52), the identifiability map of every drug (M1; Supplementary Data 1 from M1b) and the hits in a user's gene list (M2; post hoc M2b, M2c) |
| `aim2_mixseq.ipynb` | Download and first look at MIX-Seq (C0, C4); robust signature, replication D2 |
| `aim2_emeraldbay.ipynb` | Download and pseudobulks of EmeraldBay (E0 to E2); robust signature, replication D3; post hoc coverage analysis D3b |
| `aim2_plate13_rerun.ipynb`, `aim2_plate13_min8.ipynb` | Sensitivity analysis: the same analyses with the DMSO labels of plate 13 swapped (B11/B12 and H11/H12), at thresholds 5 and 8; not used for the reported values |

`notebooks/fig1b_inert_size.csv` lists the inert cytokines and their response sizes from the companion paper (its Figure 1B); `aim2_parse_shared_well_effect.ipynb` and `aim2_model_real_data.ipynb` read it.

Main-text figures and tables (folders under `results/cache/`):

| Figure | Notebook (cell) | Output file |
|---|---|---|
| 1 | `scripts/fig1_problem.py` (panel a, schematic; panel b, panel B of Figure S15 unchanged) | `fig1_problem.png` |
| 2 | `aim2_released_labels` (cell headed "Figure 4") | `aim2_tahoe_all_plates.png` in `aim2_released_min8/` |
| 3 | `aim2_released_labels` (B30c) | `drug_position_graph_released.png` |
| Table 1 | `aim2_parse_shared_well_effect`, `aim2_tahoe_shared_well_effect`, `aim2_released_labels` (B32) | |
| Table 2 | `aim2_baselines` | |
| Table 3 | `aim2_released_labels` (D1), `aim2_mixseq` (D2), `aim2_emeraldbay` (D3) | |
| Table 4 | `aim2_extend_analysis` (B20, pre-specified test) and `aim2_released_labels` (B21c) | |
| Table 5 | `aim2_released_labels` (B30c) | `table3_graph_released.csv` |

Cell headings such as "Figure 3" or "Figure 4" and file names such as `table3_graph_released.csv` keep the numbers of an earlier draft; the tables here give the current numbers.

Supplementary figures:

| Figure | Notebook | Output file |
|---|---|---|
| S1 | `aim2_parse_shared_well_effect` | `aim2_shared_well_effect.png`, `aim2_testD_robustness.png` |
| S2 | `aim2_parse_shared_well_effect`, `aim2_tahoe_shared_well_effect` | `aim2_parse_ambient_check.png`, `aim2_tahoe_ambient_check.png` |
| S3 | `aim2_model_simulation_v2` | `aim2_model_simulation_v2.png` |
| S4 | `aim2_model_simulation` | `aim2_model_simulation.png` |
| S5 | `aim2_model_simulation_v2` | `simulation_v3_misspecified.png` |
| S6 | `aim2_model_simulation_v2`, `aim2_model_real_data` | `aim2_calibration.png`, `aim2_two_part_calibration_variants.png` |
| S7 | `aim2_baselines` (B7, after B1 to B6) | `aim2_baselines.png` |
| S8 | `aim2_model_real_data` | `real_data.png` |
| S9 | `aim2_baselines` | `leakage_theory.png` |
| S10 | `aim2_extend_analysis` | `aim2_op3_tests.png` |
| S11 | `aim2_extend_analysis` (nine-plate option in the first cells, threshold 5) | `aim2_tahoe_nine_plates.png` |
| S12 | `aim2_released_labels` (B23c) | `variance_test.png` in `aim2_released_var5/` |
| S13 | `aim2_extend_analysis` (B26) | `min_controls_sensitivity.png` |
| S14 | `aim2_released_labels` (B39) | `layout_greedy.png` in `aim2_released_min8/` |
| S15 | `aim2_released_labels` (B32) | `aim2_tahoe_shared_well_effect.png` |
| S16 | schematic of a toy layout | `aim2_graph_toy.png` |
| S17 | `aim2_released_labels` (cell headed "Figure 3"; panels B to D from `aim2_model_real_data`) | `independent_tests_released.png` |

Supplementary tables come from the same notebooks; Table S28 (sensitivity to the responder calling rule) is cell B44 in `aim2_released_labels.ipynb` (`table_S28_calling_rule.csv` in `aim2_released_min8/`), and Table S31 is cells B43 in `aim2_baselines.ipynb`. Tables S33 to S35 are the shrinkage estimators (B47, B48 in `aim2_released_labels.ipynb`; B49 in `aim2_extend_analysis.ipynb`); S36 and S37 are C3, D1 and D1b (`aim2_released_labels.ipynb`); S38 is D2 (`aim2_mixseq.ipynb`); S39 is D3 and D3b (`aim2_emeraldbay.ipynb`); S41 is L1 (`aim2_extend_analysis.ipynb`); S42 is L2, L2b and L2c (`aim2_released_labels.ipynb`, after B40); S43 is B50 and B51, S44 is B52, S46 is M2, M2b and M2c, and S47 and Supplementary Data 1 are M1 and M1b (all `aim2_released_labels.ipynb`); S45 is P1 and P1b (`aim2_extend_analysis.ipynb`). The drug–position graph of OP3 (Supplementary Note S1.7) is cell B45 at the end of `aim2_extend_analysis.ipynb`; it reads only the OP3 pseudobulk cache written by cell A0 and writes `op3_graph_summary.csv` to `results/cache/aim2_op3_graph/`.

**Mixed model and scVI.** Cells B1 to B7 at the end of `aim2_baselines.ipynb` add two baselines to Table 2: a linear mixed model with the well as a random effect (B1, B2) and scVI with the well as batch (B3 to B6), and redraw Figure S7 (B7). scVI runs in a separate Python environment that has `scvi-tools` (the paper used scvi-tools 1.4.2 with Python 3.11); set `SCVI_PY` in B3 to its Python. The fits run on a GPU if one is available (21 fits, about 3 minutes) and otherwise on the CPU (several hours).

**Single-cell Harmony2 and scVI (Table S31).** Cells C1 to C3 (B43) at the end of `aim2_baselines.ipynb`, run after B6 in the same kernel. C1 takes up to 150 random cells of each (well, line) entry of Tahoe plates 6 and 14 from the h5ad files; C2 fits Harmony2 (`harmonypy` 2.1.0, installed by the cell into the scVI environment) and scVI on single cells, with the well as batch, for the full plates and for the halves of the pair tests (28 fits, about one hour on a GPU; rerun the cell to resume); C3 scores the corrected cells with the Tahoe checks of Table 2 and writes `table_single_cell_harmony2_scvi.csv`.

**Threshold for internal controls.** The Tahoe-100M threshold was raised from five to eight by a sensitivity analysis fixed in advance (B26, tag `prespec-min-controls`). The reported values come from `aim2_released_labels.ipynb`, which writes to `results/cache/aim2_released_min8/` (threshold 8) and `results/cache/aim2_released_var5/` (variance test, threshold 5); the pre-specified held-out test (B20) and the variance test stay at five, as specified.

**Labels of plate 13.** The released Tahoe-100M metadata place the DMSO wells of plate 13 at B11 and B12 (H11 and H12 on the other 13 plates), and every link between the drugs and DMSO in the drug–position graph runs through this plate. A DMSO score suggested that the two pairs might be swapped, but it is confounded with position, and checks that do not depend on position did not decide between the two readings. All reported values use the released labels; the swap is a sensitivity analysis (`aim2_plate13_rerun.ipynb`, `aim2_plate13_min8.ipynb`; Supplementary Methods). Question to the data providers: https://huggingface.co/datasets/tahoebio/Tahoe-100M/discussions/10.



### ComBat example

`scripts/combat_singular_design_mre.py` shows that `scanpy.pp.combat` with a categorical covariate leaves the well effect in Tahoe-100M plate 6. With the same covariate encoded as k − 1 numeric columns (a full-rank design for the same model) it is removed. Input: `data/combat_mre_plate6.npz`.

```
python scripts/combat_singular_design_mre.py
```

## Package

The estimators and the layout check of the paper are also available as a small Python package, `iwc` (17 tests with pytest on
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
Y_rb, info = iwc.correct(Y, ref, method="robust", B=info["B"])          # robust version: no responder calls (slopes optional)

# Is a layout able to separate a shared drug response from the position? (edges = one per well)
iwc.summarize_layout([("drugA", "B3"), ("drugA", "C5"), ("DMSO", "C5")], ref_keys={"DMSO"})
```

| Function | What it does |
|---|---|
| `well_mean` | Leave-one-out mean of the other cell types of the well, removed with slope one |
| `discover_responders` | Responder calls within each unit, refined with a low-rank well effect |
| `signature`, `flag`, `correct` | Signature from the other non-responders, per-gene slopes; entries with too few internal controls are flagged |
| `robust_signature` (`correct(..., method="robust")`) | Robust version without responder calls: leave-one-out Huber signature over all cell types of the well, with its variance; (well, gene) values with too many outlying cell types are left uncorrected and flagged |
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
| MIX-Seq (McFarland et al. 2020) | figshare, downloaded by cell C0 of `aim2_mixseq.ipynb` |
| EmeraldBay | HuggingFace `tahoebio/EmeraldBay` (CC-BY-4.0), downloaded by cell E0 of `aim2_emeraldbay.ipynb` |

## Requirements

Python 3.12. Exact versions used for the paper are in `requirements.txt`.

```
pip install -r requirements.txt
```

Related package: [donorvar](https://github.com/Ghazal-Ghajari/plate-perturbation-confounders) (companion paper).

## Pre-specification

The pre-specified test on Tahoe plates 4, 5 and 7 to 9 was fixed before it was run: commit `02bcb19` (26 October 2026, 21:05), tagged [`prespecification`](../../tree/prespecification). The same files were sent by e-mail to a co-author before the new plates were processed. The rule for the minimum number of internal controls is commit `1bc2550` (tag `prespec-min-controls`), and the rerun of the headline numbers commit `608b24b` (tag `recompute-threshold8`). Later tests (B48, B49, C2, C3, D1 to D3, L1, L2, P1, M1, M2) are in the folder `prespecified/`, each uploaded before it was run; the criteria in its header are the record (exceptions, all stated in the paper: the first shrinkage test, B47, was uploaded after its run, and a few criteria were adjusted on simulated data before the real run). Table S24 of the paper lists every analysis that was or was not specified in advance; the variance test was specified in the thesis proposal (criterion quoted in the Supplementary Methods).

## Citation

Please cite the paper above (details to be added on publication) and this repository (`CITATION.cff`, release v0.1.0). An archived copy with a DOI will be on Zenodo before publication.

## License

MIT (see `LICENSE`).
