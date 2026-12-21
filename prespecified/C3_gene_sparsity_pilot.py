# C3. Pilot for a robust (Huber) well signature: are responses sparse across cell lines, gene by gene?
#
# PURPOSE (descriptive, not a test). A robust estimate of the well signature s_k (one value per gene, across the
# ~47 lines of a well) needs, for each gene, only a minority of lines to depart from b_c * s_k. This cell measures,
# per well and gene, the fraction of lines that depart. It looks at no test outcome (no agreement, genotype AUROC or
# coverage) and uses only the nine exploratory plates (1-3, 6, 10-14); plates 4, 5 and 7-9 stay untouched for later.
# Decision fixed before running (upload this file to GitHub first):
#   For each well and gene, f = share of observed lines with |robust residual| > 3 noise SDs.
#   Flagged wells = treated wells with at most 8 non-responding lines (every entry has < 8 internal controls).
#   Genes that no line departs on are trivially sparse, so the decision uses only AFFECTED (well, gene) values,
#   those with f above the 99th percentile of f over the DMSO wells (genes x wells, all nine plates).
#   GO     if, pooled over the flagged wells, at least half of the affected (well, gene) values have f <= 0.30;
#   NO-GO  if at least half have f > 0.50;
#   otherwise AMBIGUOUS, treated as NO-GO (stop, submit to AOAS with the reframing).
#   (A response shared by all lines is absorbed into s and gives a small f; that is the paper's estimand.)
#   DMSO and unflagged treated wells are reported for comparison only.
#
# METHOD. Per well and gene, s is the weighted Huber M-estimate (k = 1.345) over the observed lines of
#   y_c = b_c * s + e_c, sd(e_c) = sigma_c, by 20 rounds of iteratively reweighted least squares, started at the
#   median of y_c / b_c. y = centered profiles Y0 and b = per-gene slopes B of the paper's run (RUN, threshold 8);
#   sigma_c per line and gene from the leave-one-out residuals of non-responders in unflagged treated wells of the
#   same plate. Robust residual z_c = (y_c - b_c s) / sigma_c. No responder masks enter the estimate of s.
#
# Run in aim2_released_labels.ipynb after Restore and the threshold-8 cell (TAH, RUN, OUT_DIR). About 1-3 minutes.
import os, time, re
import numpy as np
import pandas as pd

t0 = time.time()
assert "RUN" in globals() and "TAH" in globals(), "run Restore and the threshold-8 cell first"
DEV = ["plate1", "plate2", "plate3", "plate6", "plate10", "plate11", "plate12", "plate13", "plate14"]
HK, ZT, MINC, N_IT = 1.345, 3.0, 8, 20


def huber_signature(Yw, Bw, Sw):
    """Weighted Huber M-estimate of s (one value per gene) from lines Yw [C,G], slopes Bw, noise SDs Sw."""
    Bs = np.where(np.abs(Bw) > 0.2, Bw, np.sign(Bw) * 0.2 + (Bw == 0) * 0.2)
    s = np.median(Yw / Bs, 0)
    for _ in range(N_IT):
        r = (Yw - Bw * s) / Sw
        w = np.where(np.abs(r) <= HK, 1.0, HK / np.maximum(np.abs(r), 1e-12))
        a = w * Bw / Sw ** 2
        s = (a * Yw).sum(0) / np.maximum((a * Bw).sum(0), 1e-12)
    return s


rows, pooled = [], {"DMSO": [], "unflagged": [], "flagged": []}
for p in DEV:
    I = RUN[p][2]
    Y0, ok, B = I["Y0"][0], np.asarray(I["ok"][0], bool), I["B"]
    ref = np.asarray(TAH[p]["ref"][0], bool)
    obs = ~np.isnan(TAH[p]["Y"][0, :, :, 0])
    ok = ok & obs
    nok = ok.sum(1)
    C, G = B.shape
    # noise SD per line and gene: leave-one-out residuals of non-responders in unflagged treated wells
    s_line, n_line = np.zeros((C, G)), np.zeros(C)
    for k in np.where(~ref & (nok > MINC))[0]:
        ctrl = np.where(ok[k])[0]
        tot = Y0[k, ctrl].sum(0)
        m_ = len(ctrl) - 1
        for a in ctrl:
            e2 = (Y0[k, a] - B[a] * (tot - Y0[k, a]) / m_) ** 2 / (1 + B[a] ** 2 / m_)
            s_line[a] += e2; n_line[a] += 1
    sig = np.sqrt(s_line / np.maximum(n_line, 1)[:, None])
    sig = np.maximum(sig, np.nanmedian(sig) * 0.1)
    for k in range(Y0.shape[0]):
        lines = np.where(obs[k])[0]
        if len(lines) < 10:
            continue
        s = huber_signature(Y0[k, lines], B[lines], sig[lines])
        z = (Y0[k, lines] - B[lines] * s) / sig[lines]
        f = (np.abs(z) > ZT).mean(0)                                   # per gene
        cat = "DMSO" if ref[k] else ("flagged" if nok[k] <= MINC else "unflagged")
        pooled[cat].append(f)
        rows.append(dict(plate=p, well=str(TAH[p]["well"][k]), drug=str(TAH[p]["drug"][k]), category=cat,
                         lines=len(lines), non_responders=int(nok[k]), median_f=float(np.median(f)),
                         share_f_le_030=float((f <= 0.30).mean()), share_f_gt_050=float((f > 0.50).mean())))
    print(f"{p}: {Y0.shape[0]} wells, {int((~ref & (nok <= MINC)).sum())} flagged | {time.time()-t0:.0f}s", flush=True)

W = pd.DataFrame(rows)
print("\nPer category, pooled over wells and genes: share of (well, gene) values with f <= 0.30 and f > 0.50")
summ = {}
for cat, lst in pooled.items():
    if not lst:
        continue
    F = np.concatenate(lst)
    summ[cat] = dict(wells=len(lst), median_f=float(np.median(F)), f_le_030=float((F <= 0.30).mean()),
                     f_gt_050=float((F > 0.50).mean()), f_90th=float(np.quantile(F, 0.9)))
S = pd.DataFrame(summ).T
q99 = float(np.quantile(np.concatenate(pooled["DMSO"]), 0.99)) if pooled["DMSO"] else 0.0
for cat, lst in pooled.items():
    if not lst:
        continue
    F = np.concatenate(lst); A = F[F > q99]
    S.loc[cat, "affected_share"] = A.size / F.size
    S.loc[cat, "aff_f_le_030"] = float((A <= 0.30).mean()) if A.size else np.nan
    S.loc[cat, "aff_f_gt_050"] = float((A > 0.50).mean()) if A.size else np.nan
    S.loc[cat, "aff_median_f"] = float(np.median(A)) if A.size else np.nan
print(f"DMSO 99th percentile of f (threshold for 'affected'): {q99:.3f}")
print(S.round(3).to_string())
print("\nFlagged wells, one row each (median f over genes; shares of genes):")
print(W[W.category == "flagged"].sort_values("median_f", ascending=False)
      [["plate", "well", "drug", "non_responders", "median_f", "share_f_le_030", "share_f_gt_050"]]
      .round(3).to_string(index=False))
if "flagged" in summ:
    go = S.loc["flagged", "aff_f_le_030"] >= 0.5
    nogo = S.loc["flagged", "aff_f_gt_050"] >= 0.5
    print("\nDECISION:", "GO (pre-specify the robust estimator and its tests)" if go else
          ("NO-GO" if nogo else "AMBIGUOUS (treated as NO-GO)"))
OUT3 = os.path.join(OUT_DIR, "C3_sparsity"); os.makedirs(OUT3, exist_ok=True)
W.to_csv(os.path.join(OUT3, "C3_wells.csv"), index=False); S.to_csv(os.path.join(OUT3, "C3_summary.csv"))
print(f"Saved {OUT3} | {time.time()-t0:.0f}s")
