# C2. Feasibility of inference after responder calls by count splitting, with bias-aware bounds for missed responders.
#
# PURPOSE (not a test). This cell measures only how WIDE the bounds would be. It looks at no test outcome (no
# agreement, genotype AUROC or coverage), so it does not spend any data that a later pre-specified test would use.
# Decision fixed before running (upload this file to GitHub first):
#   GO (build the method, pre-specify its tests, target Biostatistics) if, for entries with >= 8 controls,
#     (1) MPAS program score: median bias bound <= 1 x its standard error, and
#         median bias bound <= 0.5 x the median |MPAS response| of responder entries in MAPK-drug wells; and
#     (2) response size (norm over genes): median bias bound <= 0.5 x the median norm of responder entries.
#   Otherwise NO-GO: drop this path and submit to AOAS with the reframing.
#   Per-gene bounds are reported but are not part of the decision (expected to be too wide).
#
# METHOD.
#   Split: each count of the raw pseudobulk is sent to fold A with probability EPS (binomial thinning; independent
#     folds under a Poisson model; overdispersion makes them only approximately independent).
#   Fold A: responders called with the notebook's own rule (discover: low-rank model, median + 3 MAD).
#   Fold B: within-well signature with the fold-A masks (m_signature); response = corrected entry minus the mean of
#     the corrected DMSO wells of the line; variance from Proposition 3 (i) with fold-B noise estimates.
#   Missed responders: for each control j of an entry, its fold-A response r_j gives Q_j = sum_g r_jg^2 / v_jg
#     (v from fold A, calibrated per line so that the median Q of non-responders equals G). Over the n0 controls of
#     the entry, a one-sided 95% upper bound for the sum of their non-centralities is
#       L_U = max(0, sum Q - n0 G) + 1.645 sqrt(2 n0 G + 4 max(0, sum Q - n0 G)),
#     and the mean missed response then has norm (in units s_g, the fold-A noise sd) at most sqrt(L_U / n0)
#     (Cauchy-Schwarz). Bias of entry c = -b_c * tau_bar_M (Proposition 3 iii), so its worst case is
#       per gene g:      |b_cg| s_g sqrt(L_U / n0)                      (all of the norm in one gene)
#       program w:       || w * b_c * s ||_2 sqrt(L_U / n0)
#       response norm:   max_g |b_cg| sqrt(L_U / n0)  (in s units, compared with responder norms in s units).
#   Genes: the 2,000 with the highest minimum mean CPM over lines (full data, as in the paper), plus any MPAS
#   gene not among them. Plates 1 to 3.
#
# Run in aim2_extend_analysis.ipynb after: the thread-limit cell, the setup cell (import ...), the functions cell
# (def fit_shared ...; needs discover, m_signature). No other cell is needed. About 2-5 minutes.
import os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

t0 = time.time()
assert "discover" in globals() and "m_signature" in globals(), "run the setup and functions cells first"
PLATES_C2 = ["plate1", "plate2", "plate3"]
EPS, Z, NG, MINC_LINE = 0.5, 1.645, 2000, 30
rng = np.random.default_rng(SEED + 52)
MPAS = ["PHLDA1", "SPRY2", "SPRY4", "DUSP4", "DUSP6", "CCND1", "EPHA2", "EPHA4", "ETV4", "ETV5"]
MAPK_DRUGS = ["trametinib", "cobimetinib", "binimetinib", "selumetinib", "mirdametinib", "adagrasib", "sotorasib",
              "divarasib", "vemurafenib", "dabrafenib", "encorafenib"]
wm = pd.read_csv(TAHOE_MAP_INFERRED)
wm["sample"] = wm["sample"].astype(str)


def fold_tensor(Xc, lib, samples, lines, si, li, rows_s, rows_l):
    cpm = Xc / np.maximum(lib, 1)[:, None] * 1e6
    Y = np.full((1, len(samples), len(lines), Xc.shape[1]), np.nan, np.float32)
    Y[0, rows_s, rows_l] = np.log2(cpm + 1)
    return Y


def noise_stats(info, ref):
    """sigma2 per line and gene, and its mean over lines, from non-responder entries of treated wells (>= 8 others)."""
    Y0, ok, B, P, n_other = info["Y0"][0], info["ok"][0], info["B"], info["P"][0], info["n_other"][0]
    C, G = B.shape
    s_line, n_line = np.zeros((C, G)), np.zeros(C)
    for k in np.where(~ref)[0]:
        for a in np.where(ok[k] & (n_other[k] >= 8))[0]:
            e2 = (Y0[k, a] - B[a] * P[k, a]) ** 2 / (1 + B[a] ** 2 / n_other[k, a])
            s_line[a] += e2; n_line[a] += 1
    sig_c = s_line / np.maximum(n_line, 1)[:, None]
    sig_bar = s_line.sum(0) / max(n_line.sum(), 1)
    return sig_c, sig_bar


def responses(Y1, info, ref, sig_c, sig_bar):
    """Response = corrected entry minus mean of corrected DMSO wells; and its variance (Proposition 3 i)."""
    B, n_other = info["B"], info["n_other"][0]
    K, C, G = Y1[0].shape
    R = np.full((K, C, G), np.nan); V = np.full((K, C, G), np.nan)
    rw = np.where(ref)[0]
    for c in range(C):
        obs_r = [r for r in rw if not np.isnan(Y1[0, r, c, 0]) and n_other[r, c] > 0]
        if not obs_r:
            continue
        ref_mean = np.mean([Y1[0, r, c] for r in obs_r], 0)
        ref_var = sum(sig_c[c] + B[c] ** 2 * sig_bar / n_other[r, c] for r in obs_r) / len(obs_r) ** 2
        for k in np.where(~ref)[0]:
            if np.isnan(Y1[0, k, c, 0]) or n_other[k, c] == 0:
                continue
            R[k, c] = Y1[0, k, c] - ref_mean
            V[k, c] = sig_c[c] + B[c] ** 2 * sig_bar / n_other[k, c] + ref_var
    return R, V


rows = []
for p in PLATES_C2:
    b = ad.read_h5ad(os.path.join(TAHOE_PB_DIR, f"pseudobulk_{p}.h5ad"))
    ob = b.obs.copy()
    ob["sample"], ob["line"] = ob["sample"].astype(str), ob["line"].astype(str)
    mp = wm[wm.plate == p].drop_duplicates("sample").set_index("sample")
    ob["drug"] = ob["sample"].map(mp.drug).astype(str)
    good = ob.n_cells.values >= MINC_LINE
    cov = ob[good].groupby("line")["sample"].nunique() / ob["sample"].nunique()
    lines = sorted(cov.index[cov >= 0.8])
    keep = good & ob.line.isin(lines).values
    X = sp.csr_matrix(b.X)[np.where(keep)[0]]
    obk = ob[keep].reset_index(drop=True)
    lib = np.asarray(X.sum(1)).ravel()
    cpm = sp.diags(1e6 / np.maximum(lib, 1)) @ X
    mean_l = np.vstack([np.asarray(cpm[np.where(obk.line.values == l)[0]].mean(0)).ravel() for l in lines])
    tg = np.argsort(-mean_l.min(0))[:NG]
    vn = np.asarray(b.var_names).astype(str)
    extra = [i for i in np.where(np.isin(vn, MPAS))[0] if i not in set(tg)]   # MPAS genes always included
    tg = np.concatenate([tg, np.array(extra, int)])
    genes = np.asarray(b.var_names)[tg]
    Xs = X[:, tg].toarray().astype(np.int64)
    # binomial thinning; library of fold A = thinned selected genes + thinned rest
    XA = rng.binomial(Xs, EPS); XB = Xs - XA
    rest = np.maximum(lib.astype(np.int64) - Xs.sum(1), 0)
    libA = XA.sum(1) + rng.binomial(rest, EPS); libB = lib - libA
    samples = sorted(obk["sample"].unique())
    si, li = {s: i for i, s in enumerate(samples)}, {l: i for i, l in enumerate(lines)}
    rs, rl = obk["sample"].map(si).values, obk.line.map(li).values
    YA = fold_tensor(XA, libA, samples, lines, si, li, rs, rl)
    YB = fold_tensor(XB, libB, samples, lines, si, li, rs, rl)
    drug_s = np.array([str(mp.drug.get(s, "")) for s in samples])
    ref = np.array(["dmso" in d.lower() for d in drug_s])
    REFp = ref[None]
    # fold A: responders and fold-A responses (for the missed-responder bound)
    nrA = discover(YA, REFp)
    Y1A, infA = m_signature(YA, nrA)
    sA_c, sA_bar = noise_stats(infA, ref)
    RA, VA = responses(Y1A, infA, ref, sA_c, sA_bar)
    Q = np.nansum(RA ** 2 / VA, -1)                                   # [K, C]
    Q[np.isnan(RA[..., 0])] = np.nan
    G = len(tg)
    okA = infA["ok"][0]
    for c in range(len(lines)):                                       # calibrate: median Q of non-responders = G
        m = okA[:, c] & ~ref & ~np.isnan(Q[:, c])
        if m.sum() >= 5:
            Q[:, c] *= G / np.median(Q[m, c])
    s_g = np.sqrt(np.nanmean(VA.reshape(-1, G), 0))                   # fold-A noise sd per gene
    # fold B: correction with fold-A masks, responses and standard errors
    Y1B, infB = m_signature(YB, nrA)
    sB_c, sB_bar = noise_stats(infB, ref)
    RB, VB = responses(Y1B, infB, ref, sB_c, sB_bar)
    Bb, n_oth = infB["B"], infB["n_other"][0]
    mpas_idx = np.array([i for i, g in enumerate(genes) if g in MPAS])
    for k in np.where(~ref)[0]:
        ctrl = np.where(okA[k])[0]
        mapk = any(x in drug_s[k].lower() for x in MAPK_DRUGS)
        for c in range(len(lines)):
            if np.isnan(RB[k, c, 0]):
                continue
            J = ctrl[ctrl != c]
            n0 = len(J)
            if n0 < 2 or np.isnan(Q[k, J]).any():
                continue
            ex = max(0.0, float(np.nansum(Q[k, J])) - n0 * G)
            LU = ex + Z * np.sqrt(2 * n0 * G + 4 * ex)
            rad = np.sqrt(LU / n0)                                       # bound on ||tau_bar_M / s||
            se = np.sqrt(VB[k, c])
            bias_gene = np.abs(Bb[c]) * s_g * rad
            norm_s = float(np.sqrt(max(0.0, np.sum(RB[k, c] ** 2 / s_g ** 2) - np.sum(VB[k, c] / s_g ** 2))))
            rec = dict(plate=p, k=k, c=c, n0=n0, responder=not bool(nrA[0, k, c]), mapk=mapk,
                       gene_ratio=float(np.median(bias_gene / se)), gene_bias=float(np.median(bias_gene)),
                       gene_se=float(np.median(se)), norm_bound=float(np.max(np.abs(Bb[c])) * rad), norm=norm_s)
            if len(mpas_idx) >= 5:
                w = np.zeros(G); w[mpas_idx] = 1 / len(mpas_idx)
                rec.update(mpas_bound=float(np.sqrt(np.sum((w * Bb[c] * s_g) ** 2)) * rad),
                           mpas_se=float(np.sqrt(np.sum(w ** 2 * VB[k, c]))), mpas_resp=float(abs(w @ RB[k, c])))
            rows.append(rec)
    print(f"{p}: {len(lines)} lines, {len(samples)} wells, MPAS genes in the 2,000: {len(mpas_idx)}, "
          f"fold-A responders {(~nrA[0][~ref]).mean():.1%} | {time.time()-t0:.0f}s", flush=True)

F = pd.DataFrame(rows)
F["n0_bin"] = pd.cut(F.n0, [1, 7, 19, 1000], labels=["2-7", "8-19", ">=20"])
print("\nPer gene (not part of the decision): median over entries of the median over genes")
print(F.groupby("n0_bin", observed=True)[["gene_se", "gene_bias", "gene_ratio"]].median().round(3).to_string())
E = F[F.n0 >= 8]
resp = E[E.responder]
print(f"\nEntries with >= 8 controls: {len(E)} ({int(E.responder.sum())} responders)")
norm_med = resp.norm.median()
print(f"Response norm (s units): median bound {E.norm_bound.median():.2f} | median responder norm {norm_med:.2f} | "
      f"ratio {E.norm_bound.median() / norm_med:.2f}")
ok2 = E.norm_bound.median() <= 0.5 * norm_med
ok1 = False
if "mpas_bound" in E:
    rm = resp[resp.mapk]
    mr = rm.mpas_resp.median() if len(rm) else np.nan
    print(f"MPAS score: median bound {E.mpas_bound.median():.4f} | median SE {E.mpas_se.median():.4f} | "
          f"median |response| of responders in MAPK-drug wells {mr:.4f} ({len(rm)} entries)")
    ok1 = bool(E.mpas_bound.median() <= E.mpas_se.median() and E.mpas_bound.median() <= 0.5 * mr)
print(f"\nCondition 1 (MPAS): {'met' if ok1 else 'not met'} | Condition 2 (norm): {'met' if ok2 else 'not met'}")
print("DECISION:", "GO (count-splitting inference, Biostatistics)" if ok1 and ok2 else "NO-GO (AOAS with reframing)")
OUTC2 = os.path.join(OUT_DIR, "C2_feasibility"); os.makedirs(OUTC2, exist_ok=True)
F.to_csv(os.path.join(OUTC2, "C2_entries.csv"), index=False)
print(f"Saved {OUTC2}/C2_entries.csv | {time.time()-t0:.0f}s")
