# L2. Coverage of the intervals of Proposition 4 when the masks miss responders (pre-specified; upload to GitHub
# prespecified/ BEFORE running).
#
# Question: the intervals were checked only on DMSO-minus-DMSO differences. Proposition 4(iii) says that a missed
# responder among the controls of an entry biases it by -b * tau_M (tau_M: sum of the missed responses / n0). Does
# that formula predict how much the coverage of the other lines of the well falls?
#
# Design: the plates and wells of the semi-synthetic benchmark B40 (same generator for plates and wells; whose recovery
# errors have been seen, coverage never computed), new draws of the injected lines and profiles (SEED + 92).
# In each well, n = 3, 10 or 24 non-responding lines get a real responder profile from another plate, a different one
# per line (line-specific) or one for all (shared). The masks are those of the original run ("stale" masks: the
# injected lines stay controls, so every injection is a missed responder, as in T1a of D1); flags and threshold as in
# the original run. Scored entries: the observed, unflagged, NOT injected non-responders of these wells.
#   Estimate: contrast to the mean of the DMSO wells of the corrected entry (within-well signature estimator).
#   Interval (Proposition 4(v)): +-1.96 sqrt(var), var = s2_c + B_c^2 s2 / n0 for the entry plus the same for the DMSO
#   entries averaged (divided by their number squared); s2_c per line and s2 per gene from leave-one-out residuals of
#   controls in wells with >= 21 controls of the ORIGINAL run of the same plate (as in B47).
#   Coverage: share of genes with |estimate| <= 1.96 se (truth taken as the original response, about 0; the drop
#   between the original and the injected run cancels any small original response).
#   Bias genes: per entry, the 100 genes with the largest |delta|, delta = -B_c * tau_M, tau_M = sum over its injected
#   controls of their added profiles / n0.
#   Predicted coverage per gene: Phi(1.96 - delta/se) - Phi(-1.96 - delta/se); predicted drop = 0.95 - its mean.
#   Observed drop = coverage in the original run - coverage in the injected run, same entries, same genes.
# Criteria (fixed before the run), on the 100 bias genes:
#   Q1  In each of the six settings (2 kinds x 3 n), |median observed drop - median predicted drop|
#       <= max(0.03, 0.15 x median predicted drop). (The relative part was set on simulated data before any real
#       run: there the slopes refitted on contaminated controls make the formula overpredict large drops a little.)
#   Q2  Over wells (median over the scored entries of a well; all settings pooled), Spearman(predicted, observed) >= 0.5.
# Descriptive: drops over all genes; the same with responders called again on the injected data (real masks: share
#   of injected lines missed, and the drop for wells with at least one miss); coverage of the original run.
# Overall: the bias of missed responders is predictable from Proposition 4(iii) if Q1 and Q2 are both met.
#
# Run in aim2_released_labels.ipynb after the Tahoe run (cell with RUN, METHODS_T), as B40. About 10 to 20 min.
import os, re, time
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

t0b = time.time()
N_LINES = [3, 10, 24]
KINDS = ["line-specific", "shared"]
N_PLATES, N_WELLS, N_TOP = 3, 7, 100
MINC = MIN_CONTROLS["tahoe"]
print("MIN_CONTROLS tahoe =", MINC)
PLS = sorted(TAH, key=lambda s: int(re.sub(r"\D", "", s)))

# ---- same plates and wells as B40 (same generator, same order of draws)
rng40 = np.random.default_rng(SEED + 40)
POOL = {}
for q in PLS:
    out, nr, info, fl = RUN[q]
    R = contrast(out["signature"], TAH[q]["ref"])[0]
    resp = ~nr[0] & ~fl[0] & ~np.isnan(R[..., 0])
    resp[TAH[q]["ref"][0]] = False
    for k, c in zip(*np.where(resp)):
        POOL.setdefault(c, []).append((q, R[k, c]))
ALLP = [(q, v) for c in POOL for q, v in POOL[c]]


def eligible(p):
    out, nr, info, fl = RUN[p]
    obs = ~np.isnan(TAH[p]["Y"][0, :, :, 0])
    ok = nr[0] & ~fl[0] & obs
    return [k for k in range(ok.shape[0]) if not TAH[p]["ref"][0, k] and ok[k].sum() >= 30]


cand_pl = [p for p in PLS if len(eligible(p)) >= N_WELLS]
PLATES = list(rng40.choice(cand_pl, min(N_PLATES, len(cand_pl)), replace=False))
WELLS = {p: sorted(rng40.choice(eligible(p), N_WELLS, replace=False)) for p in PLATES}
print("plates:", PLATES, "| wells:", {p: [TAH[p]["well"][k] for k in WELLS[p]] for p in PLATES})
rng = np.random.default_rng(SEED + 92)


def donor(c, p_exclude):
    cand = [v for q, v in POOL.get(c, []) if q != p_exclude] or [v for q, v in ALLP if q != p_exclude]
    return cand[rng.integers(len(cand))]


def noise(info, ref):
    """s2 per line and gene, and s2 per gene, from leave-one-out residuals of controls (wells with >= 21 controls)."""
    Y0, ok, B = info["Y0"][0], info["ok"][0].astype(bool), info["B"]
    s_line = np.zeros(B.shape); n_line = np.zeros(B.shape[0]); s_all = 0.0; n_all = 0
    for k in range(Y0.shape[0]):
        ctrl = np.where(ok[k])[0]
        if ref[k] or len(ctrl) < 21:
            continue
        tot = Y0[k, ctrl].sum(0); m_ = len(ctrl) - 1
        for a in ctrl:
            e2 = (Y0[k, a] - B[a] * (tot - Y0[k, a]) / m_) ** 2 / (1 + B[a] ** 2 / m_)
            s_line[a] += e2; n_line[a] += 1; s_all = s_all + e2; n_all += 1
    return s_line / np.maximum(n_line, 1)[:, None], s_all / max(n_all, 1)


def est_and_se(Y1f, info, ref, s_line, s2):
    """Contrast to the DMSO mean and its standard error, per entry and gene (Proposition 4(v))."""
    B = info["B"]; n0 = np.maximum(info["n_other"][0], 1)              # [K, C]
    var = s_line[None] + (B[None] ** 2) * s2[None, None] / n0[..., None]  # [K, C, G]
    dm = np.where(ref)[0]
    est = Y1f[0] - np.nanmean(Y1f[0, dm], 0)[None]
    vd = np.nansum(np.where(np.isnan(Y1f[0, dm]), 0, var[dm]), 0) / np.maximum((~np.isnan(Y1f[0, dm, :, 0])).sum(0), 1)[:, None] ** 2
    return est, np.sqrt(var + vd[None])


rows = []
for p in PLATES:
    T = TAH[p]; ref = T["ref"][0]
    out0, nr0, info0, fl0 = RUN[p]
    s_line, s2 = noise(info0, ref)
    Y1o, info_o = m_signature(T["Y"], nr0)
    Y1o, flo = flag(Y1o, info_o, MINC)
    est0, se0 = est_and_se(Y1o, info_o, ref, s_line, s2)
    obs = ~np.isnan(T["Y"][0, :, :, 0])
    for kind in KINDS:
        for n in N_LINES:
            Y = T["Y"].copy(); inj = {}
            for k in WELLS[p]:
                ok = np.where(nr0[0, k] & ~fl0[0, k] & obs[k])[0]
                lines = rng.choice(ok, n, replace=False)
                shared = donor(lines[0], p)
                for c in lines:
                    d = shared if kind == "shared" else donor(c, p)
                    Y[0, k, c] += d; inj[(k, c)] = d
            for masks in ("stale", "real"):
                nr_use = nr0 if masks == "stale" else discover(Y, T["ref"])
                Y1, info1 = m_signature(Y, nr_use)
                Y1, fl1 = flag(Y1, info1, MINC)
                est1, se1 = est_and_se(Y1, info1, ref, s_line, s2)
                for k in WELLS[p]:
                    ctrl = np.where(info1["ok"][0, k])[0]
                    missed = [c for c in ctrl if (k, c) in inj]
                    for c in np.where(obs[k])[0]:
                        if (k, c) in inj or not nr0[0, k, c] or np.isnan(est0[k, c, 0]) or np.isnan(est1[k, c, 0]):
                            continue
                        n0 = max(len([j for j in ctrl if j != c]), 1)
                        tauM = sum(inj[(k, j)] for j in missed if j != c) / n0 if missed else np.zeros(est0.shape[-1])
                        delta = -info0["B"][c] * tauM
                        top = np.argsort(-np.abs(delta))[:N_TOP]
                        c0 = np.abs(est0[k, c]) <= 1.96 * se0[k, c]
                        c1 = np.abs(est1[k, c]) <= 1.96 * se1[k, c]
                        pr = norm.cdf(1.96 - delta / se0[k, c]) - norm.cdf(-1.96 - delta / se0[k, c])
                        rows.append(dict(plate=p, well=int(k), kind=kind, n=n, masks=masks, line=int(c),
                                         n_missed=len(missed), cov0_top=c0[top].mean(), cov1_top=c1[top].mean(),
                                         pred_drop_top=0.95 - pr[top].mean(), cov0_all=c0.mean(), cov1_all=c1.mean(),
                                         pred_drop_all=0.95 - pr.mean(),
                                         missed_share=np.mean([info1["ok"][0, kk, cc] for (kk, cc) in inj if kk == k])))
            print(f"{p} | {kind} | n = {n} | {time.time()-t0b:.0f}s", flush=True)

D = pd.DataFrame(rows)
D["obs_drop_top"] = D.cov0_top - D.cov1_top
D["obs_drop_all"] = D.cov0_all - D.cov1_all
OUTL2 = "results/cache/aim2_released_min8"; os.makedirs(OUTL2, exist_ok=True)
D.to_csv(os.path.join(OUTL2, "L2_coverage_missed.csv"), index=False)
S = D[D.masks == "stale"]
G = S.groupby(["kind", "n"])[["cov0_top", "cov1_top", "obs_drop_top", "pred_drop_top", "obs_drop_all", "pred_drop_all"]].median()
print("\nStale masks (every injection missed), 100 bias genes and all genes; medians over entries:")
print(G.round(3).to_string())
q1 = (G.obs_drop_top - G.pred_drop_top).abs()
tol = np.maximum(0.03, 0.15 * G.pred_drop_top)
Q1 = bool((q1 <= tol).all())
W = S.groupby(["plate", "well", "kind", "n"])[["obs_drop_top", "pred_drop_top"]].median()
rho = spearmanr(W.pred_drop_top, W.obs_drop_top)[0]
Q2 = bool(rho >= 0.5)
print(f"\nQ1 (|observed - predicted| <= max(0.03, 0.15 x predicted) in all six settings; worst ratio "
      f"{(q1 / tol).max():.2f}): {'PASS' if Q1 else 'FAIL'}")
print(f"Q2 (Spearman over {len(W)} well-settings >= 0.5): {rho:.2f} -> {'PASS' if Q2 else 'FAIL'}")
Rm = D[D.masks == "real"]
print("\nReal masks (descriptive): share of injected lines left as controls (missed), and drops in wells with >= 1 miss:")
print(Rm.groupby(["kind", "n"]).missed_share.median().round(3).to_string())
print(Rm[Rm.n_missed > 0].groupby(["kind", "n"])[["obs_drop_top", "pred_drop_top"]].median().round(3).to_string())
print(f"Original-run coverage of the scored entries (all genes): median {S.cov0_all.median():.3f}")
print("Overall:", "missed-responder bias PREDICTABLE from Prop 4(iii)" if (Q1 and Q2) else "NOT all criteria met",
      f"| {time.time()-t0b:.0f}s")
