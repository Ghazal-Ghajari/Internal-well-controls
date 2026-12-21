# B47. Hierarchical (precision-weighted) internal-well-control estimator: implementation and tests.
#
# PRE-SPECIFIED BEFORE RUNNING (commit this cell to git BEFORE running it; the criteria below are the record):
#   Estimator. For entry (well k, line c) on plate p, the well signature is estimated as
#       s* = m + w (s_int - m),   w_g = V_g / (V_g + sigma2_g / n),
#   where s_int is the mean of the n other internal controls (n = 0 allowed), m = t_hat[pos] + g_hat[drug] is the
#   two-stage prediction fitted WITHOUT plate p (positions with >= 3 wells), V_g the error variance of that prediction
#   and sigma2_g the noise variance of one control, both estimated WITHOUT plate p. Where the drug is not seen on
#   other plates, or the position has < 3 wells, the prior falls back (t only, or 0) with prior variance V_s,g (the
#   signature variance). Corrected entry: x - B_c * s*. Posterior variance of s*: P_g = V_g (sigma2_g/n)/(V_g + sigma2_g/n)
#   (P_g = V_g when n = 0). Entry variance: sigma2_c,g + B_c,g^2 P_g. Same estimand as the within-well estimator
#   (cell-autonomous response); nothing is flagged.
#   Test A (primary; all 14 plates). Wells with >= 41 internal controls: 20 controls are held out as the target
#     signature; from the rest, n in {1, 2, 3, 5, 8} are drawn. Error = mean over genes of (estimate - target)^2,
#     minus the noise of the target (sigma2_g / 20). Criterion A1: mean error of s* < mean error of s_int at every n.
#     Criterion A2: mean error of s* within a factor of 1.33 of its prediction, mean over genes of V sigma2/n/(V+sigma2/n),
#     at every n.
#   Test C (primary; all 14 plates). DMSO well 1 minus DMSO well 2, per line and gene (true difference 0), each
#     corrected with s*; z = difference / sqrt(sum of the two entry variances); sigma2_c,g estimated on the same plate
#     from non-responder entries of treated wells (>= 21 controls). Criterion C: share of |z| <= 1.96 in [0.93, 0.97],
#     with all controls and with n = 2 random controls per entry.
#   Test B (secondary; plates 6 and 14). The prior m of BOTH plates is fitted without plates 6 AND 14, so no
#     signature of the partner plate enters (otherwise g of the same drug at the same position would be pooled into
#     both plates and inflate agreement). Lines called responders on both plates: agreement (Pearson, treated-well
#     median reference), split by entries flagged at 8 on either plate or not. Methods, in two estimands:
#       cell-autonomous: within-well (flagged left uncorrected); s*; outside only (x - B m, i.e. n = 0);
#       shared response kept: g+t as in the paper (unflagged: within-well + B g_hat; flagged: x - B t_hat);
#                             s* + B g_hat; pooling baseline (uncorrected + B g_hat).
#     Criterion B: s* + B g_hat >= g+t on the flagged entries, and >= g+t - 0.01 on the unflagged entries.
#     Same positions on both plates inflate every agreement here; read it with that in mind.
#   Descriptive: V (out-of-plate prediction error, noise removed) by number of internal controls of the well and by
#     the number of wells of the drug on other plates, to see whether one V per gene is adequate.
#   Descriptive (no criterion): same-well similarity of two non-responding lines corrected from disjoint control sets
#     (Test A wells), within-well vs s*; s* keeps a shared part (1 - w)(s - m) by construction.
#
# Run in aim2_released_labels.ipynb after Restore, the threshold-8 cell and B19c (TAH, RUN, KEY, REF_KEYS, SEED,
# OUT_DIR). Not needed: the RUN cell (Y0, masks and slopes do not depend on the threshold). About 5-15 minutes.
t0 = time.time()
import re, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PL = sorted(TAH, key=lambda s: int(re.sub(r"\D", "", s)))
PA, PB = "plate6", "plate14"
MINC_GRAPH, MINPOS, LAM = 8, 3, 1.0
N_TEST = [1, 2, 3, 5, 8]
N_HELD = 20
rng = np.random.default_rng(SEED + 47)


def pear(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def parts(p):
    I = RUN[p][2]
    return I["Y0"][0], I["ok"][0].astype(bool), I["B"], np.asarray(TAH[p]["ref"][0], bool), \
        ~np.isnan(TAH[p]["Y"][0, :, :, 0])


# ---------- per-plate sufficient statistics (so that every quantity can leave the target plate out) ----------
STAT = {}
for p in PL:
    Y0, ok, B, ref, obs = parts(p)
    n = ok.sum(1)
    S = (Y0 * ok[..., None]).sum(1) / np.maximum(n, 1)[:, None]
    s_sig, n_sig = 0.0, 0                       # sum over control entries of sigma2 estimates (per gene)
    s_line = np.zeros(B.shape); n_line = np.zeros(B.shape[0])   # per line (same plate; for Test C)
    for k in range(len(S)):
        if ref[k] or n[k] < 21:
            continue
        ctrl = np.where(ok[k])[0]
        tot = Y0[k, ctrl].sum(0)
        for a in ctrl:
            m_ = len(ctrl) - 1
            e2 = (Y0[k, a] - B[a] * (tot - Y0[k, a]) / m_) ** 2 / (1 + B[a] ** 2 / m_)
            s_sig = s_sig + e2; n_sig += 1
            s_line[a] += e2; n_line[a] += 1
    S8 = S.copy(); S8[n < MINC_GRAPH] = np.nan
    STAT[p] = dict(S=S8, n=n, s_sig=s_sig, n_sig=n_sig,
                   sig_line=s_line / np.maximum(n_line, 1)[:, None], n_line=n_line)
print(f"statistics per plate | {time.time()-t0:.0f}s", flush=True)


def als(X, dk, pk, n_iter=30):
    du, di = np.unique(dk, return_inverse=True)
    pu, pi = np.unique(pk, return_inverse=True)
    is_ref = np.isin(du, list(REF_KEYS))
    nd = np.bincount(di, minlength=len(du))[:, None]
    npos = np.bincount(pi, minlength=len(pu))[:, None]
    g, t = np.zeros((len(du), X.shape[1])), np.zeros((len(pu), X.shape[1]))
    for _ in range(n_iter):
        g = np.zeros_like(g); np.add.at(g, di, X - t[pi]); g /= nd + LAM; g[is_ref] = 0
        t = np.zeros_like(t); np.add.at(t, pi, X - g[di]); t /= npos + LAM
    return dict(zip(du, g)), dict(zip(pu, t)), dict(zip(pu, npos[:, 0])), dict(zip(du, nd[:, 0]))


def fit_without(p, also=()):
    X, dk, pk = [], [], []
    for q in PL:
        if q == p or q in also:
            continue
        S = STAT[q]["S"]
        for j in range(len(S)):
            if not np.isnan(S[j, 0]):
                X.append(S[j]); dk.append(str(KEY[q][j])); pk.append(str(TAH[q]["well"][j]))
    return als(np.stack(X), np.array(dk), np.array(pk))


MODEL = {p: fit_without(p) for p in PL}
MODEL_B = fit_without(PA, also=(PB,))                 # for Test B: neither plate 6 nor 14
print(f"leave-one-plate-out two-stage fits | {time.time()-t0:.0f}s", flush=True)

# out-of-plate prediction errors (wells >= 20 controls), per plate, for V_g (each plate predicted by its own model)
ERR = {}
VROWS = []
for p in PL:
    g, t, npos, ndrug = MODEL[p]
    S, n = STAT[p]["S"], STAT[p]["n"]
    Y0p, okp = RUN[p][2]["Y0"][0], RUN[p][2]["ok"][0].astype(bool)
    nall = okp.sum(1)
    Sall = (Y0p * okp[..., None]).sum(1) / np.maximum(nall, 1)[:, None]
    ref = np.asarray(TAH[p]["ref"][0], bool)
    e2, inv_n, s2, cnt = 0.0, 0.0, 0.0, 0
    for k in range(len(S)):
        key, w = str(KEY[p][k]), str(TAH[p]["well"][k])
        if ref[k] or np.isnan(S[k, 0]) or n[k] < 20 or npos.get(w, 0) < MINPOS or key not in g:
            continue
        e2 = e2 + (S[k] - t[w] - g[key]) ** 2; s2 = s2 + S[k] ** 2; inv_n += 1 / n[k]; cnt += 1
    ERR[p] = dict(e2=e2, s2=s2, inv_n=inv_n, cnt=cnt)
    for k in range(len(Sall)):                        # descriptive: every well with >= 1 control
        key, w = str(KEY[p][k]), str(TAH[p]["well"][k])
        if ref[k] or nall[k] < 1 or npos.get(w, 0) < MINPOS or key not in g:
            continue
        VROWS.append(dict(plate=p, n=int(nall[k]), drug_wells=int(ndrug[key]), pos_wells=int(npos[w]),
                          e2=(Sall[k] - t[w] - g[key]) ** 2))


def hyper(p):
    """sigma2_g, V_g (prediction error) and V_s,g (signature variance), all without plate p."""
    oth = [q for q in PL if q != p]
    sig2 = sum(STAT[q]["s_sig"] for q in oth) / sum(STAT[q]["n_sig"] for q in oth)
    cnt = sum(ERR[q]["cnt"] for q in oth)
    mean_inv_n = sum(ERR[q]["inv_n"] for q in oth) / cnt
    V = np.maximum(sum(ERR[q]["e2"] for q in oth) / cnt - sig2 * mean_inv_n, 1e-6)
    Vs = np.maximum(sum(ERR[q]["s2"] for q in oth) / cnt - sig2 * mean_inv_n, 1e-6)
    return sig2, V, Vs


HYP = {p: hyper(p) for p in PL}

# descriptive: is one V per gene adequate? (V = mean e2 - sigma2 / n, per bin; sigma2 over all plates)
sig2_all = sum(STAT[q]["s_sig"] for q in PL) / sum(STAT[q]["n_sig"] for q in PL)
VR = pd.DataFrame([{k_: v for k_, v in r.items() if k_ != "e2"} for r in VROWS])
E2 = np.stack([r["e2"] for r in VROWS])
VR["V_hat"] = E2.mean(1) - (sig2_all[None, :] / VR.n.values[:, None]).mean(1)
VR["n_bin"] = pd.cut(VR.n, [0, 4, 9, 19, 1000], labels=["1-4", "5-9", "10-19", ">=20"])
VR["drug_bin"] = pd.cut(VR.drug_wells, [0, 1, 3, 10, 1000], labels=["1", "2-3", "4-10", ">10"])
print("\nDescriptive: out-of-plate prediction error V (mean over genes, noise removed)")
print(VR.groupby("n_bin", observed=True).V_hat.agg(["mean", "median", "count"]).round(4).to_string())
print(VR.groupby("drug_bin", observed=True).V_hat.agg(["mean", "median", "count"]).round(4).to_string())


def prior(p, k, model=None):
    g, t, npos, _ = MODEL[p] if model is None else model
    sig2, V, Vs = HYP[p]
    key, w = str(KEY[p][k]), str(TAH[p]["well"][k])
    if npos.get(w, 0) >= MINPOS and key in g:
        return t[w] + g[key], V
    if npos.get(w, 0) >= MINPOS:
        return t[w], Vs
    return np.zeros_like(V), Vs


def s_star(p, m, Vp, s_int, n):
    sig2 = HYP[p][0]
    if n == 0:
        return m, Vp
    q = sig2 / n
    w = Vp / (Vp + q)
    return m + w * (s_int - m), Vp * q / (Vp + q)


# ---------------- Test A: error of the signature against 20 held-out controls ----------------
rowsA, techA = [], []
for p in PL:
    Y0, ok, B, ref, obs = parts(p)
    sig2 = HYP[p][0]
    for k in range(Y0.shape[0]):
        ctrl = np.where(ok[k])[0]
        if ref[k] or len(ctrl) < 2 * N_HELD + 1:
            continue
        m, Vp = prior(p, k)
        perm = rng.permutation(ctrl)
        held, pool = perm[:N_HELD], perm[N_HELD:]
        target = Y0[k, held].mean(0)
        for nn in N_TEST:
            s_int = Y0[k, pool[:nn]].mean(0)
            ss, Pg = s_star(p, m, Vp, s_int, nn)
            rowsA.append(dict(plate=p, n=nn,
                              err_int=float(((s_int - target) ** 2).mean() - (sig2 / N_HELD).mean()),
                              err_star=float(((ss - target) ** 2).mean() - (sig2 / N_HELD).mean()),
                              pred_int=float((sig2 / nn).mean()), pred_star=float(Pg.mean())))
        # descriptive: two lines a, b of the pool, each corrected from its own disjoint n controls
        if len(pool) >= 2 + 2 * max(N_TEST):
            a, b = pool[:2]
            rest = pool[2:]
            for nn in N_TEST:
                ca, cb = rest[:nn], rest[nn:2 * nn]
                xa_i = Y0[k, a] - B[a] * Y0[k, ca].mean(0); xb_i = Y0[k, b] - B[b] * Y0[k, cb].mean(0)
                sa, _ = s_star(p, m, Vp, Y0[k, ca].mean(0), nn); sb, _ = s_star(p, m, Vp, Y0[k, cb].mean(0), nn)
                techA.append(dict(n=nn, within=spearmanr(xa_i, xb_i)[0],
                                  star=spearmanr(Y0[k, a] - B[a] * sa, Y0[k, b] - B[b] * sb)[0]))
A = pd.DataFrame(rowsA).groupby("n")[["err_int", "err_star", "pred_int", "pred_star"]].mean()
A["ratio_star_obs_pred"] = A.err_star / A.pred_star
print(f"\nTest A ({len(rowsA) // len(N_TEST)} wells): mean squared error per gene of the well signature")
print(A.round(5).to_string())
A1 = bool((A.err_star < A.err_int).all())
A2 = bool(((A.ratio_star_obs_pred >= 1 / 1.33) & (A.ratio_star_obs_pred <= 1.33)).all())
print(f"  A1 (s* better than internal mean at every n): {'PASS' if A1 else 'FAIL'}")
print(f"  A2 (s* error within x1.33 of prediction at every n): {'PASS' if A2 else 'FAIL'}")
TA_ = pd.DataFrame(techA).groupby("n")[["within", "star"]].median()
print("  descriptive: same-well similarity of two non-responding lines (median Spearman)")
print(TA_.round(3).to_string())

# ---------------- Test C: coverage on DMSO minus DMSO ----------------
cov = {"all": [], "n=2": []}
cov_int = {"all": [], "n=2": []}
for p in PL:
    Y0, ok, B, ref, obs = parts(p)
    sig_line = STAT[p]["sig_line"]
    dm = np.where(ref)[0]
    if len(dm) != 2:
        continue
    k1, k2 = dm
    for c in range(Y0.shape[1]):
        if not (obs[k1, c] and obs[k2, c]) or STAT[p]["n_line"][c] < 5:
            continue
        for mode in ("all", "n=2"):
            xs, vs, xi, vi = [], [], [], []
            for k in (k1, k2):
                ctrl = np.array([x for x in np.where(ok[k] & obs[k])[0] if x != c])
                if mode == "n=2":
                    ctrl = rng.choice(ctrl, 2, replace=False)
                nn = len(ctrl)
                m, Vp = prior(p, k)
                s_int = Y0[k, ctrl].mean(0)
                ss, Pg = s_star(p, m, Vp, s_int, nn)
                xs.append(Y0[k, c] - B[c] * ss); vs.append(sig_line[c] + B[c] ** 2 * Pg)
                xi.append(Y0[k, c] - B[c] * s_int); vi.append(sig_line[c] + B[c] ** 2 * HYP[p][0] / nn)
            z = (xs[0] - xs[1]) / np.sqrt(vs[0] + vs[1])
            zi = (xi[0] - xi[1]) / np.sqrt(vi[0] + vi[1])
            cov[mode].append(np.mean(np.abs(z) <= 1.96)); cov_int[mode].append(np.mean(np.abs(zi) <= 1.96))
C = pd.DataFrame({"s*": {m_: np.mean(v) for m_, v in cov.items()},
                  "within-well": {m_: np.mean(v) for m_, v in cov_int.items()},
                  "lines x plates": {m_: len(v) for m_, v in cov.items()}})
print("\nTest C: share of genes with |z| <= 1.96 on DMSO minus DMSO (nominal 0.95)")
print(C.round(3).to_string())
C_ok = bool(all(0.93 <= np.mean(v) <= 0.97 for v in cov.values()))
print(f"  C (s* coverage in [0.93, 0.97] with all controls and with n = 2): {'PASS' if C_ok else 'FAIL'}")

# ---------------- Test B: plates 6 and 14, responders on both, flagged vs unflagged ----------------
MINC8 = 8


def corrected(p, method):
    Y0, ok, B, ref, obs = parts(p)
    g, t, npos, _ = MODEL_B
    out = np.full_like(Y0, np.nan)
    nctrl = np.zeros(ok.shape, int)
    for k in range(Y0.shape[0]):
        if ref[k]:
            continue
        m, Vp = prior(p, k, MODEL_B)
        w = str(TAH[p]["well"][k])
        gk = g.get(str(KEY[p][k]), 0.0)
        for c in np.where(obs[k])[0]:
            ctrl = np.array([x for x in np.where(ok[k] & obs[k])[0] if x != c])
            nn = len(ctrl); nctrl[k, c] = nn
            s_int = Y0[k, ctrl].mean(0) if nn else 0.0
            if method == "uncorrected":
                out[k, c] = Y0[k, c]
            elif method == "within-well (flags at 8)":
                out[k, c] = Y0[k, c] - B[c] * s_int if nn >= MINC8 else Y0[k, c]
            elif method == "g+t (paper)":
                if nn >= MINC8:
                    out[k, c] = Y0[k, c] - B[c] * s_int + B[c] * gk
                else:
                    out[k, c] = Y0[k, c] - B[c] * t[w] if npos.get(w, 0) >= MINPOS else Y0[k, c]
            elif method == "s*":
                ss, _ = s_star(p, m, Vp, s_int, nn)
                out[k, c] = Y0[k, c] - B[c] * ss
            elif method == "s* + g":
                ss, _ = s_star(p, m, Vp, s_int, nn)
                out[k, c] = Y0[k, c] - B[c] * ss + B[c] * gk
            elif method == "outside only (n = 0)":
                out[k, c] = Y0[k, c] - B[c] * m
            elif method == "pool (uncorrected + g)":
                out[k, c] = Y0[k, c] + B[c] * gk
    return out - np.nanmedian(out[~ref], axis=0, keepdims=True), nctrl


TA, TB = TAH[PA], TAH[PB]
nrA, nrB = RUN[PA][1][0], RUN[PB][1][0]
pos_b = {(w, key): j for j, (w, key) in enumerate(zip(TB["well"], KEY[PB]))}
match = [(k, pos_b[(w, key)]) for k, (w, key) in enumerate(zip(TA["well"], KEY[PA]))
         if (w, key) in pos_b and not TA["ref"][0, k]]
METHODS = ["uncorrected", "within-well (flags at 8)", "s*", "outside only (n = 0)",
           "g+t (paper)", "s* + g", "pool (uncorrected + g)"]
CORR = {m_: (corrected(PA, m_), corrected(PB, m_)) for m_ in METHODS}
rowsB = []
for k, j in match:
    for c in range(nrA.shape[1]):
        a_, b_ = CORR["uncorrected"][0][0][k, c], CORR["uncorrected"][1][0][j, c]
        if np.isnan(a_[0]) or np.isnan(b_[0]) or nrA[k, c] or nrB[j, c]:
            continue
        nA_, nB_ = CORR["s*"][0][1][k, c], CORR["s*"][1][1][j, c]
        rec = dict(flagged=bool(nA_ < MINC8 or nB_ < MINC8))
        for m_ in METHODS:
            rec[m_] = pear(CORR[m_][0][0][k, c], CORR[m_][1][0][j, c])
        rowsB.append(rec)
BB = pd.DataFrame(rowsB)
SB = BB.groupby("flagged")[METHODS].median().T
SB.columns = ["unflagged" if not c else "flagged at 8" for c in SB.columns]
SB["all"] = BB[METHODS].median()
print(f"\nTest B: responders on both plates 6 and 14 ({BB.flagged.sum()} flagged, {(~BB.flagged).sum()} unflagged);"
      " median Pearson between plates")
print(SB.round(3).to_string())
if BB.flagged.any() and (~BB.flagged).any():
    B_ok = bool(SB.loc["s* + g", "flagged at 8"] >= SB.loc["g+t (paper)", "flagged at 8"]
                and SB.loc["s* + g", "unflagged"] >= SB.loc["g+t (paper)", "unflagged"] - 0.01)
    print(f"  B (s* + g >= g+t on flagged; >= g+t - 0.01 on unflagged): {'PASS' if B_ok else 'FAIL'}")
    print("  (pool = uncorrected + g: if s* + g does not beat it, any gain is borrowing across plates)")

A.to_csv(os.path.join(OUT_DIR, "B47_testA.csv")); TA_.to_csv(os.path.join(OUT_DIR, "B47_testA_similarity.csv"))
C.to_csv(os.path.join(OUT_DIR, "B47_testC.csv")); SB.to_csv(os.path.join(OUT_DIR, "B47_testB.csv"))
print(f"\nSaved B47_*.csv in {OUT_DIR} | {time.time()-t0:.0f}s")
