# B49. Hierarchical estimator s* on OP3 (data not used to build it). Same estimator as B47, no kappa.
#
# PRE-SPECIFIED BEFORE RUNNING (upload this file to GitHub BEFORE running it; the criteria below are the record):
#   Data. OP3 tensor of aim2_extend_analysis (Y3, INFO3 from run_all; 6 units = plate x donor, 96 wells, 5 cell
#     types). Internal controls of an entry = the other non-responding cell types of the well (at most 4), so OP3 is the
#     small-n setting that Proposition 3 is about. Slopes B and responder calls as in the paper (INFO3).
#   Estimator. s* = m + w (s_int - m), w_g = V_g / (V_g + sigma2_g / n); m = t_hat[pos] + g_hat[compound@dose] from the
#     two-stage fit on the 5 OTHER units (signatures of wells with >= 2 controls, positions with >= 3 wells, DMSO g = 0).
#     sigma2_g (one control) from treated wells with >= 3 controls of the other units. V_g from the out-of-unit errors of
#     the other units (wells with >= 3 controls, noise sigma2/n removed), separately for DMSO wells (V_ref, prior = t)
#     and treated wells (V_trt). Fallbacks as in B47 (t only, or 0, with the signature variance V_s).
#     Posterior variance P_g = V_g (sigma2_g/n) / (V_g + sigma2_g/n).
#   Test A (primary; DMSO wells, no drug response, so no missed responders). Each control cell type of a DMSO well with
#     >= 4 controls is the target in turn; n in {1, 2, 3} controls are drawn from the others. Because the target is
#     the same for both estimators, its noise cancels in the difference: gain = mean over genes of
#     (y - B s_int)^2 - (y - B s*)^2, predicted gain = mean over genes of B^2 (sigma2/n - P).
#     Criterion A1: mean gain > 0 at every n. Criterion A2: observed / predicted gain in [0.75, 1.33] at every n.
#   Test C (primary; DMSO wells). For every pair of DMSO wells of a unit and every cell type observed and a control in
#     both: z = (x_i - x_j) / sqrt(2 sigma2_c + B^2 (P_i + P_j)), x = y - B s*, with sigma2_c (per cell type and gene)
#     from the non-responder entries of treated wells with >= 3 controls of the SAME unit. Criterion C: share of
#     |z| <= 1.96 in [0.93, 0.97], with all controls and with n = 1 random control.
#   Test D (primary; treated wells with >= 2 controls; conservative for s*, as in B48). Each control in turn is held
#     out; estimate from the other N - 1; error = mean over genes of (y - B est)^2. Criterion D: mean error of
#     s* < mean error of within-well over wells.
#   Descriptive: hyper-parameters and the implied weight on the internal mean at n = 1..4; treated entries flagged at
#     2 controls that s* can correct; Test D by N.
#   Known limitation stated in advance: B and the responder calls were fitted on all 6 units (as in the paper).
#
# Run in aim2_extend_analysis.ipynb after the OP3 cells (pseudobulk, layout, tensor, run_all: Y3, INFO3, REF3, KEY3,
# W3, UNITS, CT3, present, SEED, OUT_DIR). About 1 minute.
import os, time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

t0 = time.time()
assert all(x in globals() for x in ["INFO3", "Y3", "REF3", "KEY3", "W3", "UNITS", "CT3", "present"]), \
    "run the OP3 cells of aim2_extend_analysis first"
Y0_3 = np.asarray(INFO3["Y0"], np.float64)
OBS3 = ~np.isnan(Y3[..., 0])
OK3 = np.asarray(INFO3["ok"], bool) & OBS3
B3 = np.asarray(INFO3["B"], np.float64)
D_, K_, C_, G_ = Y0_3.shape
MINPOS, LAM, MINSIG, MINV = 3, 1.0, 2, 3
N_A = [1, 2, 3]
rng = np.random.default_rng(SEED + 49)
KEYS = KEY3.astype(str)
REFKEYS = set(KEYS[REF3])
nctl = OK3.sum(-1)                                                   # controls per well [D, K]

# ---------- per-unit statistics ----------
S_sig = np.full((D_, K_, G_), np.nan)
SIG = {}
for d in range(D_):
    s_sum, s_n = np.zeros(G_), 0
    c_sum, c_n = np.zeros((C_, G_)), np.zeros(C_)
    for k in range(K_):
        if not present[d, k]:
            continue
        ctrl = np.where(OK3[d, k])[0]
        if len(ctrl) >= MINSIG:
            S_sig[d, k] = Y0_3[d, k, ctrl].mean(0)
        if REF3[d, k] or len(ctrl) < 3:
            continue
        tot = Y0_3[d, k, ctrl].sum(0)
        for a in ctrl:
            m_ = len(ctrl) - 1
            e2 = (Y0_3[d, k, a] - B3[a] * (tot - Y0_3[d, k, a]) / m_) ** 2 / (1 + B3[a] ** 2 / m_)
            s_sum += e2; s_n += 1; c_sum[a] += e2; c_n[a] += 1
    SIG[d] = dict(s=s_sum, n=s_n, ct=c_sum / np.maximum(c_n, 1)[:, None], ct_n=c_n)


def als(X, dk, pk, n_iter=30):
    du, di = np.unique(dk, return_inverse=True)
    pu, pi = np.unique(pk, return_inverse=True)
    is_ref = np.isin(du, list(REFKEYS))
    nd = np.bincount(di, minlength=len(du))[:, None]
    npos = np.bincount(pi, minlength=len(pu))[:, None]
    g, t = np.zeros((len(du), X.shape[1])), np.zeros((len(pu), X.shape[1]))
    for _ in range(n_iter):
        g = np.zeros_like(g); np.add.at(g, di, X - t[pi]); g /= nd + LAM; g[is_ref] = 0
        t = np.zeros_like(t); np.add.at(t, pi, X - g[di]); t /= npos + LAM
    return dict(zip(du, g)), dict(zip(pu, t)), dict(zip(pu, npos[:, 0]))


def fit_without(d):
    X, dk, pk = [], [], []
    for q in range(D_):
        if q == d:
            continue
        for k in range(K_):
            if not np.isnan(S_sig[q, k, 0]):
                X.append(S_sig[q, k]); dk.append(KEYS[q, k]); pk.append(W3[k])
    return als(np.stack(X), np.array(dk), np.array(pk))


MODEL3 = {d: fit_without(d) for d in range(D_)}
print(f"leave-one-unit-out two-stage fits | {time.time()-t0:.0f}s", flush=True)

ERR3 = {}
for d in range(D_):
    g, t, npos = MODEL3[d]
    acc = {c_: dict(e2=np.zeros(G_), s2=np.zeros(G_), inv_n=0.0, cnt=0) for c_ in ("ref", "trt")}
    for k in range(K_):
        w = W3[k]
        if not present[d, k] or nctl[d, k] < MINV or npos.get(w, 0) < MINPOS or KEYS[d, k] not in g:
            continue
        a_ = acc["ref" if REF3[d, k] else "trt"]
        a_["e2"] += (S_sig[d, k] - t[w] - g[KEYS[d, k]]) ** 2
        a_["s2"] += S_sig[d, k] ** 2; a_["inv_n"] += 1 / nctl[d, k]; a_["cnt"] += 1
    ERR3[d] = acc


def hyper3(d):
    oth = [q for q in range(D_) if q != d]
    sig2 = sum(SIG[q]["s"] for q in oth) / sum(SIG[q]["n"] for q in oth)
    out = {"sig2": sig2}
    for c_ in ("ref", "trt"):
        cnt = sum(ERR3[q][c_]["cnt"] for q in oth)
        inv = sum(ERR3[q][c_]["inv_n"] for q in oth) / max(cnt, 1)
        out["V_" + c_] = np.maximum(sum(ERR3[q][c_]["e2"] for q in oth) / max(cnt, 1) - sig2 * inv, 1e-6)
        out["Vs_" + c_] = np.maximum(sum(ERR3[q][c_]["s2"] for q in oth) / max(cnt, 1) - sig2 * inv, 1e-6)
        out["cnt_" + c_] = cnt
    return out


HYP3 = {d: hyper3(d) for d in range(D_)}


def prior3(d, k):
    g, t, npos = MODEL3[d]
    h = HYP3[d]; c_ = "ref" if REF3[d, k] else "trt"
    w, key = W3[k], KEYS[d, k]
    if npos.get(w, 0) >= MINPOS and key in g:
        return t[w] + g[key], h["V_" + c_]
    if npos.get(w, 0) >= MINPOS:
        return t[w], h["Vs_" + c_]
    return np.zeros(G_), h["Vs_" + c_]


def s_star3(d, m, Vp, s_int, n):
    if n == 0:
        return m, Vp
    q = HYP3[d]["sig2"] / n
    return m + Vp / (Vp + q) * (s_int - m), Vp * q / (Vp + q)


H = pd.DataFrame({UNITS[d]: {"sigma2": HYP3[d]["sig2"].mean(), "V_ref": HYP3[d]["V_ref"].mean(),
                             "V_trt": HYP3[d]["V_trt"].mean(), "wells_ref": HYP3[d]["cnt_ref"],
                             "wells_trt": HYP3[d]["cnt_trt"]} for d in range(D_)}).T
print("\nHyper-parameters (mean over genes), each without its own unit:")
print(H.round(4).to_string())
wt = {f"n={n}": float(np.mean([(HYP3[d]["V_trt"] / (HYP3[d]["V_trt"] + HYP3[d]["sig2"] / n)).mean()
                               for d in range(D_)])) for n in (1, 2, 3, 4)}
print("Mean weight on the internal mean, treated wells:", {k_: round(v, 3) for k_, v in wt.items()})

# ---------------- Test A: DMSO wells, gain of s* over the internal mean ----------------
rowsA = []
for d in range(D_):
    sig2 = HYP3[d]["sig2"]
    for k in np.where(REF3[d] & present[d])[0]:
        ctrl = np.where(OK3[d, k])[0]
        if len(ctrl) < 4:
            continue
        m, Vp = prior3(d, k)
        for a in ctrl:
            others = ctrl[ctrl != a]
            y, b = Y0_3[d, k, a], B3[a]
            for n in N_A:
                use = rng.choice(others, n, replace=False)
                s_int = Y0_3[d, k, use].mean(0)
                ss, P = s_star3(d, m, Vp, s_int, n)
                rowsA.append(dict(unit=UNITS[d], k=k, n=n,
                                  gain=float(((y - b * s_int) ** 2 - (y - b * ss) ** 2).mean()),
                                  pred=float((b ** 2 * (sig2 / n - P)).mean())))
A3 = pd.DataFrame(rowsA).groupby("n")[["gain", "pred"]].mean()
A3["ratio"] = A3.gain / A3.pred
A3["entries"] = pd.DataFrame(rowsA).groupby("n").size()
print(f"\nTest A (DMSO wells, {pd.DataFrame(rowsA).drop_duplicates(['unit', 'k']).shape[0]} wells): "
      "gain of s* over the internal mean (mean over genes)")
print(A3.round(5).to_string())
A1 = bool((A3.gain > 0).all())
A2 = bool(((A3.ratio >= 0.75) & (A3.ratio <= 1.33)).all())
print(f"  A1 (gain > 0 at every n): {'PASS' if A1 else 'FAIL'}")
print(f"  A2 (observed / predicted gain in [0.75, 1.33] at every n): {'PASS' if A2 else 'FAIL'}")

# ---------------- Test C: coverage on DMSO minus DMSO ----------------
cov, cov_i = {"all": [], "n=1": []}, {"all": [], "n=1": []}
for d in range(D_):
    sig2 = HYP3[d]["sig2"]; sct = SIG[d]["ct"]
    dm = np.where(REF3[d] & present[d])[0]
    for ii in range(len(dm)):
        for jj in range(ii + 1, len(dm)):
            k1, k2 = dm[ii], dm[jj]
            for c in range(C_):
                if not (OK3[d, k1, c] and OK3[d, k2, c]) or SIG[d]["ct_n"][c] < 5:
                    continue
                for mode in ("all", "n=1"):
                    xs, vs, xi, vi, okm = [], [], [], [], True
                    for k in (k1, k2):
                        ctrl = np.array([x for x in np.where(OK3[d, k])[0] if x != c])
                        if len(ctrl) == 0:
                            okm = False; break
                        if mode == "n=1":
                            ctrl = rng.choice(ctrl, 1, replace=False)
                        n = len(ctrl)
                        m, Vp = prior3(d, k)
                        s_int = Y0_3[d, k, ctrl].mean(0)
                        ss, P = s_star3(d, m, Vp, s_int, n)
                        xs.append(Y0_3[d, k, c] - B3[c] * ss); vs.append(sct[c] + B3[c] ** 2 * P)
                        xi.append(Y0_3[d, k, c] - B3[c] * s_int); vi.append(sct[c] + B3[c] ** 2 * sig2 / n)
                    if not okm:
                        continue
                    z = (xs[0] - xs[1]) / np.sqrt(vs[0] + vs[1])
                    zi = (xi[0] - xi[1]) / np.sqrt(vi[0] + vi[1])
                    cov[mode].append(np.mean(np.abs(z) <= 1.96)); cov_i[mode].append(np.mean(np.abs(zi) <= 1.96))
C3 = pd.DataFrame({"s*": {k_: np.mean(v) for k_, v in cov.items()},
                   "within-well": {k_: np.mean(v) for k_, v in cov_i.items()},
                   "pairs x cell types": {k_: len(v) for k_, v in cov.items()}})
print("\nTest C: share of genes with |z| <= 1.96 on DMSO minus DMSO (nominal 0.95)")
print(C3.round(3).to_string())
C_ok = bool(all(0.93 <= np.mean(v) <= 0.97 for v in cov.values()))
print(f"  C (s* coverage in [0.93, 0.97] with all controls and with n = 1): {'PASS' if C_ok else 'FAIL'}")

# ---------------- Test D: treated wells, leave-one-control-out ----------------
rowsD = []
for d in range(D_):
    for k in np.where(~REF3[d] & present[d])[0]:
        ctrl = np.where(OK3[d, k])[0]
        N = len(ctrl)
        if N < 2:
            continue
        m, Vp = prior3(d, k)
        tot = Y0_3[d, k, ctrl].sum(0)
        e = {"within-well": 0.0, "s*": 0.0, "outside only (n = 0)": 0.0}
        for a in ctrl:
            s_int = (tot - Y0_3[d, k, a]) / (N - 1)
            est = {"within-well": s_int, "s*": s_star3(d, m, Vp, s_int, N - 1)[0], "outside only (n = 0)": m}
            for name, v in est.items():
                e[name] += float(((Y0_3[d, k, a] - B3[a] * v) ** 2).mean()) / N
        rowsD.append(dict(unit=UNITS[d], k=k, N=N, **e))
D3 = pd.DataFrame(rowsD)
MD3 = ["within-well", "s*", "outside only (n = 0)"]
TD3 = D3.groupby("N")[MD3].mean(); TD3["wells"] = D3.groupby("N").size()
TD3.loc["all"] = list(D3[MD3].mean()) + [len(D3)]
print(f"\nTest D (treated wells with >= 2 controls, {len(D3)} wells): leave-one-control-out error per gene")
print(TD3.round(5).to_string())
D_ok = bool(D3["s*"].mean() < D3["within-well"].mean())
if len(D3) > 5:
    print(f"  s* better than within-well in {(D3['s*'] < D3['within-well']).mean():.0%} of wells | "
          f"Wilcoxon p = {wilcoxon(D3['s*'], D3['within-well']).pvalue:.2g}")
print(f"  D (mean error of s* < within-well): {'PASS' if D_ok else 'FAIL'}")

# ---------------- descriptive: entries flagged at 2 that s* can correct ----------------
trt = (~REF3 & present)[..., None] & OBS3
n_other = nctl[..., None] - OK3.astype(int)
fl2 = trt & (n_other < 2)
print(f"\nTreated entries flagged at 2 controls: {int(fl2.sum())} of {int(trt.sum())} ({fl2.sum() / trt.sum():.1%}); "
      f"with 1 control: {int((fl2 & (n_other == 1)).sum())}, with none: {int((fl2 & (n_other == 0)).sum())}. "
      "s* gives each of them an estimate and a variance.")

print(f"\nSummary: A1 {'PASS' if A1 else 'FAIL'} | A2 {'PASS' if A2 else 'FAIL'} | C {'PASS' if C_ok else 'FAIL'} | "
      f"D {'PASS' if D_ok else 'FAIL'}")
OUT49 = os.path.join(OUT_DIR, "B49_op3")
os.makedirs(OUT49, exist_ok=True)
H.to_csv(os.path.join(OUT49, "B49_hyper.csv")); A3.to_csv(os.path.join(OUT49, "B49_testA.csv"))
C3.to_csv(os.path.join(OUT49, "B49_testC.csv")); TD3.to_csv(os.path.join(OUT49, "B49_testD.csv"))
print(f"Saved B49_*.csv in {OUT49} | {time.time()-t0:.0f}s")
