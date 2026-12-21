# D1. Robust (Huber) well signature without responder masks: pre-specified tests on the held-out plates.
#
# PRE-SPECIFIED BEFORE RUNNING (upload this file to GitHub BEFORE running it; the criteria below are the record).
# Background: C3 (pilot on the nine exploratory plates) met its GO rule narrowly (51.9% of affected well-gene values
#   with f <= 0.30 in flagged wells). This cell uses only plates 4, 5, 7, 8 and 9, which C3 did not touch. These
#   plates entered B47/B48 (other estimators, other outcomes) and the paper's held-out test; the robust estimator
#   has never been run on them.
# Estimator (no responder masks). Per plate: s0 = median over lines of y/b per well and gene; noise SD of line c and
#   gene g, sigma_cg = 1.4826 x median over wells of |y - b s0|. Per well and gene, s = weighted Huber M-estimate
#   (k = 1.345) over the observed lines of y_c = b_c s + e_c, sd(e_c) = sigma_c (20 IRLS rounds). Entry c is
#   corrected with the leave-one-out signature s^(-c) (exact for the final IRLS weights), x_c - b_c s^(-c), with
#   variance sigma_c^2 + b_c^2 V^(-c), V^(-c) = sum_{j!=c} a_j^2 sigma_j^2 / (sum_{j!=c} a_j b_j)^2, a_j = w_j b_j / sigma_j^2.
#   Flag rule: a (well, gene) is left uncorrected if f > 0.40, f = share of lines with |y_c - b_c s| / sigma_c > 3.
#   Slopes b are those of the paper's run (fitted on non-responders); they are not refitted.
# T1 (primary; semi-synthetic). Per plate, 10 treated wells with >= 30 non-responding lines (fixed seed). In each,
#   a share q in {0.1, 0.3, 0.5} of the observed lines is drawn among the non-responders and receives a real
#   responder profile of the SAME line from an exploratory plate (1-3, 6, 10-14; responder entries of wells with >= 20
#   controls, profile = y - b * mean of the other non-responders). Recovered response of an injected entry =
#   corrected entry in the modified well minus the same entry corrected by the same method in the original well, so
#   noise cancels and the error measures what the injected responses do to the signature (leak); relative error =
#   ||recovered - added|| / ||added||, median over entries, then over plates. The oracle mask leaks nothing by
#   construction and is shown only for reference; efficiency is reported separately (descriptive). Methods: robust; masked signature with
#   the paper's masks unchanged (injected lines stay controls: "stale"); masked signature with the injected lines
#   removed from the controls ("oracle"); well mean (all other lines, slopes b).
#   T1a: robust < stale at q = 0.1 and q = 0.3.   T1b: robust error <= 0.10 at q = 0.1 and <= 0.20 at q = 0.3.
#   q = 0.5 and a shared-profile variant (one profile for all injected lines) are descriptive.
# T2 (primary; technical). Two non-responding lines a, b of a well with >= 20 non-responders, each corrected with the
#   robust signature fitted WITHOUT both a and b; Spearman across genes; 300 pairs per plate; median per plate.
#   Criterion: median over the five plates <= 0.05. (Masked signature from the other non-responders: descriptive.)
# T3 (primary; calibration). DMSO well 1 minus DMSO well 2 per line, z = difference / sqrt(2 sigma_c^2 + b_c^2 (V_1 + V_2));
#   share of genes with |z| <= 1.96, mean over lines and plates. Criterion: in [0.93, 0.97].
# Descriptive: in wells flagged by the paper (<= 8 non-responders), the share of (entry, gene) values the robust
#   estimator corrects (f <= 0.40).
# Overall: the robust estimator is carried into the paper as a method only if T1a, T1b, T2 and T3 are all met;
#   otherwise it is reported as a negative result and the paper goes to AOAS with the reframing.
#
# Run in aim2_released_labels.ipynb after Restore and the threshold-8 cell (TAH, RUN, SEED, OUT_DIR). ~5-15 min.
import os, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

t0 = time.time()
assert "RUN" in globals() and "TAH" in globals(), "run Restore and the threshold-8 cell first"
HELD = ["plate4", "plate5", "plate7", "plate8", "plate9"]
DEVP = ["plate1", "plate2", "plate3", "plate6", "plate10", "plate11", "plate12", "plate13", "plate14"]
HK, ZT, FLAG_F, N_IT = 1.345, 3.0, 0.40, 20
QS = [0.1, 0.3, 0.5]
N_WELLS, N_PAIRS = 10, 300
rng = np.random.default_rng(SEED + 61)


def parts(p):
    I = RUN[p][2]
    obs = ~np.isnan(TAH[p]["Y"][0, :, :, 0])
    return (np.asarray(I["Y0"][0], float), np.asarray(I["ok"][0], bool) & obs, np.asarray(I["B"], float),
            np.asarray(TAH[p]["ref"][0], bool), obs)


def safe_b(B):
    return np.where(np.abs(B) > 0.2, B, np.where(B < 0, -0.2, 0.2))


def robust_sigma(Y0, B, obs):
    Yb = np.where(obs[..., None], Y0 / safe_b(B)[None], np.nan)
    s0 = np.nanmedian(Yb, 1)                                          # [K, G]
    r = np.where(obs[..., None], np.abs(Y0 - B[None] * s0[:, None]), np.nan)
    sig = 1.4826 * np.nanmedian(r, 0)                                  # [C, G]
    return np.maximum(sig, 0.1 * np.nanmedian(sig))


def huber(Yw, Bw, Sw):
    """Weighted Huber M-estimate of s over lines; returns s and final a_j = w_j b_j / sigma_j^2."""
    s = np.median(Yw / safe_b(Bw), 0)
    for _ in range(N_IT):
        r = (Yw - Bw * s) / Sw
        w = np.where(np.abs(r) <= HK, 1.0, HK / np.maximum(np.abs(r), 1e-12))
        a = w * Bw / Sw ** 2
        s = (a * Yw).sum(0) / np.maximum((a * Bw).sum(0), 1e-12)
    r = (Yw - Bw * s) / Sw
    w = np.where(np.abs(r) <= HK, 1.0, HK / np.maximum(np.abs(r), 1e-12))
    return s, w * Bw / Sw ** 2


def robust_correct(Yw, Bw, Sw):
    """Leave-one-out robust correction of every line of a well; returns corrected [n,G], variance of s^(-c), f [G]."""
    s, a = huber(Yw, Bw, Sw)
    den = (a * Bw).sum(0)
    num_var = (a ** 2 * Sw ** 2).sum(0)
    d_c = np.maximum(den[None] - a * Bw, 1e-12)
    s_loo = s[None] - a * (Yw - Bw * s[None]) / d_c                    # exact LOO for the final weights
    V = (num_var[None] - a ** 2 * Sw ** 2) / d_c ** 2
    f = (np.abs((Yw - Bw * s) / Sw) > ZT).mean(0)
    return Yw - Bw * s_loo, V, f


def masked_correct(Yw, Bw, ctrl):
    """Masked signature (mean of the other controls) for every line; ctrl boolean over the well's lines."""
    tot = Yw[ctrl].sum(0); n = ctrl.sum()
    out = np.empty_like(Yw)
    for i in range(len(Yw)):
        m = n - int(ctrl[i]); s = (tot - Yw[i] * ctrl[i]) / max(m, 1)
        out[i] = Yw[i] - Bw[i] * s
    return out


def wellmean_correct(Yw, Bw):
    tot = Yw.sum(0); n = len(Yw)
    return Yw - Bw * (tot[None] - Yw) / (n - 1)


# ---------- source profiles from the exploratory plates (line-specific) ----------
SRC = {}
for p in DEVP:
    Y0, ok, B, ref, obs = parts(p)
    for k in np.where(~ref & (ok.sum(1) >= 20))[0]:
        ctrl = np.where(ok[k])[0]; tot = Y0[k, ctrl].sum(0)
        for c in np.where(obs[k] & ~ok[k])[0]:
            SRC.setdefault(c, []).append(Y0[k, c] - B[c] * tot / len(ctrl))
print(f"source profiles: {sum(len(v) for v in SRC.values())} from {len(SRC)} lines | {time.time()-t0:.0f}s", flush=True)

rel = lambda est, tru: float(np.linalg.norm(est - tru) / max(np.linalg.norm(tru), 1e-12))
rowsT1, rowsT2, cov, flag_rows, EFF = [], [], [], [], []
for p in HELD:
    Y0, ok, B, ref, obs = parts(p)
    SIG = robust_sigma(Y0, B, obs)
    nok = ok.sum(1)
    # ---------------- T1: semi-synthetic ----------------
    cand = np.where(~ref & (nok >= 30))[0]
    for k in rng.choice(cand, min(N_WELLS, len(cand)), replace=False):
        L = np.where(obs[k])[0]
        Yw, Bw, Sw = Y0[k, L], B[L], SIG[L]
        ctrl = ok[k, L]
        base = {"robust": robust_correct(Yw, Bw, Sw)[0], "stale mask": masked_correct(Yw, Bw, ctrl),
                "well mean": wellmean_correct(Yw, Bw)}
        nr_idx = [i for i in np.where(ctrl)[0] if L[i] in SRC]
        for q in QS:
            m = int(round(q * len(L)))
            if m < 1 or m > len(nr_idx):
                continue
            inj = rng.choice(nr_idx, m, replace=False)
            for kind in ("line-specific", "shared"):
                add = np.zeros_like(Yw)
                if kind == "shared":
                    prof = SRC[L[inj[0]]][rng.integers(len(SRC[L[inj[0]]]))]
                for i in inj:
                    add[i] = prof if kind == "shared" else SRC[L[i]][rng.integers(len(SRC[L[i]]))]
                Ym = Yw + add
                ctrl_or = ctrl.copy(); ctrl_or[inj] = False
                mod = {"robust": robust_correct(Ym, Bw, Sw)[0], "stale mask": masked_correct(Ym, Bw, ctrl),
                       "oracle mask": masked_correct(Ym, Bw, ctrl_or), "well mean": wellmean_correct(Ym, Bw)}
                base_or = masked_correct(Yw, Bw, ctrl_or)
                for meth, Cm in mod.items():
                    B0 = base_or if meth == "oracle mask" else base[meth]
                    errs = [rel(Cm[i] - B0[i], add[i]) for i in inj]
                    others = [i for i in range(len(L)) if i not in set(inj)]
                    leak = float(np.median([np.linalg.norm(Cm[i] - B0[i]) for i in others]) /
                                 np.median([np.linalg.norm(add[i]) for i in inj])) if others else np.nan
                    rowsT1.append(dict(plate=p, well=int(k), q=q, kind=kind, method=meth,
                                       rel_error=float(np.median(errs)), leak_to_others=leak))
    # descriptive: efficiency, per-gene SD of the robust signature vs the masked mean, unflagged wells
    for k in np.where(~ref & (nok >= 20))[0][:20]:
        L = np.where(obs[k])[0]
        _, V, _ = robust_correct(Y0[k, L], B[L], SIG[L])
        sbar2 = (SIG[L[ok[k, L]]] ** 2).mean(0) / max(ok[k, L].sum() - 1, 1)
        EFF.append(float(np.median(np.sqrt(V.mean(0) / sbar2))))
    # ---------------- T2: technical, pairs excluded from their own signature ----------------
    wells2 = np.where(~ref & (nok >= 20))[0]
    vals_r, vals_m = [], []
    for _ in range(N_PAIRS):
        k = rng.choice(wells2)
        L = np.where(obs[k])[0]
        nrl = [i for i in range(len(L)) if ok[k, L[i]]]
        ia, ib = rng.choice(nrl, 2, replace=False)
        keep = np.array([i for i in range(len(L)) if i not in (ia, ib)])
        s, _ = huber(Y0[k, L[keep]], B[L[keep]], SIG[L[keep]])
        xa, xb = Y0[k, L[ia]] - B[L[ia]] * s, Y0[k, L[ib]] - B[L[ib]] * s
        vals_r.append(spearmanr(xa, xb)[0])
        cm = [i for i in nrl if i not in (ia, ib)]
        sm = Y0[k, L[cm]].mean(0)
        vals_m.append(spearmanr(Y0[k, L[ia]] - B[L[ia]] * sm, Y0[k, L[ib]] - B[L[ib]] * sm)[0])
    rowsT2.append(dict(plate=p, robust=float(np.median(vals_r)), masked=float(np.median(vals_m))))
    # ---------------- T3: DMSO minus DMSO coverage ----------------
    dm = np.where(ref)[0]
    if len(dm) == 2:
        res = {}
        for k in dm:
            L = np.where(obs[k])[0]
            Cw, V, _ = robust_correct(Y0[k, L], B[L], SIG[L])
            res[k] = {L[i]: (Cw[i], V[i]) for i in range(len(L))}
        for c in set(res[dm[0]]) & set(res[dm[1]]):
            (x1, v1), (x2, v2) = res[dm[0]][c], res[dm[1]][c]
            z = (x1 - x2) / np.sqrt(2 * SIG[c] ** 2 + B[c] ** 2 * (v1 + v2))
            cov.append(dict(plate=p, line=int(c), coverage=float(np.mean(np.abs(z) <= 1.96))))
    # ---------------- descriptive: flagged wells of the paper ----------------
    for k in np.where(~ref & (nok <= 8))[0]:
        L = np.where(obs[k])[0]
        _, _, f = robust_correct(Y0[k, L], B[L], SIG[L])
        flag_rows.append(dict(plate=p, well=str(TAH[p]["well"][k]), drug=str(TAH[p]["drug"][k]),
                              non_responders=int(nok[k]), share_genes_corrected=float((f <= FLAG_F).mean())))
    print(f"{p}: done | {time.time()-t0:.0f}s", flush=True)

T1 = pd.DataFrame(rowsT1)
tab1 = (T1.groupby(["kind", "q", "method", "plate"]).rel_error.median().groupby(["kind", "q", "method"]).median()
        .unstack("method"))
leak1 = (T1.groupby(["kind", "q", "method", "plate"]).leak_to_others.median().groupby(["kind", "q", "method"]).median()
         .unstack("method"))
print("\nT1: relative error of the recovered response (median over entries, then plates)")
print(tab1.round(3).to_string())
print("T1, change in the other lines of the well relative to the added norm (leak):")
print(leak1.round(3).to_string())
ls = tab1.loc["line-specific"]
T1a = bool(all(ls.loc[q, "robust"] < ls.loc[q, "stale mask"] for q in (0.1, 0.3)))
T1b = bool(ls.loc[0.1, "robust"] <= 0.10 and ls.loc[0.3, "robust"] <= 0.20)
print(f"  T1a (robust < stale mask at q = 0.1, 0.3): {'PASS' if T1a else 'FAIL'}")
print(f"  T1b (robust error <= 0.10 at q = 0.1 and <= 0.20 at q = 0.3): {'PASS' if T1b else 'FAIL'}")
print(f"Efficiency (descriptive): SD of the robust signature / SD of the masked mean, median {np.median(EFF):.2f}")
T2 = pd.DataFrame(rowsT2)
print("\nT2: two non-responding lines of a well, median Spearman per plate")
print(T2.round(3).to_string(index=False))
T2ok = bool(T2.robust.median() <= 0.05)
print(f"  T2 (median over plates <= 0.05): {T2.robust.median():.3f} {'PASS' if T2ok else 'FAIL'}")
C3t = pd.DataFrame(cov)
cv = C3t.coverage.mean() if len(C3t) else np.nan
T3ok = bool(0.93 <= cv <= 0.97)
print(f"\nT3: DMSO minus DMSO coverage {cv:.3f} over {len(C3t)} lines x plates: {'PASS' if T3ok else 'FAIL'}")
FR = pd.DataFrame(flag_rows)
if len(FR):
    print(f"\nDescriptive: {len(FR)} flagged wells on the held-out plates; median share of genes the robust estimator "
          f"corrects {FR.share_genes_corrected.median():.2f}")
    print(FR.sort_values("share_genes_corrected").round(2).to_string(index=False))
ALL = T1a and T1b and T2ok and T3ok
print(f"\nSummary: T1a {'PASS' if T1a else 'FAIL'} | T1b {'PASS' if T1b else 'FAIL'} | T2 {'PASS' if T2ok else 'FAIL'} | "
      f"T3 {'PASS' if T3ok else 'FAIL'}  ->  {'robust estimator ENTERS the paper' if ALL else 'negative result; AOAS'}")
OUTD = os.path.join(OUT_DIR, "D1_robust"); os.makedirs(OUTD, exist_ok=True)
T1.to_csv(os.path.join(OUTD, "D1_T1.csv"), index=False); T2.to_csv(os.path.join(OUTD, "D1_T2.csv"), index=False)
C3t.to_csv(os.path.join(OUTD, "D1_T3.csv"), index=False); FR.to_csv(os.path.join(OUTD, "D1_flagged.csv"), index=False)
print(f"Saved {OUTD} | {time.time()-t0:.0f}s")
