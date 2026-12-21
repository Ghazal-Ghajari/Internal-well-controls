# D3. Replication of D1 (robust well signature) on EmeraldBay, a Tahoe screen this project has never analyzed.
#
# PRE-SPECIFIED BEFORE RUNNING (upload this file to GitHub BEFORE running it; the criteria below are the record).
# Data (from E2): one plate, 96 wells (each sample one well: one first-round barcode), 52 cell lines, about 19,000 cells
#   per well; 4 DMSO_TF wells (the reference) and one DMSO_T0 well (time zero, left out). Lines: >= 30 cells in >= 80%
#   of the 95 wells; entries with < 30 cells missing; genes: the 2,000 with the highest minimum mean CPM over the
#   lines (from the candidate genes kept in E1); log2(CPM + 1) with the full library. All as in the paper.
# Masks and slopes: the paper's own functions (discover, m_signature), read from the functions cell of
#   aim2_extend_analysis.ipynb, run on this plate alone: responders by the low-rank model and median + 3 MAD.
# Estimator and tests: those of D1, unchanged, except where the design forces a change:
#   - one plate instead of five held-out plates: T1 uses 50 wells with >= 30 non-responders (D1: 10 per plate x 5),
#     T2 uses 1,500 pairs (D1: 300 per plate x 5) and its criterion is the median over pairs;
#   - added profiles come from responder entries of the SAME line in OTHER wells of this plate (D1: other plates),
#     never from the target well;
#   - T3 uses all six pairs of the four DMSO_TF wells (D1: one pair per plate).
#   T1a: robust < stale masks at q = 0.1 and 0.3.  T1b: robust error <= 0.10 at q = 0.1 and <= 0.20 at q = 0.3.
#   T2: median Spearman between two non-responding lines of a well, each corrected without both, <= 0.05.
#   T3: DMSO-minus-DMSO coverage in [0.93, 0.97].
#   Descriptive: q = 0.5 and shared profiles; efficiency; flagged wells (<= 8 non-responders) and the share of their
#   genes corrected; and a "gate", the uncorrected same-well correlation of two non-responding lines against that of
#   lines in different wells (the excess is the well effect a correction can remove; MIX-Seq had 0.057 uncorrected).
# Overall: EmeraldBay replicates D1 if T1a, T1b, T2 and T3 are all met.
#
# Run in aim2_emeraldbay.ipynb after E1 (data/emeraldbay/pb_*.{npy,csv}), from the Proposal3 folder. ~5-10 min.
import os, json, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

t0 = time.time()
SEED = 0
OUT = "data/emeraldbay"
HK, ZT, FLAG_F, N_IT = 1.345, 3.0, 0.40, 20
QS = [0.1, 0.3, 0.5]
N_WELLS, N_PAIRS, MIN_CELLS, NG = 50, 1500, 30, 2000
rng = np.random.default_rng(SEED + 81)

# ---------- the paper's responder calling and signature functions ----------
RANK = 5
nbf = json.load(open("aim2_extend_analysis.ipynb"))
fcell = next("".join(c["source"]) for c in nbf["cells"]
             if c["cell_type"] == "code" and "".join(c["source"]).lstrip().startswith("def fit_shared"))
exec(fcell)
assert "discover" in globals() and "m_signature" in globals()

# ---------- tensor ----------
obs = pd.read_csv(os.path.join(OUT, "pb_obs.csv"))
CNT = np.load(os.path.join(OUT, "pb_counts.npy"))
keep_rows = np.where(obs.drug.values != "DMSO_T0")[0]
obs, CNT = obs.iloc[keep_rows].reset_index(drop=True), CNT[keep_rows]
samples = sorted(obs["sample"].unique())
n_s = len(samples)
cov = obs[obs.n_cells >= MIN_CELLS].groupby("cell_line")["sample"].nunique() / n_s
LINES = sorted(cov.index[cov >= 0.8])
cpm = CNT / np.maximum(obs.lib.values, 1)[:, None] * 1e6
inl = obs.cell_line.isin(LINES).values & (obs.n_cells.values >= MIN_CELLS)
mean_l = np.vstack([cpm[inl & (obs.cell_line.values == l)].mean(0) for l in LINES])
tg = np.argsort(-mean_l.min(0))[:NG]
si, li = {s: i for i, s in enumerate(samples)}, {l: i for i, l in enumerate(LINES)}
Y = np.full((1, n_s, len(LINES), len(tg)), np.nan, np.float32)
for i in np.where(inl)[0]:
    Y[0, si[obs["sample"].iat[i]], li[obs.cell_line.iat[i]]] = np.log2(cpm[i, tg] + 1)
drug = np.array([obs[obs["sample"] == s].drug.iat[0] for s in samples])
ref = drug == "DMSO_TF"
print(f"tensor {Y.shape[1:]} | DMSO_TF wells {ref.sum()} | observed {np.mean(~np.isnan(Y[0, :, :, 0])):.1%} | "
      f"{time.time()-t0:.0f}s", flush=True)
nr = discover(Y, ref[None])
_, info = m_signature(Y, nr)
OBS = ~np.isnan(Y[0, :, :, 0])
Y0, OK, B = np.asarray(info["Y0"][0], float), np.asarray(info["ok"][0], bool) & OBS, np.asarray(info["B"], float)
nok = OK.sum(1)
print(f"responders {(~nr[0][~ref][OBS[~ref]]).mean():.1%} of treated entries | wells with <= 8 non-responders "
      f"{int((~ref & (nok <= 8)).sum())} | {time.time()-t0:.0f}s", flush=True)


# ---------- estimator (as D1) ----------
def safe_b(Bm):
    return np.where(np.abs(Bm) > 0.2, Bm, np.where(Bm < 0, -0.2, 0.2))


def robust_sigma(Y0, B, obs):
    Yb = np.where(obs[..., None], Y0 / safe_b(B)[None], np.nan)
    s0 = np.nanmedian(Yb, 1)
    r = np.where(obs[..., None], np.abs(Y0 - B[None] * s0[:, None]), np.nan)
    sig = 1.4826 * np.nanmedian(r, 0)
    return np.maximum(sig, 0.1 * np.nanmedian(sig))


def huber(Yw, Bw, Sw):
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
    s, a = huber(Yw, Bw, Sw)
    den = (a * Bw).sum(0)
    num_var = (a ** 2 * Sw ** 2).sum(0)
    d_c = np.maximum(den[None] - a * Bw, 1e-12)
    s_loo = s[None] - a * (Yw - Bw * s[None]) / d_c
    V = (num_var[None] - a ** 2 * Sw ** 2) / d_c ** 2
    f = (np.abs((Yw - Bw * s) / Sw) > ZT).mean(0)
    return Yw - Bw * s_loo, V, f


def masked_correct(Yw, Bw, ctrl):
    tot = Yw[ctrl].sum(0); n = ctrl.sum()
    out = np.empty_like(Yw)
    for i in range(len(Yw)):
        m = n - int(ctrl[i]); s = (tot - Yw[i] * ctrl[i]) / max(m, 1)
        out[i] = Yw[i] - Bw[i] * s
    return out


def wellmean_correct(Yw, Bw):
    tot = Yw.sum(0); n = len(Yw)
    return Yw - Bw * (tot[None] - Yw) / (n - 1)


SIG = robust_sigma(Y0, B, OBS)
rel = lambda est, tru: float(np.linalg.norm(est - tru) / max(np.linalg.norm(tru), 1e-12))

# ---------- source profiles: responder entries of the same line in other wells (wells with >= 20 controls) ----------
SRC = {}
for k in np.where(~ref & (nok >= 20))[0]:
    ctrl = np.where(OK[k])[0]; tot = Y0[k, ctrl].sum(0)
    for c in np.where(OBS[k] & ~OK[k])[0]:
        SRC.setdefault(c, []).append((k, Y0[k, c] - B[c] * tot / len(ctrl)))
print(f"source profiles: {sum(len(v) for v in SRC.values())} from {len(SRC)} lines", flush=True)


def draw(c, k_target):
    opts = [p for (kk, p) in SRC.get(c, []) if kk != k_target]
    return opts[rng.integers(len(opts))] if opts else None


# ---------------- T1 ----------------
rows = []
cand = np.where(~ref & (nok >= 30))[0]
for k in rng.choice(cand, min(N_WELLS, len(cand)), replace=False):
    L = np.where(OBS[k])[0]
    Yw, Bw, Sw = Y0[k, L], B[L], SIG[L]
    ctrl = OK[k, L]
    base = {"robust": robust_correct(Yw, Bw, Sw)[0], "stale mask": masked_correct(Yw, Bw, ctrl),
            "well mean": wellmean_correct(Yw, Bw)}
    nr_idx = [i for i in np.where(ctrl)[0] if any(kk != k for kk, _ in SRC.get(L[i], []))]
    for q in QS:
        m = int(round(q * len(L)))
        if m < 1 or m > len(nr_idx):
            continue
        inj = rng.choice(nr_idx, m, replace=False)
        for kind in ("line-specific", "shared"):
            add = np.zeros_like(Yw)
            prof = draw(L[inj[0]], k) if kind == "shared" else None
            for i in inj:
                add[i] = prof if kind == "shared" else draw(L[i], k)
            Ym = Yw + add
            ctrl_or = ctrl.copy(); ctrl_or[inj] = False
            mod = {"robust": robust_correct(Ym, Bw, Sw)[0], "stale mask": masked_correct(Ym, Bw, ctrl),
                   "oracle mask": masked_correct(Ym, Bw, ctrl_or), "well mean": wellmean_correct(Ym, Bw)}
            base_or = masked_correct(Yw, Bw, ctrl_or)
            for meth, Cm in mod.items():
                B0 = base_or if meth == "oracle mask" else base[meth]
                rows.append(dict(well=int(k), q=q, kind=kind, method=meth,
                                 rel_error=float(np.median([rel(Cm[i] - B0[i], add[i]) for i in inj]))))
T1 = pd.DataFrame(rows)
tab = T1.groupby(["kind", "q", "method"]).rel_error.median().unstack("method")
print("\nT1: relative error of the recovered response (median over entries, then wells)")
print(tab.round(3).to_string())
ls = tab.loc["line-specific"]
T1a = bool(all(ls.loc[q, "robust"] < ls.loc[q, "stale mask"] for q in (0.1, 0.3)))
T1b = bool(ls.loc[0.1, "robust"] <= 0.10 and ls.loc[0.3, "robust"] <= 0.20)
print(f"  T1a (robust < stale mask at q = 0.1, 0.3): {'PASS' if T1a else 'FAIL'}")
print(f"  T1b (robust error <= 0.10 at q = 0.1 and <= 0.20 at q = 0.3): {'PASS' if T1b else 'FAIL'}")

# ---------------- T2 and the gate ----------------
wells2 = np.where(~ref & (nok >= 20))[0]
vr, vm, vu, vu_diff = [], [], [], []
for _ in range(N_PAIRS):
    k = rng.choice(wells2)
    L = np.where(OBS[k])[0]
    nrl = [i for i in range(len(L)) if OK[k, L[i]]]
    ia, ib = rng.choice(nrl, 2, replace=False)
    keep = np.array([i for i in range(len(L)) if i not in (ia, ib)])
    s, _ = huber(Y0[k, L[keep]], B[L[keep]], SIG[L[keep]])
    vr.append(spearmanr(Y0[k, L[ia]] - B[L[ia]] * s, Y0[k, L[ib]] - B[L[ib]] * s)[0])
    cm = [i for i in nrl if i not in (ia, ib)]
    sm = Y0[k, L[cm]].mean(0)
    vm.append(spearmanr(Y0[k, L[ia]] - B[L[ia]] * sm, Y0[k, L[ib]] - B[L[ib]] * sm)[0])
    vu.append(spearmanr(Y0[k, L[ia]], Y0[k, L[ib]])[0])
    k2 = rng.choice(wells2[wells2 != k])
    if OK[k2, L[ib]]:
        vu_diff.append(spearmanr(Y0[k, L[ia]], Y0[k2, L[ib]])[0])
T2v = float(np.median(vr))
T2ok = bool(T2v <= 0.05)
print(f"\nT2: two non-responding lines of a well: robust {T2v:.3f} | masks {np.median(vm):.3f} | "
      f"uncorrected {np.median(vu):.3f}  ->  {'PASS' if T2ok else 'FAIL'}")
print(f"Gate (descriptive): uncorrected same-well {np.median(vu):.3f} vs different wells {np.median(vu_diff):.3f}, "
      f"excess {np.median(vu) - np.median(vu_diff):.3f} (MIX-Seq control pair: 0.057 uncorrected)")

# ---------------- T3 ----------------
dm = np.where(ref)[0]
res = {}
for k in dm:
    L = np.where(OBS[k])[0]
    Cw, V, _ = robust_correct(Y0[k, L], B[L], SIG[L])
    res[k] = {L[i]: (Cw[i], V[i]) for i in range(len(L))}
cov3 = []
for a in range(len(dm)):
    for b in range(a + 1, len(dm)):
        for c in set(res[dm[a]]) & set(res[dm[b]]):
            (x1, v1), (x2, v2) = res[dm[a]][c], res[dm[b]][c]
            z = (x1 - x2) / np.sqrt(2 * SIG[c] ** 2 + B[c] ** 2 * (v1 + v2))
            cov3.append(float(np.mean(np.abs(z) <= 1.96)))
cv = float(np.mean(cov3))
T3ok = bool(0.93 <= cv <= 0.97)
print(f"\nT3: DMSO minus DMSO coverage {cv:.3f} over {len(cov3)} pairs x lines: {'PASS' if T3ok else 'FAIL'}")

# ---------------- descriptive: efficiency and flagged wells ----------------
EFF = []
for k in np.where(~ref & (nok >= 20))[0][:40]:
    L = np.where(OBS[k])[0]
    _, V, _ = robust_correct(Y0[k, L], B[L], SIG[L])
    sbar2 = (SIG[L[OK[k, L]]] ** 2).mean(0) / max(OK[k, L].sum() - 1, 1)
    EFF.append(float(np.median(np.sqrt(V.mean(0) / sbar2))))
print(f"Efficiency (descriptive): SD of the robust signature / SD of the masked mean, median {np.median(EFF):.2f}")
FR = []
for k in np.where(~ref & (nok <= 8))[0]:
    L = np.where(OBS[k])[0]
    _, _, f = robust_correct(Y0[k, L], B[L], SIG[L])
    FR.append(dict(well=samples[k], drug=drug[k], non_responders=int(nok[k]), share_genes_corrected=float((f <= FLAG_F).mean())))
FR = pd.DataFrame(FR)
if len(FR):
    print(f"\nFlagged wells (descriptive): {len(FR)}; median share of genes corrected {FR.share_genes_corrected.median():.2f}")
    print(FR.sort_values("share_genes_corrected").round(2).to_string(index=False))
ALL = T1a and T1b and T2ok and T3ok
print(f"\nSummary: T1a {'PASS' if T1a else 'FAIL'} | T1b {'PASS' if T1b else 'FAIL'} | T2 {'PASS' if T2ok else 'FAIL'} | "
      f"T3 {'PASS' if T3ok else 'FAIL'}  ->  {'EmeraldBay REPLICATES D1' if ALL else 'not replicated'}")
OUTD = "results/cache/aim2_emeraldbay"; os.makedirs(OUTD, exist_ok=True)
T1.to_csv(os.path.join(OUTD, "D3_T1.csv"), index=False); FR.to_csv(os.path.join(OUTD, "D3_flagged.csv"), index=False)
print(f"Saved {OUTD} | {time.time()-t0:.0f}s")
