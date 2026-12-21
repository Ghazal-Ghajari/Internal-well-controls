# L1. Do the main Tahoe results hold for less expressed genes? (pre-specified; upload to GitHub prespecified/ BEFORE running)
#
# Question: the paper uses the 2,000 genes with the highest minimum mean expression over lines (set A). Here the same
# checks are run on the next 2,000 genes by the same ranking (ranks 2,001 to 4,000; set B), which have lower
# expression and more sampling noise. Nothing else changes: same 14 plates, same lines, same responder calls
# (made on set A, as in the paper, so that only the genes change), slopes fitted on set B, threshold of eight
# internal controls, own-plate calls as in the 14-plate analyses.
#
# Criteria, fixed before the run (set B):
#   C1  Two non-responding lines of a well, each corrected without both: median over plates of the median Spearman
#       <= 0.05 after correction.
#   C2  Test R on replicate plates 6 and 14 (plate 6 minus plate 14 for two non-responding lines of the same well,
#       each corrected without both): median Spearman <= 0.05 after correction.
#   C3  Lines that respond on both plates 6 and 14 (same well, treated-well median reference, unflagged on both):
#       median Pearson between plates after correction >= 0.75 x its uncorrected value (set A in the paper: 0.88).
#   C4  Lines that respond on neither plate: the same agreement falls by at least 50% after correction
#       (set A in the paper: 82%).
#   Descriptive: the uncorrected values for set B (how much well effect these genes carry), the same checks on
#   set A in the same run (a reproduction check; small differences from the paper come from the pair draws),
#   and mean expression of the two sets.
#   Overall: the Tahoe results hold for less expressed genes if C1 to C4 are all met.
#
# Run in aim2_extend_analysis.ipynb after the setup cell (cell 3), the functions cell (cell 6), cell 27 (PBT) and
# cell 30 (TP, LINES, genes_common, TAH). Reads the pseudobulk caches again for the CPM; about 5 to 10 minutes.
import re, time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

t0 = time.time()
MIN_CTRL = 8
N_PAIRS_L1, N_PAIRS_R = 300, 2000
rng = np.random.default_rng(SEED + 91)
P6 = next(p for p in TAH if re.search(r"(^|\D)6$", str(p)))
P14 = next(p for p in TAH if re.search(r"(^|\D)14$", str(p)))

# ---------- gene sets: same ranking as cell 30 ----------
li = {l: i for i, l in enumerate(LINES)}
CP = {p: to_cpm(b[:, genes_common].X) for p, (ob, b) in TP.items()}
sum_l = np.zeros((len(LINES), len(genes_common))); cnt = np.zeros(len(LINES))
for p, (ob, _) in TP.items():
    for l in LINES:
        r_ = np.where((ob.line.values == l) & (ob.n_cells.values >= MIN_CELLS["tahoe"]))[0]
        sum_l[li[l]] += np.asarray(CP[p][r_].sum(0)).ravel(); cnt[li[l]] += len(r_)
mins = (sum_l / np.maximum(cnt, 1)[:, None]).min(0)
order = np.argsort(-mins)
SETS = {"A (ranks 1-2000)": order[:N_GENES], "B (ranks 2001-4000)": order[N_GENES:2 * N_GENES]}
for k, g in SETS.items():
    print(f"{k}: minimum mean CPM over lines {mins[g].min():.1f} to {mins[g].max():.1f}")


def tensor(p, genes):
    ob, _ = TP[p]
    smp = sorted(ob["sample"].unique(), key=lambda s: (str(ob[ob["sample"] == s].well.iat[0]), s))
    si = {s: i for i, s in enumerate(smp)}
    cp = CP[p][:, genes].toarray()
    Y = np.full((1, len(smp), len(LINES), len(genes)), np.nan, np.float32)
    for i, (s, l, n) in enumerate(zip(ob["sample"], ob.line, ob.n_cells)):
        if l in li and n >= MIN_CELLS["tahoe"]:
            Y[0, si[s], li[l]] = np.log2(cp[i] + 1)
    return Y


# responder calls on set A, own plate (as in the 14-plate analyses)
NR = {}
for p, T in TAH.items():
    YA = tensor(p, SETS["A (ranks 1-2000)"])
    assert np.allclose(np.nan_to_num(YA), np.nan_to_num(T["Y"]), atol=1e-4), f"{p}: set A does not reproduce TAH"
    NR[p] = discover(YA, T["ref"])
print(f"responder calls done | {time.time()-t0:.0f}s", flush=True)


def checks(genes):
    INFO, Y1F, FL = {}, {}, {}
    for p, T in TAH.items():
        Y = tensor(p, genes)
        Y1, info = m_signature(Y, NR[p])
        Y1F[p], FL[p] = flag(Y1, info, MIN_CTRL)
        INFO[p] = info
    # L1: two non-responding lines of a well, each corrected without both
    per_plate_c, per_plate_u = [], []
    for p, info in INFO.items():
        ok = info["ok"][0]
        wells = [k for k in np.where(~TAH[p]["ref"][0])[0] if ok[k].sum() >= MIN_CTRL + 2]
        vc, vu = [], []
        for _ in range(N_PAIRS_L1):
            k = rng.choice(wells); a, b = rng.choice(np.where(ok[k])[0], 2, replace=False)
            r = sig_pair(info, 0, k, a, b)
            if r is None: continue
            vc.append(spearmanr(r[0], r[1])[0]); vu.append(spearmanr(info["Y0"][0, k, a], info["Y0"][0, k, b])[0])
        per_plate_c.append(np.median(vc)); per_plate_u.append(np.median(vu))
    L1c, L1u = float(np.median(per_plate_c)), float(np.median(per_plate_u))
    # L2: Test R on plates 6 and 14 (same well label on both plates)
    i6, i14 = INFO[P6], INFO[P14]
    w6, w14 = list(TAH[P6]["well"]), list(TAH[P14]["well"])
    common = [w for w in w6 if w in w14 and re.fullmatch(r"[A-H]\d{1,2}", w) and not TAH[P6]["ref"][0, w6.index(w)]]
    same_c, same_u, diff_c = [], [], []
    for _ in range(N_PAIRS_R):
        w = common[rng.integers(len(common))]; k6, k14 = w6.index(w), w14.index(w)
        both = np.where(i6["ok"][0, k6] & i14["ok"][0, k14])[0]
        if len(both) < MIN_CTRL + 2: continue
        a, b = rng.choice(both, 2, replace=False)
        r6, r14 = sig_pair(i6, 0, k6, a, b), sig_pair(i14, 0, k14, a, b)
        if r6 is None or r14 is None: continue
        same_c.append(spearmanr(r6[0] - r14[0], r6[1] - r14[1])[0])
        same_u.append(spearmanr(i6["Y0"][0, k6, a] - i14["Y0"][0, k14, a], i6["Y0"][0, k6, b] - i14["Y0"][0, k14, b])[0])
        w2 = common[rng.integers(len(common))]
        if w2 != w:
            k6b, k14b = w6.index(w2), w14.index(w2)
            if i6["ok"][0, k6b, b] and i14["ok"][0, k14b, b]:
                s6, s14 = sig_pair(i6, 0, k6b, b, a), sig_pair(i14, 0, k14b, b, a)
                if s6 is not None and s14 is not None:
                    diff_c.append(spearmanr(r6[0] - r14[0], s6[0] - s14[0])[0])
    L2c, L2u, L2d = float(np.median(same_c)), float(np.median(same_u)), float(np.median(diff_c))
    # L3: replicate agreement, same well, treated-well median reference
    def contrast_treated(Yp, refp):
        return Yp[0] - np.nanmedian(Yp[0][~refp[0]], 0)
    C6c, C14c = contrast_treated(Y1F[P6], TAH[P6]["ref"]), contrast_treated(Y1F[P14], TAH[P14]["ref"])
    C6u = contrast_treated(INFO[P6]["Y0"] + 0 * Y1F[P6], TAH[P6]["ref"])
    C14u = contrast_treated(INFO[P14]["Y0"] + 0 * Y1F[P14], TAH[P14]["ref"])
    agr = {"resp": ([], []), "nonresp": ([], [])}
    for w in common:
        k6, k14 = w6.index(w), w14.index(w)
        for c in range(len(LINES)):
            if np.isnan(C6c[k6, c, 0]) or np.isnan(C14c[k14, c, 0]): continue   # unobserved or flagged
            r6n, r14n = NR[P6][0, k6, c], NR[P14][0, k14, c]
            key = "resp" if (not r6n and not r14n) else ("nonresp" if (r6n and r14n) else None)
            if key:
                agr[key][0].append(pearsonr(C6c[k6, c], C14c[k14, c])[0])
                agr[key][1].append(pearsonr(C6u[k6, c], C14u[k14, c])[0])
    L3 = {k: (float(np.median(v[0])), float(np.median(v[1])), len(v[0])) for k, v in agr.items()}
    return dict(L1c=L1c, L1u=L1u, L2c=L2c, L2u=L2u, L2d=L2d, L3=L3)


RES = {}
for name, genes in SETS.items():
    RES[name] = checks(genes)
    r = RES[name]
    print(f"\n{name} | {time.time()-t0:.0f}s")
    print(f"  L1 non-responding lines, same well: uncorrected {r['L1u']:.3f} -> corrected {r['L1c']:.3f}")
    print(f"  L2 Test R, plates 6 vs 14: uncorrected {r['L2u']:.3f} -> corrected {r['L2c']:.3f} (different wells {r['L2d']:.3f})")
    for k, (c, u, n) in r["L3"].items():
        print(f"  L3 {k} on both plates (n={n}): uncorrected {u:.3f} -> corrected {c:.3f}")

B = RES["B (ranks 2001-4000)"]
rc, ru, _ = B["L3"]["resp"]; nc, nu, _ = B["L3"]["nonresp"]
C1, C2 = B["L1c"] <= 0.05, B["L2c"] <= 0.05
C3 = rc >= 0.75 * ru
C4 = (nu - nc) >= 0.5 * nu
print(f"\nSet B: C1 {'PASS' if C1 else 'FAIL'} ({B['L1c']:.3f}) | C2 {'PASS' if C2 else 'FAIL'} ({B['L2c']:.3f}) | "
      f"C3 {'PASS' if C3 else 'FAIL'} ({rc:.3f} vs 0.75 x {ru:.3f}) | C4 {'PASS' if C4 else 'FAIL'} "
      f"(drop {(nu - nc) / max(nu, 1e-9):.0%})")
print("Overall:", "results HOLD for less expressed genes" if (C1 and C2 and C3 and C4) else "NOT all criteria met")
del CP
stamp(t0, "L1 low-expression genes")
