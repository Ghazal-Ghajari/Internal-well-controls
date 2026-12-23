# M1. Identifiability map of the Tahoe-100M drugs: one row per drug.
#
# PRE-SPECIFIED BEFORE RUNNING (upload this file to GitHub prespecified/ BEFORE running it; the rules below are the record).
# STATUS: descriptive. Its inputs (responder calls, the drug-position graph, the two-stage model) have all been seen;
#   only the per-drug classification and its rules are new. All 14 plates, released labels, threshold of eight.
#
# PER DRUG (parent compound; DMSO is the anchor):
#   Wells, plates and positions; usable wells = wells whose well signature exists (>= 8 internal controls; SIG).
#   Line-specific response (L), from the responder calls of each well:
#     "line-specific" if in at least one usable well 2 <= responders <= 0.5 x observed lines;
#     "broad" if not line-specific and in at least one well more than 0.5 x observed lines respond;
#     "none" otherwise (at most one responder, or no usable well with 2 to half of the lines responding).
#   Link to DMSO and precision: drug-position graph H of the usable wells (one edge per well, unit resistors);
#     R_H = effective resistance to DMSO (inf if no path); also whether the drug stays linked without plate 13.
#   Shared response (S): unshrunk least-squares g of Proposition 3 on the same wells, per gene;
#     T = mean over genes of g^2 / (sigma_gene^2 R_H), sigma_gene^2 the residual variance per gene.
#     Null: B = 200 refits with g = 0 for every drug and the residual rows (wells) permuted, scaled by
#     sqrt(n / (n - rank)); T is scaled by R_H, so its null is common to all drugs and is pooled over them:
#     p = (1 + #{T0 >= T}) / (1 + B x number of linked drugs); Benjamini-Hochberg over the linked drugs;
#     S = "detected" if q < 0.05. Size: ||g|| / median over positions of ||t||.
# VERDICT (first rule that applies):
#   "no internal controls"           no usable well
#   "shared part not separable"      R_H = inf (no path to DMSO); a line-specific part is still kept within the well
#   "shared, identified"             S detected and R_H <= 4
#   "shared, imprecise"              S detected and R_H > 4
#   "line-specific"                  S not detected and L = line-specific
#   "broad, shared not detected"     S not detected and L = broad
#   "no detectable response"         otherwise
#   R_H <= 4: the unshrunk g has at most four times the noise variance of one well (Table 5: median 4.19).
# EXPECTATIONS (checks of the classifier, written before the run; descriptive, not tests):
#   E1 adagrasib: L = line-specific and S not detected.
#   E2 MEK inhibitors (trametinib, binimetinib, cobimetinib): S detected for at least two of the three.
#   E3 no drug stays linked to DMSO without plate 13 (Table 5).
# OUTPUT: tahoe_identifiability_map.csv (one row per drug); counts by verdict; the targeted drugs; E1 to E3.
#
# Run in aim2_released_labels.ipynb after the threshold-8 run, B10a (SIG) and B19c (parent names). ~2-5 min.
import os, re, time
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

t0 = time.time()
assert all(v in globals() for v in ("SIG", "RUN", "KEY", "TAH", "REF_KEYS")), "run the threshold-8 run, B10a and B19c first"
assert MIN_CONTROLS["tahoe"] == 8, f"threshold is {MIN_CONTROLS['tahoe']}, expected 8"
B_NULL, R_MAX, Q_MAX = 200, 4.0, 0.05
rng = np.random.default_rng(SEED + 131)
PL = sorted(TAH, key=lambda s: int(re.sub(r"\D", "", s)))
P13 = [p for p in PL if int(re.sub(r"\D", "", p)) == 13][0]
ANCH = {str(a) for a in REF_KEYS}

# ---------- wells, usable wells and responder counts ----------
rows = []
for p in PL:
    T = TAH[p]
    nr = np.asarray(RUN[p][1][0], bool)
    obs = ~np.isnan(T["Y"][0, :, :, 0])
    for k in range(len(T["well"])):
        rows.append(dict(plate=p, k=k, drug=str(KEY[p][k]), well=str(T["well"][k]),
                         usable=bool(~np.isnan(SIG[p][k, 0])), n_obs=int(obs[k].sum()),
                         n_resp=int((obs[k] & ~nr[k]).sum())))
W = pd.DataFrame(rows)
U = W[W.usable].reset_index(drop=True)
X = np.stack([SIG[p][k] for p, k in zip(U.plate, U.k)]).astype(float)       # [usable wells, genes]
n, G = X.shape


def resistance(Ud):
    """Effective resistance of every drug of Ud to the DMSO anchor (inf if no path)."""
    ds = sorted(set(Ud.drug) - ANCH); ps = sorted(set(Ud.well))
    idx = {("d", d): i for i, d in enumerate(ds)}
    idx.update({("w", w): len(ds) + i for i, w in enumerate(ps)})
    a = len(idx)
    A = np.zeros((a + 1, a + 1))
    for d, w in zip(Ud.drug, Ud.well):
        i = a if d in ANCH else idx[("d", d)]
        j = idx[("w", w)]
        A[i, j] += 1; A[j, i] += 1
    _, lab = connected_components(csr_matrix(A > 0), directed=False)
    keep = [i for i in range(a) if lab[i] == lab[a]]
    R = np.full(a, np.inf)
    if keep:
        L = np.diag(A.sum(1)) - A
        R[keep] = np.diag(np.linalg.inv(L[np.ix_(keep, keep)]))
    return {d: float(R[idx[("d", d)]]) for d in ds}


RH = resistance(U)
RH13 = resistance(U[U.plate != P13])
fin = np.array([np.isfinite(v) for v in RH.values()])
print(f"graph: {len(RH)} drugs, linked {fin.mean():.0%}, median R_H {np.median([v for v in RH.values() if np.isfinite(v)]):.2f} "
      f"(Table 5: 355 drugs, 94%, 4.19) | linked without plate 13: {np.isfinite(list(RH13.values())).sum()}", flush=True)

# ---------- unshrunk least-squares g (Proposition 3) ----------
drugs = sorted(set(U.drug) - ANCH); pos = sorted(set(U.well))
di = {d: i for i, d in enumerate(drugs)}
Dm = np.zeros((n, len(drugs) + len(pos)))
for r, (d, w) in enumerate(zip(U.drug, U.well)):
    if d not in ANCH:
        Dm[r, di[d]] = 1
    Dm[r, len(drugs) + pos.index(w)] = 1
rank = np.linalg.matrix_rank(Dm)


def fit(Xm):
    th = np.linalg.lstsq(Dm, Xm, rcond=None)[0]
    return th, Xm - Dm @ th


th, res = fit(X)
s2 = (res ** 2).sum(0) / (n - rank)
Gh, Th = th[:len(drugs)], th[len(drugs):]
lin = [d for d in drugs if np.isfinite(RH[d])]
li = np.array([di[d] for d in lin]); Rl = np.array([RH[d] for d in lin])
Tobs = np.mean(Gh[li] ** 2 / s2[None], 1) / Rl
fit_t = Dm[:, len(drugs):] @ Th
scale = np.sqrt(n / (n - rank))
T0 = np.empty((B_NULL, len(lin)))
for b in range(B_NULL):
    thb, rb = fit(fit_t + scale * res[rng.permutation(n)])
    T0[b] = np.mean(thb[li] ** 2 / ((rb ** 2).sum(0) / (n - rank))[None], 1) / Rl
T0s = np.sort(T0.ravel())
pv = (1 + T0s.size - np.searchsorted(T0s, Tobs, side="left")) / (1 + T0s.size)
o = np.argsort(pv); m = len(pv)
qv = np.empty(m); qv[o] = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
qv = np.minimum(qv, 1)
tnorm = np.median(np.linalg.norm(Th, axis=1))
SH = {d: dict(T=Tobs[i], p=pv[i], q=qv[i], size=np.linalg.norm(Gh[di[d]]) / tnorm) for i, d in enumerate(lin)}
print(f"least squares and null ({B_NULL} refits): {time.time()-t0:.0f}s | null mean of T {T0.mean():.2f}", flush=True)

# ---------- classification ----------
out = []
for d in sorted(set(W.drug) - ANCH):
    w = W[W.drug == d]; wu = w[w.usable]
    line_spec = bool(((wu.n_resp >= 2) & (wu.n_resp <= 0.5 * wu.n_obs)).any())
    broad = bool((w.n_resp > 0.5 * w.n_obs).any())
    L = "line-specific" if line_spec else ("broad" if broad else "none")
    R = RH.get(d, np.inf); sh = SH.get(d, {})
    det = bool(sh) and sh["q"] < Q_MAX
    if len(wu) == 0:
        v = "no internal controls"
    elif not np.isfinite(R):
        v = "shared part not separable"
    elif det:
        v = "shared, identified" if R <= R_MAX else "shared, imprecise"
    elif L == "line-specific":
        v = "line-specific"
    elif L == "broad":
        v = "broad, shared not detected"
    else:
        v = "no detectable response"
    out.append(dict(drug=d, wells=len(w), usable_wells=len(wu), plates=w.plate.nunique(), positions=w.well.nunique(),
                    median_share_responding=float((w.n_resp / w.n_obs.clip(lower=1)).median()), line_response=L,
                    R_H=R, linked_without_plate13=bool(np.isfinite(RH13.get(d, np.inf))),
                    shared_T=sh.get("T", np.nan), shared_p=sh.get("p", np.nan), shared_q=sh.get("q", np.nan),
                    shared_detected=det, shared_size=sh.get("size", np.nan), verdict=v))
MAP = pd.DataFrame(out)
MAP.to_csv(os.path.join(OUT_DIR, "tahoe_identifiability_map.csv"), index=False)

print("\nDrugs by verdict:")
print(MAP.verdict.value_counts().to_string())
print("\nLine response x shared response (linked drugs):")
print(pd.crosstab(MAP[np.isfinite(MAP.R_H)].line_response, MAP[np.isfinite(MAP.R_H)].shared_detected).to_string())
tg = MAP[MAP.drug.str.lower().str.contains("adagrasib|trametinib|binimetinib|cobimetinib|dabrafenib|encorafenib|vemurafenib|alpelisib")]
print("\nTargeted drugs:")
print(tg[["drug", "usable_wells", "plates", "positions", "line_response", "R_H", "shared_q", "shared_size", "verdict"]]
      .round(3).to_string(index=False))

ada = MAP[MAP.drug.str.lower().str.contains("adagrasib")]
mek = MAP[MAP.drug.str.lower().str.contains("trametinib|binimetinib|cobimetinib")]
E1 = bool(len(ada)) and bool((ada.line_response == "line-specific").all() and (~ada.shared_detected).all())
E2 = int(mek.shared_detected.sum()) >= 2
E3 = not MAP.linked_without_plate13.any()
print(f"\nE1 adagrasib line-specific, shared not detected: {E1}")
print(f"E2 shared detected for >= 2 of 3 MEK inhibitors: {E2} ({int(mek.shared_detected.sum())} of {len(mek)})")
print(f"E3 no drug linked without plate 13: {E3}")
print(f"saved tahoe_identifiability_map.csv | {time.time()-t0:.0f}s")
