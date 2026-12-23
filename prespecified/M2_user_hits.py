# M2. What the correction changes in a user's gene list (spurious and reproducible hits).
#
# PRE-SPECIFIED BEFORE RUNNING (upload this file to GitHub prespecified/ BEFORE running it; the rules below are the record).
# STATUS: descriptive. All 14 plates have been analysed before, so no plate is new; these outcomes (hit counts and
#   their reproduction) have not been computed. Released labels, threshold of eight.
# HIT: a gene with |log2 fold change| >= 1 against the reference (primary; 0.5 secondary), the cut-off a user of
#   single-well pseudobulk profiles would apply. Methods: uncorrected ("naive") and the signature estimator
#   ("signature"; flagged entries left out of both methods, so both score the same entries).
# (a) Spurious hits. DMSO well 1 minus DMSO well 2 of the same line and plate (no biology): hits per line; median over
#     lines and plates. Descriptive: non-responding lines in treated wells against the treated-well median.
# (b) Reproducible hits. The same drug (parent compound) on two plates; a line called a responder on both, both entries
#     unflagged; pairs split by same or different position. Reproduction rate = share of the hits on one plate that are
#     also hits with the same sign on the other, averaged over the two directions (one direction if the other plate
#     has no hit; pair skipped if neither has); mean over plate pairs within a (drug, line) pair, median over pairs.
#     Reference: treated-well median (primary), DMSO wells alongside. Also hits per responder entry.
#     Interval for the paired difference (signature minus uncorrected): bootstrap over plates, 2,000 resamples, seed 0,
#     a plate pair weighted by the product of the counts of its two plates (as Tables S43, S44).
# EXPECTATIONS (fixed before the run):
#   F1 spurious DMSO-versus-DMSO hits per line (|LFC| >= 1) fall by at least half after correction (medians).
#   F2 at different positions, the median paired difference in reproduction rate (treated-well reference,
#      |LFC| >= 1) is at least -0.05 (point estimate; the interval is reported).
#   F3 (descriptive) at the same position the reproduction rate falls, because both plates share the signature.
# OUTPUT: tahoe_user_hits_summary.csv, tahoe_user_hits_pairs.csv; F1 to F3.
#
# Run in aim2_released_labels.ipynb after the threshold-8 run and B19c (parent names). ~2-5 min.
import os, re, time
import numpy as np
import pandas as pd

t0 = time.time()
assert all(v in globals() for v in ("RUN", "KEY", "TAH")), "run the threshold-8 run and B19c first"
assert MIN_CONTROLS["tahoe"] == 8, f"threshold is {MIN_CONTROLS['tahoe']}, expected 8"
CUTS, MAIN = (1.0, 0.5), 1.0
METH = ("naive", "signature")
PL = sorted(TAH, key=lambda s: int(re.sub(r"\D", "", s)))


def refd(Y1, ref, kind):
    """[K, C, G] response: 'tm' treated-well median, 'dmso' mean of the DMSO wells."""
    Y = Y1[0]
    base = np.nanmedian(Y[~ref], 0) if kind == "tm" else np.nanmean(Y[ref], 0)
    return Y - base[None]


DATA = {}
for p in PL:
    T = TAH[p]; out, nr, info, fl = RUN[p]
    obs = ~np.isnan(T["Y"][0, :, :, 0]); ref = np.asarray(T["ref"][0], bool)
    good = obs & ~np.asarray(fl[0], bool)
    DATA[p] = dict(ref=ref, good=good, resp=good & ~np.asarray(nr[0], bool), nonr=good & np.asarray(nr[0], bool),
                   Y={m: out[m] for m in METH},
                   R={(m, kind): refd(out[m], ref, kind) for m in METH for kind in ("tm", "dmso")})

# ---------- (a) spurious hits ----------
srows = []
for p in PL:
    D = DATA[p]; dm = np.where(D["ref"])[0]
    if len(dm) < 2:
        continue
    a, b = dm[0], dm[1]
    cs = np.where(D["good"][a] & D["good"][b])[0]
    for m in METH:
        diff = D["Y"][m][0, a, cs] - D["Y"][m][0, b, cs]
        for cut in CUTS:
            srows.append(dict(kind="DMSO vs DMSO", plate=p, method=m, cut=cut,
                              hits_per_line=float(np.median((np.abs(diff) >= cut).sum(1))), n=len(cs)))
    tr = ~D["ref"]
    for m in METH:
        R = D["R"][(m, "tm")]
        sel = D["nonr"] & tr[:, None]
        for cut in CUTS:
            srows.append(dict(kind="non-responders, treated wells", plate=p, method=m, cut=cut,
                              hits_per_line=float(np.median((np.abs(R[sel]) >= cut).sum(1))), n=int(sel.sum())))
SP = pd.DataFrame(srows)

# ---------- (b) reproducible hits ----------
occ = [(p, k, str(KEY[p][k]), str(TAH[p]["well"][k])) for p in PL for k in range(len(TAH[p]["well"]))
       if not DATA[p]["ref"][k]]
occ = pd.DataFrame(occ, columns=["plate", "k", "drug", "well"])
occ = occ[occ.groupby("drug").plate.transform("nunique") >= 2]
prow, hrow = [], []
for d, g in occ.groupby("drug"):
    g = g.reset_index(drop=True)
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            pa, ka, wa = g.plate[i], g.k[i], g.well[i]
            pb, kb, wb = g.plate[j], g.k[j], g.well[j]
            if pa == pb:
                continue
            cs = np.where(DATA[pa]["resp"][ka] & DATA[pb]["resp"][kb])[0]
            for c in cs:
                rec = dict(drug=d, line=int(c), plate_a=pa, plate_b=pb,
                           position="same" if wa == wb else "different")
                for kind in ("tm", "dmso"):
                    for m in METH:
                        ra, rb = DATA[pa]["R"][(m, kind)][ka, c], DATA[pb]["R"][(m, kind)][kb, c]
                        for cut in CUTS:
                            ha, hb = np.sign(ra) * (np.abs(ra) >= cut), np.sign(rb) * (np.abs(rb) >= cut)
                            na, nb = int((ha != 0).sum()), int((hb != 0).sum())
                            both = int(((ha == hb) & (ha != 0)).sum())
                            rates = ([both / na] if na else []) + ([both / nb] if nb else [])
                            rec[f"{m}|{kind}|{cut}"] = np.mean(rates) if rates else np.nan
                            rec[f"hits_{m}|{kind}|{cut}"] = (na + nb) / 2
                prow.append(rec)
PR = pd.DataFrame(prow)


def summarize(col, sub):
    per = sub.groupby(["drug", "line"])[col].mean()
    return float(per.median()) if len(per) else np.nan, int(per.notna().sum())


def boot_diff(sub, col_s, col_n, n_boot=2000, seed=0):
    sub = sub.dropna(subset=[col_s, col_n])
    if not len(sub):
        return np.nan, (np.nan, np.nan)
    sub = sub.assign(dif=sub[col_s] - sub[col_n])
    point = float(sub.groupby(["drug", "line"]).dif.mean().median())
    plates = sorted(set(sub.plate_a) | set(sub.plate_b)); rng = np.random.default_rng(seed); vals = []
    for _ in range(n_boot):
        cnt = pd.Series(rng.choice(plates, len(plates), replace=True)).value_counts()
        w = sub.plate_a.map(cnt).fillna(0).values * sub.plate_b.map(cnt).fillna(0).values
        if w.sum() == 0:
            continue
        s2 = sub.assign(w=w, wd=w * sub.dif.values)[w > 0]
        gs = s2.groupby(["drug", "line"])[["wd", "w"]].sum()
        vals.append(float((gs.wd / gs.w).median()))
    return point, tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


rows = []
for kind in ("tm", "dmso"):
    for cut in CUTS:
        for posn in ("different", "same"):
            sub = PR[PR.position == posn] if len(PR) else PR
            if not len(sub):
                continue
            rn, nn = summarize(f"naive|{kind}|{cut}", sub)
            rs, ns = summarize(f"signature|{kind}|{cut}", sub)
            hn, _ = summarize(f"hits_naive|{kind}|{cut}", sub)
            hs, _ = summarize(f"hits_signature|{kind}|{cut}", sub)
            if kind == "tm" and cut == MAIN:
                dif, ci = boot_diff(sub, f"signature|{kind}|{cut}", f"naive|{kind}|{cut}")
            else:
                dif, ci = np.nan, (np.nan, np.nan)
            rows.append(dict(reference="treated median" if kind == "tm" else "DMSO", cut=cut, position=posn,
                             pairs=nn, reproduction_uncorrected=rn, reproduction_signature=rs,
                             hits_per_entry_uncorrected=hn, hits_per_entry_signature=hs,
                             paired_difference=dif, ci_low=ci[0], ci_high=ci[1]))
REP = pd.DataFrame(rows)

spur = SP.groupby(["kind", "cut", "method"]).hits_per_line.median().unstack("method")
print("Spurious hits per line (median over plates of the median over lines):")
print(spur.round(1).to_string())
print("\nReproduction of hits between plates (strong pairs; responders on both plates, unflagged):")
print(REP.round(3).to_string(index=False))

pd.concat([SP.assign(table="spurious"), REP.assign(table="reproduction")], ignore_index=True) \
  .to_csv(os.path.join(OUT_DIR, "tahoe_user_hits_summary.csv"), index=False)
PR.to_csv(os.path.join(OUT_DIR, "tahoe_user_hits_pairs.csv"), index=False)

s1 = spur.loc[("DMSO vs DMSO", MAIN)]
F1 = bool(s1["signature"] <= 0.5 * s1["naive"])
r2 = REP[(REP.reference == "treated median") & (REP.cut == MAIN) & (REP.position == "different")]
F2 = bool(len(r2)) and bool(r2.paired_difference.iloc[0] >= -0.05)
r3 = REP[(REP.reference == "treated median") & (REP.cut == MAIN) & (REP.position == "same")]
print(f"\nF1 DMSO-vs-DMSO hits fall by at least half: {F1} ({s1['naive']:.1f} -> {s1['signature']:.1f})")
if len(r2):
    print(f"F2 different positions, paired difference >= -0.05: {F2} ({r2.paired_difference.iloc[0]:.3f}, "
          f"95% CI {r2.ci_low.iloc[0]:.3f} to {r2.ci_high.iloc[0]:.3f}, {int(r2.pairs.iloc[0])} pairs)")
if len(r3):
    print(f"F3 same position (descriptive): {r3.reproduction_uncorrected.iloc[0]:.3f} -> {r3.reproduction_signature.iloc[0]:.3f} "
          f"(paired difference {r3.paired_difference.iloc[0]:.3f}, {int(r3.pairs.iloc[0])} pairs)")
print(f"saved tahoe_user_hits_summary.csv, tahoe_user_hits_pairs.csv | {time.time()-t0:.0f}s")
