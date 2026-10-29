# B26. Sensitivity to the minimum number of internal controls (Limitation 15; last Aim 2 analysis before submission)
#
# PRE-SPECIFIED BEFORE RUNNING (commit this cell to git before running it):
#   Part A (primary; Tahoe, all 14 plates). In wells with many non-responding lines, the signature used to correct an
#   entry is rebuilt from n randomly drawn other non-responders, n in {1, 2, 3, 5, 8, 12, 20}, and compared with the
#   signature from all of them (same per-gene slopes B, same responder calls).
#   (i)  Technical removal: two non-responding lines of the same well, each corrected from its OWN disjoint set of n
#        controls (so that shared estimation noise cannot create similarity); median over plates of the median
#        Spearman across genes. Wells used: at least 2*20 + 2 non-responders, so the same wells enter every n.
#   (ii) Biology kept: replicate plates 6 and 14, same well and drug, lines called responders on both plates; median
#        Pearson across genes after correction (treated-well median reference), each plate with its own draw of n
#        controls. Entries used: at least 20 controls on both plates, so the same entries enter every n.
#   n* = the smallest n with (i) <= 0.05 and (ii) within 0.05 of its value with all controls.
#   Decision: if n* <= 5, MIN_CONTROLS["tahoe"] = 5 stays and the text reports n*; otherwise the threshold is raised
#   to n* and the headline Tahoe numbers are recomputed at n*.
#   Part B (descriptive, not part of the decision): threshold sweep {1, 2, 3, 5, 8, 10, 15, 20} on all 14 Tahoe plates
#   (share of entries and of responder entries corrected, leave-partner-out same-well similarity as in the paper,
#   genotype AUROC if GENO is loaded) and {1, 2, 3, 4} on OP3 if it is loaded.
#
# Needs: setup, cell 1 functions (contrast, auroc), Restore (TAH, RUN, KEY). ~5-10 minutes.
t0 = time.time()
from scipy.stats import spearmanr

PL = sorted(TAH, key=lambda s: int(re.sub(r"\D", "", s)))
N_GRID = [1, 2, 3, 5, 8, 12, 20]
THR_GRID = [1, 2, 3, 5, 8, 10, 15, 20]
PAIRS_PER_PLATE = 300
TECH_MAX, BIO_TOL = 0.05, 0.05
N_MAX = max(N_GRID)
rng = np.random.default_rng(SEED + 26)


def pear(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def get_info(info):
    """Y0 [D,K,C,G], ok [D,K,C], B [C,G], P [D,K,C,G], n_other [D,K,C]; P and n_other rebuilt if missing."""
    Y0, ok, B = info["Y0"], info["ok"], info["B"]
    okf = ok.astype(np.float32)
    n_other = info["n_other"] if "n_other" in info else okf.sum(-1)[..., None] - okf
    if "P" in info:
        P = info["P"]
    else:
        S = np.einsum("dkc,dkcg->dkg", okf, Y0)
        P = (S[:, :, None, :] - okf[..., None] * Y0) / np.maximum(n_other, 1)[..., None]
        P[n_other == 0] = 0
    return Y0, ok, B, P, n_other


# ---------------- Part A(i): disjoint control sets of size n ----------------
rowsA = []
for p in PL:
    Y0, ok, B, _, _ = get_info(RUN[p][2])
    Y0, ok = Y0[0], ok[0]
    ref = TAH[p]["ref"][0]
    wells = [k for k in range(ok.shape[0]) if not ref[k] and ok[k].sum() >= 2 * N_MAX + 2]
    if not wells:
        continue
    for _ in range(PAIRS_PER_PLATE):
        k = wells[rng.integers(len(wells))]
        nr_k = np.where(ok[k])[0]
        a, b = rng.choice(nr_k, 2, replace=False)
        others = rng.permutation([c for c in nr_k if c not in (a, b)])
        half = len(others) // 2
        r = dict(plate=p, well=k, n=0, rho=spearmanr(Y0[k, a], Y0[k, b])[0])
        rowsA.append(r)
        for n in N_GRID + ["all"]:
            m = half if n == "all" else n
            s1, s2 = Y0[k, others[:m]].mean(0), Y0[k, others[half:half + m]].mean(0)
            rowsA.append(dict(plate=p, well=k, n=n,
                              rho=spearmanr(Y0[k, a] - B[a] * s1, Y0[k, b] - B[b] * s2)[0]))
    print(p, f"{len(wells)} wells with >= {2 * N_MAX + 2} non-responders | {time.time() - t0:.0f}s", flush=True)
A1 = pd.DataFrame(rowsA)
A1["n"] = A1["n"].astype(str)
techA = A1.groupby(["n", "plate"]).rho.median().groupby(level="n").median()

# ---------------- Part A(ii): replicate plates 6 and 14, responders on both ----------------
PA, PB = "plate6", "plate14"
IA, IB = get_info(RUN[PA][2]), get_info(RUN[PB][2])
TA, TB = TAH[PA], TAH[PB]
pos_b = {(w, key): j for j, (w, key) in enumerate(zip(TB["well"], KEY[PB]))}
match = [(k, pos_b[(w, key)]) for k, (w, key) in enumerate(zip(TA["well"], KEY[PA]))
         if (w, key) in pos_b and not TA["ref"][0, k]]
nrA, nrB = RUN[PA][1][0], RUN[PB][1][0]


def corrected_n(I, T, n, seed):
    """Full [K,C,G] matrix corrected with n random controls per entry (NaN if fewer); n=0 uncorrected, 'all' = all."""
    Y0, ok, B = I[0][0], I[1][0], I[2]
    r = np.random.default_rng(seed)
    obs = ~np.isnan(T["Y"][0, :, :, 0])
    out = np.full_like(Y0, np.nan)
    for k in range(Y0.shape[0]):
        if T["ref"][0, k]:
            continue
        for c in np.where(obs[k])[0]:
            ctrl = np.array([x for x in np.where(ok[k])[0] if x != c])
            if n == 0:
                out[k, c] = Y0[k, c]
            elif n == "all":
                if len(ctrl):
                    out[k, c] = Y0[k, c] - B[c] * Y0[k, ctrl].mean(0)
            elif len(ctrl) >= n:
                out[k, c] = Y0[k, c] - B[c] * Y0[k, r.choice(ctrl, n, replace=False)].mean(0)
    return out - np.nanmedian(out[~T["ref"][0]], axis=0, keepdims=True)      # treated-well median reference


def n_ctrl(I, k, c):
    ok = I[1][0]
    return ok[k].sum() - int(ok[k, c])


ent = {"responders": [], "non-responders": []}
for k, j in match:
    for c in range(nrA.shape[1]):
        if np.isnan(TA["Y"][0, k, c, 0]) or np.isnan(TB["Y"][0, j, c, 0]):
            continue
        if n_ctrl(IA, k, c) < N_MAX or n_ctrl(IB, j, c) < N_MAX:
            continue
        if not nrA[k, c] and not nrB[j, c]:
            ent["responders"].append((k, j, c))
        elif nrA[k, c] and nrB[j, c]:
            ent["non-responders"].append((k, j, c))
print(f"\nReplicate entries with >= {N_MAX} controls on both plates: "
      + ", ".join(f"{g} {len(v)}" for g, v in ent.items()), flush=True)

rowsR = []
for i, n in enumerate([0] + N_GRID + ["all"]):
    CA, CB = corrected_n(IA, TA, n, SEED + 100 + i), corrected_n(IB, TB, n, SEED + 200 + i)
    for grp, lst in ent.items():
        v = [pear(CA[k, c], CB[j, c]) for k, j, c in lst]
        rowsR.append(dict(n=str(n), group=grp, entries=len(v), median_pearson=np.median(v) if v else np.nan))
    del CA, CB
A2 = pd.DataFrame(rowsR)
bioA = A2[A2.group == "responders"].set_index("n").median_pearson
nonA = A2[A2.group == "non-responders"].set_index("n").median_pearson

SUMA = pd.DataFrame({"same_well_spearman_disjoint": techA, "replicate_responders": bioA,
                     "replicate_nonresponders": nonA}).reindex(["0"] + [str(n) for n in N_GRID] + ["all"])
SUMA.index.name = "controls (0 = uncorrected)"
SUMA.to_csv(os.path.join(OUT_DIR, "min_controls_partA.csv"))
pd.set_option("display.width", 250)
print("\nPart A (primary):")
print(SUMA.round(3).to_string())

ok_n = [n for n in N_GRID
        if SUMA.loc[str(n), "same_well_spearman_disjoint"] <= TECH_MAX
        and SUMA.loc[str(n), "replicate_responders"] >= SUMA.loc["all", "replicate_responders"] - BIO_TOL]
# n* must hold from n on (the criteria are checked for every larger n in the grid as well)
n_star = next((n for n in N_GRID if all(m in ok_n for m in N_GRID if m >= n)), None)
verdict = ("THRESHOLD 5 STAYS" if n_star is not None and n_star <= 5
           else f"THRESHOLD RAISED TO {n_star}" if n_star is not None else "NO n IN THE GRID MEETS BOTH CRITERIA")
print(f"\nPRE-SPECIFIED DECISION: n* = {n_star} -> {verdict}")

# ---------------- Part B: threshold sweep (descriptive) ----------------
def sweep_unit(Y0, ok, B, P, n_other, ref, nr_resp, thr_grid, n_pairs, r):
    """One unit (plate or donor). Coverage and leave-partner-out same-well similarity per threshold."""
    obs = ~np.isnan(Y0[..., 0]) & (np.abs(Y0[..., 0]) >= 0)
    entries = obs & ~ref[:, None]
    out = []
    for thr in thr_grid:
        corr = entries & (n_other >= thr)
        units = [(k, a) for k, a in zip(*np.where(corr & ok))]
        sims, sims0 = [], []
        for _ in range(n_pairs if units else 0):
            k, a = units[r.integers(len(units))]
            bs = [c for c in np.where(corr[k] & ok[k])[0] if c != a]
            if not bs:
                continue
            b = r.choice(bs)
            m = ok[k].copy(); m[a] = m[b] = False
            if not m.any():
                continue
            s = Y0[k, m].mean(0)
            sims.append(spearmanr(Y0[k, a] - B[a] * s, Y0[k, b] - B[b] * s)[0])
            sims0.append(spearmanr(Y0[k, a], Y0[k, b])[0])
        out.append(dict(threshold=thr, entries=int(entries.sum()), share_corrected=corr.sum() / max(entries.sum(), 1),
                        share_responders_corrected=(corr & nr_resp).sum() / max((entries & nr_resp).sum(), 1),
                        wells_any_corrected=int(corr.any(1).sum()),
                        same_well_uncorrected=np.median(sims0) if sims0 else np.nan,
                        same_well_corrected=np.median(sims) if sims else np.nan, pairs=len(sims)))
    return out


rowsB = []
for p in PL:
    Y0, ok, B, P, n_other = get_info(RUN[p][2])
    resp = ~RUN[p][1][0]
    for r in sweep_unit(Y0[0], ok[0], B, P[0], n_other[0], TAH[p]["ref"][0], resp, THR_GRID,
                        PAIRS_PER_PLATE // 2, rng):
        rowsB.append(dict(dataset="Tahoe", unit=p, **r))
    # genotype AUROC per threshold (carriers vs non-carriers in targeted-drug wells), if B4 objects exist
    if "GENO" in globals() and "carriers" in globals() and "rule_for" in globals():
        Y1 = Y0 - B[None, None] * P
        Y1[np.isnan(TAH[p]["Y"][..., 0])] = np.nan
        R = contrast(Y1, TAH[p]["ref"])[0]
        for _, g in GENO[GENO.plate == p].iterrows():
            hit = np.where((TAH[p]["well"] == g.well) & (TAH[p]["drug"] == g.drug))[0]
            if not len(hit):
                continue
            k = int(hit[0]); car = carriers(rule_for(g.drug)[1])
            sz = np.linalg.norm(R[k], axis=-1)
            for thr in THR_GRID:
                s = sz.copy(); s[n_other[0, k] < thr] = np.nan
                rowsB.append(dict(dataset="Tahoe genotype", unit=f"{p}:{g.well}", threshold=thr,
                                  auroc=auroc(s[car], s[~car])))
        del Y1, R
    del Y0, P
print(f"\nPart B Tahoe done | {time.time() - t0:.0f}s", flush=True)

if "INFO3" in globals() and "NR3" in globals() and "REF3" in globals():
    Y0, ok, B, P, n_other = get_info(INFO3)
    for d in range(Y0.shape[0]):
        for r in sweep_unit(Y0[d], ok[d], B, P[d], n_other[d], REF3[d], ~NR3[d], [1, 2, 3, 4],
                            PAIRS_PER_PLATE // 2, rng):
            rowsB.append(dict(dataset="OP3", unit=f"donor{d}", **r))
else:
    print("OP3 objects (INFO3, NR3, REF3) not loaded: OP3 sweep skipped.")

SW = pd.DataFrame(rowsB)
SW.to_csv(os.path.join(OUT_DIR, "min_controls_partB.csv"), index=False)
cov = SW[SW.dataset.isin(["Tahoe", "OP3"])]
SUMB = cov.groupby(["dataset", "threshold"]).agg(
    share_corrected=("share_corrected", "median"), share_responders_corrected=("share_responders_corrected", "median"),
    wells_any_corrected=("wells_any_corrected", "sum"), same_well_uncorrected=("same_well_uncorrected", "median"),
    same_well_corrected=("same_well_corrected", "median"))
if "auroc" in SW:
    ga = SW[SW.dataset == "Tahoe genotype"].groupby("threshold").auroc
    SUMB = SUMB.join(pd.DataFrame({"genotype_auroc_median": ga.median(), "genotype_wells_testable": ga.count()})
                     .rename_axis("threshold").assign(dataset="Tahoe").set_index("dataset", append=True)
                     .reorder_levels(["dataset", "threshold"]), how="left")
SUMB.to_csv(os.path.join(OUT_DIR, "min_controls_partB_summary.csv"))
print("\nPart B (descriptive; current thresholds: Tahoe 5, OP3 2):")
print(SUMB.round(3).to_string())

# ---------------- Figure ----------------
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
xs = [str(n) for n in N_GRID] + ["all"]
x = np.arange(len(xs))
ax[0].plot(x, SUMA.loc[xs, "same_well_spearman_disjoint"], "o-", color="#2b6cb0", label="corrected")
ax[0].axhline(SUMA.loc["0", "same_well_spearman_disjoint"], color="#c44e52", ls="--", lw=1, label="uncorrected")
ax[0].axhline(TECH_MAX, color="#9e9e9e", ls=":", lw=1)
ax[0].set_title("A  Same well, two non-responders\n(disjoint control sets)", fontsize=10)
ax[0].set_ylabel("median Spearman across genes")
ax[1].plot(x, SUMA.loc[xs, "replicate_responders"], "o-", color="#2f855a", label="responders on both")
ax[1].plot(x, SUMA.loc[xs, "replicate_nonresponders"], "o-", color="#805ad5", label="non-responders on both")
for col, cc in [("replicate_responders", "#2f855a"), ("replicate_nonresponders", "#805ad5")]:
    ax[1].axhline(SUMA.loc["0", col], color=cc, ls="--", lw=0.8)
ax[1].set_title("B  Plates 6 vs 14, same well\n(dashed: uncorrected)", fontsize=10)
ax[1].set_ylabel("median Pearson across genes")
for a in ax[:2]:
    a.set_xticks(x); a.set_xticklabels(xs); a.set_xlabel("internal controls used (n)")
    a.legend(frameon=False, fontsize=8); a.spines[["top", "right"]].set_visible(False)
tb = SUMB.loc["Tahoe"]
ax[2].plot(tb.index, tb.share_corrected, "o-", color="#2b6cb0", label="all entries")
ax[2].plot(tb.index, tb.share_responders_corrected, "o-", color="#c44e52", label="responder entries")
ax[2].axvline(5, color="#9e9e9e", ls=":", lw=1)
ax[2].set_ylim(0, 1); ax[2].set_xlabel("minimum number of internal controls (threshold)")
ax[2].set_ylabel("share corrected (not flagged)")
ax[2].set_title("C  Tahoe coverage by threshold", fontsize=10)
ax[2].legend(frameon=False, fontsize=8); ax[2].spines[["top", "right"]].set_visible(False)
fig.tight_layout()
png = os.path.abspath(os.path.join(OUT_DIR, "min_controls_sensitivity.png"))
fig.savefig(png, dpi=200); fig.savefig(png.replace(".png", ".pdf")); plt.show()
print("Saved:", png)
stamp(t0, "minimum internal controls")
