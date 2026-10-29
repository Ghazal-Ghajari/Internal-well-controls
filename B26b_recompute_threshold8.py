# B26b. Recompute the headline Tahoe numbers with MIN_CONTROLS["tahoe"] = 8 (pre-specified consequence of B26, commit 1bc2550)
#
# B26 gave n* = 8, so the threshold is raised from 5 to 8. This cell recomputes, side by side for 5 and 8, the
# Tahoe numbers that the proposal and Paper 2 report for the within-well estimator:
#   (1) technical: two non-responding lines of the same well (DMSO reference, Spearman), all 14 plates;
#   (2) replicate plates 6 and 14, same well (treated-well median reference, Pearson): non-responders on both,
#       responders on both, and the share of responder entries that are flagged;
#   (3) genotype AUROC (carriers vs non-carriers) over the targeted-drug wells, if GENO from B4 is loaded;
#   (4) the drug-position graph (share of drugs linked to DMSO, median resistance), since flagged wells drop out.
# Threshold 5 must reproduce the earlier numbers (0.56 -> 0.01; 0.46 -> 0.08; 0.69 -> 0.61; 0.683 / 0.654; 94%).
# Results go to new files (*_min8.csv); nothing written earlier is overwritten. The registered confirmatory test
# (B20) stays as registered (threshold 5). Run in the same kernel after B26 (or after setup, cell 1, Restore, B19c).
t0 = time.time()
from scipy.stats import spearmanr
from scipy.sparse.csgraph import connected_components

PL = sorted(TAH, key=lambda s: int(re.sub(r"\D", "", s)))
THRS = [5, 8]
rng = np.random.default_rng(SEED + 262)


def pear(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def corrected_unflagged(p):
    """Signature-corrected array [1,K,C,G] before flagging, and n_other [K,C]."""
    info = RUN[p][2]
    Y0, ok, B = info["Y0"], info["ok"], info["B"]
    okf = ok.astype(np.float32)
    n_other = info["n_other"] if "n_other" in info else okf.sum(-1)[..., None] - okf
    if "P" in info:
        P = info["P"]
    else:
        S = np.einsum("dkc,dkcg->dkg", okf, Y0)
        P = (S[:, :, None, :] - okf[..., None] * Y0) / np.maximum(n_other, 1)[..., None]
        P[n_other == 0] = 0
    Y1 = Y0 - B[None, None] * P
    Y1[np.isnan(TAH[p]["Y"][..., 0])] = np.nan
    return Y1, n_other[0]


def med_ref(Y, T):
    return Y[0] - np.nanmedian(Y[0][~T["ref"][0]], axis=0, keepdims=True)


rows = []
# ---------------- (1) technical, all plates
for p in PL:
    T = TAH[p]
    nr = RUN[p][1][0]
    Y1, n_oth = corrected_unflagged(p)
    R0 = contrast(RUN[p][0]["naive"], T["ref"])[0]
    obs = ~np.isnan(T["Y"][0, :, :, 0])
    for thr in THRS:
        Yf = Y1.copy(); Yf[0][n_oth < thr] = np.nan
        R1 = contrast(Yf, T["ref"])[0]
        keep = nr & obs & (n_oth >= thr); keep[T["ref"][0]] = False
        units = list(zip(*np.where(keep)))
        v0, v1 = [], []
        for _ in range(500):
            k, a = units[rng.integers(len(units))]
            bs = [c for c in np.where(keep[k])[0] if c != a]
            if not bs:
                continue
            b = rng.choice(bs)
            v0.append(spearmanr(R0[k, a], R0[k, b])[0]); v1.append(spearmanr(R1[k, a], R1[k, b])[0])
        rows.append(dict(check="technical: non-responders, same well (Spearman, DMSO ref)", threshold=thr, plate=p,
                         uncorrected=np.median(v0), corrected=np.median(v1), n=len(v1)))
    del Y1, R0
TECH = pd.DataFrame(rows)

# ---------------- (2) replicate plates 6 and 14
PA, PB = "plate6", "plate14"
TA, TB = TAH[PA], TAH[PB]
pos_b = {(w, key): j for j, (w, key) in enumerate(zip(TB["well"], KEY[PB]))}
match = [(k, pos_b[(w, key)]) for k, (w, key) in enumerate(zip(TA["well"], KEY[PA]))
         if (w, key) in pos_b and not TA["ref"][0, k]]
nrA, nrB = RUN[PA][1][0], RUN[PB][1][0]
YA, nA = corrected_unflagged(PA)
YB, nB = corrected_unflagged(PB)
U_A, U_B = med_ref(RUN[PA][0]["naive"], TA), med_ref(RUN[PB][0]["naive"], TB)
rep = []
for thr in THRS:
    FA = YA.copy(); FA[0][nA < thr] = np.nan
    FB = YB.copy(); FB[0][nB < thr] = np.nan
    CA, CB = med_ref(FA, TA), med_ref(FB, TB)
    for grp in ["non-responders on both", "responders on both"]:
        u, c_, n_all = [], [], 0
        for k, j in match:
            for c in range(nrA.shape[1]):
                if np.isnan(U_A[k, c, 0] + U_B[j, c, 0]):
                    continue
                both = (nrA[k, c] and nrB[j, c]) if grp.startswith("non") else (not nrA[k, c] and not nrB[j, c])
                if not both:
                    continue
                n_all += 1
                if np.isnan(CA[k, c, 0] + CB[j, c, 0]):
                    continue
                u.append(pear(U_A[k, c], U_B[j, c])); c_.append(pear(CA[k, c], CB[j, c]))
        rep.append(dict(threshold=thr, group=grp, entries_total=n_all, entries_corrected=len(c_),
                        share_flagged=1 - len(c_) / max(n_all, 1),
                        uncorrected_same_entries=np.median(u) if u else np.nan,
                        corrected=np.median(c_) if c_ else np.nan))
REP = pd.DataFrame(rep)
del YA, YB, FA, FB, CA, CB

# ---------------- (3) genotype AUROC (needs GENO, carriers, rule_for from B4)
geno = []
if all(x in globals() for x in ["GENO", "carriers", "rule_for"]):
    for p in sorted(set(GENO.plate)):
        T = TAH[p]
        Y1, n_oth = corrected_unflagged(p)
        R0 = contrast(RUN[p][0]["naive"], T["ref"])[0]
        for _, g in GENO[GENO.plate == p].iterrows():
            hit = np.where((T["well"] == g.well) & (T["drug"] == g.drug))[0]
            if not len(hit):
                continue
            k = int(hit[0]); car = carriers(rule_for(g.drug)[1])
            s0 = np.linalg.norm(R0[k], axis=-1)
            for thr in THRS:
                Yf = Y1.copy(); Yf[0][n_oth < thr] = np.nan
                s1 = np.linalg.norm(contrast(Yf, T["ref"])[0, k], axis=-1)
                ok_k = ~np.isnan(s1)
                testable = (car & ok_k).sum() >= 2 and (~car & ok_k).sum() >= 2
                geno.append(dict(threshold=thr, plate=p, well=g.well, drug=g.drug, variant=g.variant,
                                 testable=testable, naive=auroc(s0[car], s0[~car]),
                                 signature=auroc(s1[car], s1[~car]) if testable else np.nan))
        del Y1, R0
    GEN = pd.DataFrame(geno)
else:
    GEN = pd.DataFrame()
    print("GENO / carriers not loaded (run B4 for the genotype AUROC): (3) skipped.")

# ---------------- (4) drug-position graph with the signatures that survive the threshold
REF_K = {k for q in TAH for k, r in zip(KEY[q], TAH[q]["ref"][0]) if r}


def graph_summary(thr):
    E = []
    for q in PL:
        ok = RUN[q][2]["ok"][0]
        nwell = ok.sum(1)
        E += [(KEY[q][j], TAH[q]["well"][j]) for j in range(len(KEY[q])) if nwell[j] >= thr]
    drugs = sorted({d for d, _ in E}); pos = sorted({w for _, w in E})
    nid = {("d", d): i for i, d in enumerate(drugs)}; nid.update({("w", w): len(drugs) + i for i, w in enumerate(pos)})
    A = np.zeros((len(nid), len(nid)))
    for d, w in E:
        i, j = nid[("d", d)], nid[("w", w)]; A[i, j] += 1; A[j, i] += 1
    anchors = [nid[("d", d)] for d in drugs if d in REF_K]
    ncomp, lab = connected_components(A > 0, directed=False)
    okc = {lab[a] for a in anchors}
    idx = [i for i in range(len(A)) if i not in set(anchors) and lab[i] in okc]
    L = np.diag(A.sum(1)) - A
    R = np.full(len(A), np.inf)
    if idx:
        R[idx] = np.diag(np.linalg.inv(L[np.ix_(idx, idx)]))
    Rd = np.array([R[nid[("d", d)]] for d in drugs if d not in REF_K])
    fin = np.isfinite(Rd)
    return dict(threshold=thr, drugs=len(Rd), components=ncomp, linked_to_DMSO=fin.mean(),
                median_R=np.median(Rd[fin]) if fin.any() else np.inf)


GR = pd.DataFrame([graph_summary(thr) for thr in THRS])

# ---------------- report
pd.set_option("display.width", 250)
TS = TECH.groupby("threshold")[["uncorrected", "corrected"]].median()
print("(1) Technical, two non-responding lines in the same well (median over 14 plates):")
print(TS.round(3).to_string())
print("\n(2) Replicate plates 6 vs 14, same well, treated-well median reference:")
print(REP.round(3).to_string(index=False))
if len(GEN):
    print("\n(3) Genotype AUROC over targeted-drug wells:")
    gs = GEN.groupby("threshold").agg(wells=("drug", "size"), testable=("testable", "sum"),
                                      naive_all=("naive", "median"), signature_testable=("signature", "median"))
    print(gs.round(3).to_string())
    print(GEN[GEN.testable].groupby(["threshold", "variant"])[["naive", "signature"]].median().round(3).to_string())
print("\n(4) Drug-position graph (wells with at least `threshold` non-responders):")
print(GR.round(3).to_string(index=False))

TECH.to_csv(os.path.join(OUT_DIR, "headline_technical_min8.csv"), index=False)
REP.to_csv(os.path.join(OUT_DIR, "headline_replicate_min8.csv"), index=False)
GR.to_csv(os.path.join(OUT_DIR, "headline_graph_min8.csv"), index=False)
if len(GEN):
    GEN.to_csv(os.path.join(OUT_DIR, "headline_genotype_min8.csv"), index=False)
stamp(t0, "headline numbers at threshold 5 and 8")
