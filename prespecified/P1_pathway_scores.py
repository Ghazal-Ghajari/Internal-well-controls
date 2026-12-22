# P1. Pathway responses (PROGENy) before and after the within-well correction, all 14 Tahoe plates.
# Upload to GitHub prespecified/ BEFORE running. Written after P0 (gene coverage and counts only; no outcome seen).
#
# STATUS: descriptive. The analysis is not a confirmatory test: MPAS (MAPK output) and the genotype AUROC of every
# targeted drug, alpelisib included, have been seen before (Figure 2, Tables S18 and S19). The expectations below are
# written before the run so that the report can say which held and which did not; the results are reported whatever
# they are, every drug class included (BRAF inhibitors too), and marked as not fixed in advance in the paper.
#
# Data and method (nothing else changes from the 14-plate analysis):
#   47 lines, released labels (plate 13 DMSO at B11, B12), responder calls made on the 2,000 analysed genes (set A) on
#   each plate itself, threshold of eight internal controls; flagged entries are left out of every comparison.
#   Genes: the PROGENy footprint genes (top 500 per pathway, decoupler) that are expressed in all 47 lines (minimum
#   mean CPM >= 1; P0), corrected gene by gene with the same masks and their own per-gene slopes (as in L1).
#   Score: PROGENy weighted mean of an entry's response over the footprint genes of a pathway; response = profile minus
#   reference. Primary reference: each line's median over the treated wells of its plate; also the DMSO reference
#   (mean of the two DMSO wells), reported alongside.
#   Methods: uncorrected and the within-well signature estimator. g + t is not rerun here: for MAPK its effect is
#   already reported with MPAS (Table S18).
#   Pathways: target pathways MAPK (KRAS G12C, BRAF and MEK inhibitors) and PI3K (alpelisib). Controls: all other
#   PROGENy pathways except EGFR (overlaps with MAPK). For MEK inhibitors, JAK-STAT, NFkB and TNFa are not controls
#   (MEK inhibitors induce interferon and MHC programmes in Tahoe-100M; Zhang et al. 2026).
#
# Expectations, written before the run (E1 to E5):
#   E1 Adagrasib (KRAS G12C): the MAPK score of carriers is below zero before and after correction, and the corrected
#      carrier median keeps at least half of its uncorrected size.
#   E2 MEK inhibitors: the MAPK score of non-carriers is below zero before correction, and the within-well estimator
#      moves it toward zero (corrected size below half of uncorrected): the shared response is removed, the stated
#      limit of the method.
#   E3 BRAF inhibitors: the MAPK score of carriers is below zero before and after correction. No gain is expected
#      (genotype AUROC 0.62 to 0.58 already seen).
#   E4 Alpelisib: descriptive only (3 wells, 4 carrier lines).
#   E5 Agreement of the same drug on two plates at DIFFERENT positions (carrier lines; Pearson over the pathway-score
#      profile of the 13 pathways other than EGFR): the corrected agreement is not lower than the uncorrected one by
#      more than 0.05 (median paired difference >= -0.05), with a 95% interval from a bootstrap over plates (as
#      Table S43). Same-position pairs are reported alongside (descriptive; they share the well signature).
#   Descriptive: specificity, the carrier versus non-carrier AUROC on the target pathway (lower score in carriers =
#   higher AUROC) against the median over the control pathways of max(AUROC, 1 - AUROC), before and after correction (the within-well step subtracts nearly the same from both groups,
#   so this is not a measure of gain); all pathways for all targeted wells.
#
# Run in aim2_extend_analysis.ipynb after cells 3, 6, 28 and 31 (TP, LINES, genes_common, TAH) and P0 (PG, NAMES,
# mins). About 10 to 20 minutes (responder calls and the correction on all 14 plates). SEED as in the setup cell.
import re, time
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

t0 = time.time()
MIN_CTRL = 8
B_BOOT = 2_000
rng = np.random.default_rng(SEED + 101)

# ---------- labels: released (plate 13 DMSO at B11, B12) ----------
dmw = {p: sorted(np.asarray(T["well"])[np.asarray(T["ref"][0], bool)]) for p, T in TAH.items()}
assert dmw["plate13"] == ["B11", "B12"], f"plate 13 DMSO wells are {dmw['plate13']}: not the released labels"

# ---------- genes: PROGENy footprint expressed in all lines ----------
PATHS = sorted(PG.pathway.unique())
pos = {g: i for i, g in enumerate(NAMES)}
EXPR_IDX = np.where(mins >= 1.0)[0]
GSET = sorted(set(EXPR_IDX) & {pos[g] for g in PG.gene if g in pos})
gname = NAMES[GSET]
W = np.zeros((len(PATHS), len(GSET)))
gi = {g: j for j, g in enumerate(gname)}
for r in PG.itertuples():
    if r.gene in gi:
        W[PATHS.index(r.pathway), gi[r.gene]] = r.weight
print(f"genes scored: {len(GSET)} | per pathway:", dict(zip(PATHS, (W != 0).sum(1))))
WN = W / np.maximum(np.abs(W).sum(1, keepdims=True), 1e-12)      # weighted mean


def tensor(p, idx):
    ob, b = TP[p]
    li_ = {l: i for i, l in enumerate(LINES)}
    smp = sorted(ob["sample"].unique(), key=lambda s: (str(ob[ob["sample"] == s].well.iat[0]), s))
    si = {s: i for i, s in enumerate(smp)}
    cp = to_cpm(b[:, genes_common].X)[:, idx].toarray()          # CPM over the common genes, as in cell 31
    Y = np.full((1, len(smp), len(LINES), len(idx)), np.nan, np.float32)
    for i, (s, l, n) in enumerate(zip(ob["sample"], ob.line, ob.n_cells)):
        if l in li_ and n >= MIN_CELLS["tahoe"]:
            Y[0, si[s], li_[l]] = np.log2(cp[i] + 1)
    return Y


def references(Y, ref):
    """Y: (W, C, G). Returns response to the treated-well median and to the DMSO mean."""
    r = np.asarray(ref, bool)
    tr = np.nanmedian(Y[~r], axis=0)
    dm = np.nanmean(Y[r], axis=0)
    return {"treated median": Y - tr[None], "DMSO": Y - dm[None]}


# ---------- carriers (same rules as B4) ----------
VARIANT_RULES = {
    "KRAS G12C": (["adagrasib", "sotorasib", "divarasib"], {"KRAS"}, r"G12C"),
    "BRAF V600": (["vemurafenib", "dabrafenib", "encorafenib"], {"BRAF"}, r"V600"),
    "MAPK active": (["trametinib", "cobimetinib", "binimetinib", "selumetinib", "mirdametinib"],
                    {"BRAF", "KRAS", "NRAS", "HRAS"}, r"V600|G12|G13|Q61"),
    "PIK3CA hotspot": (["alpelisib", "inavolisib"], {"PIK3CA"}, r"H1047|E545|E542"),
}
TARGET = {"KRAS G12C": "MAPK", "BRAF V600": "MAPK", "MAPK active": "MAPK", "PIK3CA hotspot": "PI3K"}
CL = pd.read_parquet(os.path.join(TAHOE_META, "cell_line_metadata.parquet"))
var = {l: list(zip(g.Driver_Gene_Symbol.astype(str).str.upper(), g.Driver_ProtEffect_or_CdnaEffect.astype(str)))
       for l, g in CL.groupby(CL.cell_name.astype(str))}


def rule_for(drug):
    d = str(drug).lower()
    for name, rule in VARIANT_RULES.items():
        if any(x in d for x in rule[0]):
            return name, rule
    return None, None


def carriers(rule):
    _, genes, rx = rule
    return np.array([any(g in genes and re.search(rx, e) for g, e in var.get(l, [])) for l in LINES])


# ---------- correction and scores, plate by plate ----------
SC = {}      # (plate, method, reference) -> scores (W, C, pathways)
for p, T in TAH.items():
    nr = discover(T["Y"], T["ref"])                      # responder calls on set A, own plate
    Y = tensor(p, GSET)
    Y1, info = m_signature(Y, nr)
    Y1F, FL = flag(Y1, info, MIN_CTRL)
    Y1F = np.where(np.asarray(FL)[..., None], np.nan, Y1F)
    for m, Z in [("uncorrected", Y[0]), ("signature", Y1F[0])]:
        for rname, R in references(Z, T["ref"][0]).items():
            SC[(p, m, rname)] = np.einsum("wcg,pg->wcp", np.nan_to_num(R), WN) + np.where(np.isnan(R[..., :1]), np.nan, 0)
    print(f"{p} done | {time.time() - t0:.0f}s", flush=True)

# ---------- E1 to E4 and specificity: targeted wells ----------
rows = []
for p, T in TAH.items():
    for k, d in enumerate(T["drug"]):
        name, rule = rule_for(d)
        if rule is None or T["ref"][0, k] or name not in TARGET:
            continue
        car = carriers(rule)
        if car.sum() < 2 or (~car).sum() < 2:
            continue
        tp = PATHS.index(TARGET[name])
        ctrl = [i for i, q in enumerate(PATHS) if q not in ("EGFR", TARGET[name])
                and not (name == "MAPK active" and q in ("JAK-STAT", "NFkB", "TNFa"))]
        for rname in ["treated median", "DMSO"]:
            for m in ["uncorrected", "signature"]:
                S = SC[(p, m, rname)][k]                    # (C, pathways)
                ok = ~np.isnan(S[:, 0]) & ~np.isnan(SC[(p, "signature", rname)][k][:, 0])   # same lines for both
                def au(i):
                    a, b = S[ok & car, i], S[ok & ~car, i]
                    return mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) > 1 and len(b) > 1 else np.nan
                rows.append(dict(plate=p, well=T["well"][k], drug=d, variant=name, target=TARGET[name],
                                 reference=rname, method=m, n_car=int((ok & car).sum()), n_non=int((ok & ~car).sum()),
                                 target_car=np.nanmedian(S[ok & car, tp]), target_non=np.nanmedian(S[ok & ~car, tp]),
                                 auroc_target=1 - au(tp),            # lower score in carriers = higher AUROC
                                 auroc_controls=np.nanmedian([abs(au(i) - 0.5) + 0.5 for i in ctrl])))
PW = pd.DataFrame(rows)
PW.to_csv(os.path.join(OUT_DIR, "pathway_targeted_wells_P1.csv"), index=False)
SUM = PW.groupby(["reference", "variant", "method"]).agg(
    wells=("well", "size"), target_car=("target_car", "median"), target_non=("target_non", "median"),
    auroc_target=("auroc_target", "median"), auroc_controls=("auroc_controls", "median")).round(3)
print("\nTargeted wells, medians over wells (score of the target pathway; AUROC of carriers vs non-carriers):")
print(SUM.to_string())

# ---------- E5: agreement at different positions (carrier lines) ----------
CTRL13 = [i for i, q in enumerate(PATHS) if q != "EGFR"]
inst = {}
for p, T in TAH.items():
    for k, d in enumerate(T["drug"]):
        name, rule = rule_for(d)
        if rule is not None and name in TARGET and not T["ref"][0, k]:
            inst.setdefault((d, name), []).append((p, k))
units = []
for (d, name), L in inst.items():
    car = np.where(carriers(VARIANT_RULES[name]))[0]
    for x in range(len(L)):
        for y in range(x + 1, len(L)):
            (p1, k1), (p2, k2) = L[x], L[y]
            same = TAH[p1]["well"][k1] == TAH[p2]["well"][k2]
            for c in car:
                row = dict(drug=d, variant=name, line=LINES[c], p1=p1, p2=p2, same=same)
                for m in ["uncorrected", "signature"]:
                    a = SC[(p1, m, "treated median")][k1, c, CTRL13]; b = SC[(p2, m, "treated median")][k2, c, CTRL13]
                    row[m] = np.nan if (np.isnan(a).any() or np.isnan(b).any()) else np.corrcoef(a, b)[0, 1]
                units.append(row)
U = pd.DataFrame(units).dropna(subset=["uncorrected", "signature"])
U["pair"] = U.drug + "|" + U.line
plates = sorted(set(U.p1) | set(U.p2)); pid = {q: i for i, q in enumerate(plates)}


def med_pair(V, w=None):
    w = np.ones(len(V)) if w is None else w
    d = (V.signature - V.uncorrected).to_numpy() * w
    g = pd.DataFrame({"pair": V.pair.values, "w": w, "wd": d}).groupby("pair").sum()
    g = g[g.w > 0]
    return np.nan if g.empty else float(np.median(g.wd / g.w))


e5 = []
for same, lab in [(False, "different positions"), (True, "same position")]:
    V = U[U.same == same]
    if V.empty:
        continue
    i1, i2 = V.p1.map(pid).to_numpy(), V.p2.map(pid).to_numpy()
    boot = []
    for _ in range(B_BOOT):
        cnt = np.bincount(rng.integers(0, len(plates), len(plates)), minlength=len(plates))
        boot.append(med_pair(V, (cnt[i1] * cnt[i2]).astype(float)))
    boot = np.array(boot); boot = boot[~np.isnan(boot)]
    per = V.groupby("pair")[["uncorrected", "signature"]].mean()
    e5.append(dict(positions=lab, pairs=V.pair.nunique(), plate_pairs=len(V),
                   uncorrected=per.uncorrected.median(), signature=per.signature.median(), diff=med_pair(V),
                   ci_lo=np.percentile(boot, 2.5), ci_hi=np.percentile(boot, 97.5)))
E5 = pd.DataFrame(e5)
E5.to_csv(os.path.join(OUT_DIR, "pathway_agreement_P1.csv"), index=False)
print("\nE5. Same drug on two plates, carrier lines, pathway-score profile (treated-well reference):")
print(E5.round(3).to_string(index=False))

# ---------- verdicts (as written above) ----------
t = SUM.loc["treated median"]
def g(v, m, c):
    try: return float(t.loc[(v, m), c])
    except KeyError: return np.nan
e1 = g("KRAS G12C", "uncorrected", "target_car") < 0 and g("KRAS G12C", "signature", "target_car") < 0 and \
     abs(g("KRAS G12C", "signature", "target_car")) >= 0.5 * abs(g("KRAS G12C", "uncorrected", "target_car"))
e2 = g("MAPK active", "uncorrected", "target_non") < 0 and \
     abs(g("MAPK active", "signature", "target_non")) < 0.5 * abs(g("MAPK active", "uncorrected", "target_non"))
e3 = g("BRAF V600", "uncorrected", "target_car") < 0 and g("BRAF V600", "signature", "target_car") < 0
dp = E5[E5.positions == "different positions"]
e5v = bool(len(dp)) and float(dp["diff"].iloc[0]) >= -0.05
print(f"\nE1 adagrasib carriers keep MAPK: {e1} | E2 MEK shared response removed: {e2} | "
      f"E3 BRAF carriers MAPK below zero: {e3} | E4 alpelisib: descriptive | E5 no loss at different positions: {e5v}")
print(f"[{time.time() - t0:.0f}s]")
