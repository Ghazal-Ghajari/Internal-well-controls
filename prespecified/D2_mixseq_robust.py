# D2. Robust well signature on MIX-Seq (McFarland et al. 2020): an independent screen, never analyzed here before.
#
# PRE-SPECIFIED BEFORE RUNNING (upload this file to GitHub BEFORE running it; the criteria below are the record).
# Data. Each MIX-Seq condition is one culture of a pool of cancer cell lines (24 lines in expt1, 99 in expt3, ~50 in
#   expt2), sequenced and demultiplexed by SNPs. A "well" here is one condition. Cells with cell_quality == "normal".
#   Pseudobulk per (condition, line): summed counts, log2(CPM + 1); lines with >= 20 cells in every condition used
#   from that experiment; genes: the 2,000 with the highest minimum mean CPM over those lines, per experiment.
# Noise. Delta method for counts on the log2(CPM + 1) scale: v0 = x / (ln2 (x + lib / 1e6))^2, x the summed count of
#   the gene in the entry and lib its library size. One overdispersion factor per line, phi_c = median over genes and
#   conditions of (half1 - half2)^2 / (v0(half1) + v0(half2)), divided by 0.4549 (the median of chi-square with
#   one degree of freedom), from a random split of the entry's cells into two halves
#   (fixed seed). Noise variance of an entry = phi_c x v0.
#   This is sampling noise only: MIX-Seq has no replicate conditions from which line-specific well variation could
#   be estimated. No responder calls, no slopes (b = 1: too few conditions to fit them).
# Estimator. As D1: per condition and gene, weighted Huber M-estimate (k = 1.345) of s over the lines, entry corrected
#   with the exact leave-one-out estimate, variance V^(-c) as in D1. Comparator: the well mean (all other lines).
# T1 (primary; semi-synthetic). Targets: DMSO_6hr of expt1 and of expt3. Added profiles, line-specific: for the same
#   line, y(drug, 24 h) - y(DMSO, 24 h) of the same experiment (expt1: trametinib, bortezomib, idasanutlin; expt3:
#   trametinib, dabrafenib, navitoclax, BRD3379; drug drawn at random per line), so no added profile uses the target.
#   A share q in {0.1, 0.3, 0.5} of the lines receives one; 20 random draws per target and q. Recovered response =
#   corrected modified entry minus the same entry corrected in the unmodified target; relative error =
#   ||recovered - added|| / ||added||; median over injected entries of a draw, then over draws and targets.
#   T1a: robust < well mean at q = 0.1 and 0.3.   T1b: robust <= 0.10 at q = 0.1 and <= 0.20 at q = 0.3.
#   q = 0.5 and one profile shared by all injected lines are descriptive.
# T2 (primary; technical). expt2, sgLACZ and sgOR2J2, two negative-control knockouts: per line, the difference
#   between the two conditions after each is corrected; for 300 random pairs of lines (each corrected with a robust
#   signature fitted without both), Spearman across genes; median <= 0.05. Uncorrected and well mean are reported.
# T3 (descriptive, not a criterion). Same pair: z = (x_LACZ - x_OR2J2) / sqrt(noise_1 + noise_2 + V_1 + V_2); share
#   of genes with |z| <= 1.96, mean over lines. The noise covers sampling only, so coverage below 0.95 measures the
#   line-specific well variation that the intervals omit here.
# Descriptive. expt1 DMSO_6hr vs Untreated_6hr (T2 and T3 as above; DMSO may itself act weakly).
# Overall: MIX-Seq replicates the held-out Tahoe result if T1a, T1b and T2 are all met.
#
# Standalone; run from the Proposal3 folder in aim2_mixseq.ipynb after C0 and C4 (data in data/mixseq/). ~10-20 min,
# mostly reading the matrix files.
import os, time, glob
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

t0 = time.time()
SEED = 0
ROOT = "data/mixseq"
HK, N_IT, MINC, NG, NREP = 1.345, 20, 20, 2000, 20
QS = [0.1, 0.3, 0.5]
rng = np.random.default_rng(SEED + 72)
EXPTS = {
    "expt1": ["DMSO_6hr_expt1", "DMSO_24hr_expt1", "Untreated_6hr_expt1", "Trametinib_24hr_expt1",
              "Bortezomib_24hr_expt1", "Idasanutlin_24hr_expt1"],
    "expt3": ["DMSO_6hr_expt3", "DMSO_24hr_expt3", "Trametinib_24hr_expt3", "Dabrafenib_24hr_expt3",
              "Navitoclax_24hr_expt3", "BRD3379_24hr_expt3"],
    "expt2": ["sgLACZ_expt2", "sgOR2J2_expt2"],
}
DRUGS = {"expt1": ["Trametinib_24hr_expt1", "Bortezomib_24hr_expt1", "Idasanutlin_24hr_expt1"],
         "expt3": ["Trametinib_24hr_expt3", "Dabrafenib_24hr_expt3", "Navitoclax_24hr_expt3", "BRD3379_24hr_expt3"]}


def read_mtx(path):
    with open(path) as f:
        n_head = 0
        for line in f:
            n_head += 1
            if not line.startswith("%"):
                nr, nc, _ = map(int, line.split())
                break
    d = pd.read_csv(path, sep=" ", skiprows=n_head, header=None, dtype={0: np.int32, 1: np.int32, 2: np.float32})
    return sp.csr_matrix((d[2].values, (d[0].values - 1, d[1].values - 1)), shape=(nr, nc))   # genes x cells


def load_condition(name):
    d = glob.glob(os.path.join(ROOT, name, "**", "matrix.mtx"), recursive=True)[0]
    d = os.path.dirname(d)
    X = read_mtx(os.path.join(d, "matrix.mtx")).T.tocsr()                        # cells x genes
    bc = pd.read_csv(os.path.join(d, "barcodes.tsv"), header=None)[0].astype(str).values
    genes = pd.read_csv(os.path.join(d, "genes.tsv"), header=None, sep="\t")
    sym = genes[1].astype(str).values if genes.shape[1] > 1 else genes[0].astype(str).values
    cl = pd.read_csv(os.path.join(d, "classifications.csv"))
    cl["barcode"] = cl["barcode"].astype(str)
    idx = pd.Series(np.arange(len(bc)), index=bc)
    m = cl.barcode.isin(idx.index)
    if m.mean() < 0.9:                                   # barcodes may carry a channel suffix in one file only
        base = pd.Series(np.arange(len(bc)), index=[b.split("_")[0] for b in bc])
        cl["key"] = cl.barcode.str.split("_").str[0]
        cl = cl[cl.key.isin(base.index)]
        rows = base.loc[cl.key].values
    else:
        cl = cl[m]
        rows = idx.loc[cl.barcode].values
    keep = (cl.cell_quality.values == "normal")
    return X[rows[keep]], cl.singlet_ID.values[keep].astype(str), sym


def pseudobulk(conds):
    """conds: {name: (X, lines)} -> per name dict of full / half1 / half2 summed counts and cell numbers per line."""
    out = {}
    for name, (X, lines) in conds.items():
        u = np.unique(lines)
        half = rng.integers(0, 2, len(lines))
        res = {}
        for l in u:
            r = np.where(lines == l)[0]
            h = half[r]
            res[l] = dict(n=len(r), full=np.asarray(X[r].sum(0)).ravel(),
                          h1=np.asarray(X[r[h == 0]].sum(0)).ravel(), h2=np.asarray(X[r[h == 1]].sum(0)).ravel(),
                          n1=int((h == 0).sum()), n2=int((h == 1).sum()))
        out[name] = res
    return out


def build(expt):
    conds = {n: load_condition(n) for n in EXPTS[expt]}
    print(f"{expt}: read {len(conds)} conditions | {time.time()-t0:.0f}s", flush=True)
    sym = conds[EXPTS[expt][0]][2]
    PB = pseudobulk({n: (v[0], v[1]) for n, v in conds.items()})
    lines = sorted(set.intersection(*[{l for l, r in PB[n].items() if r["n"] >= MINC and r["n1"] >= 5 and r["n2"] >= 5}
                                      for n in PB]))
    cpm = lambda v: v / max(v.sum(), 1) * 1e6
    mean_l = np.vstack([np.mean([cpm(PB[n][l]["full"]) for n in PB], 0) for l in lines])
    g = np.argsort(-mean_l.min(0))[:NG]
    def v0(v):
        x = v[g]; L = max(v.sum(), 1)
        return x / (np.log(2) * (x + L / 1e6)) ** 2 + 1e-6
    Y, V0, R = {}, {}, []
    for n in PB:
        Y[n] = np.vstack([np.log2(cpm(PB[n][l]["full"])[g] + 1) for l in lines])
        V0[n] = np.vstack([v0(PB[n][l]["full"]) for l in lines])
        h1 = np.vstack([np.log2(cpm(PB[n][l]["h1"])[g] + 1) for l in lines])
        h2 = np.vstack([np.log2(cpm(PB[n][l]["h2"])[g] + 1) for l in lines])
        vh = np.vstack([v0(PB[n][l]["h1"]) + v0(PB[n][l]["h2"]) for l in lines])
        R.append((h1 - h2) ** 2 / vh)
    phi = np.median(np.stack(R), axis=(0, 2)) / 0.4549                                 # median of chi2(1) = 0.4549
    NOISE = {n: phi[:, None] * V0[n] for n in PB}
    print(f"{expt}: {len(lines)} lines, {len(g)} genes | {time.time()-t0:.0f}s", flush=True)
    return dict(Y=Y, NOISE=NOISE, lines=lines, genes=np.asarray(sym)[g])


def huber(Yw, Sw):
    s = np.median(Yw, 0)
    for _ in range(N_IT):
        r = (Yw - s) / Sw
        w = np.where(np.abs(r) <= HK, 1.0, HK / np.maximum(np.abs(r), 1e-12))
        a = w / Sw ** 2
        s = (a * Yw).sum(0) / a.sum(0)
    r = (Yw - s) / Sw
    w = np.where(np.abs(r) <= HK, 1.0, HK / np.maximum(np.abs(r), 1e-12))
    return s, w / Sw ** 2


def robust_correct(Yw, Sw):
    s, a = huber(Yw, Sw)
    den = a.sum(0)
    d_c = np.maximum(den[None] - a, 1e-12)
    s_loo = s[None] - a * (Yw - s[None]) / d_c
    V = ((a ** 2 * Sw ** 2).sum(0)[None] - a ** 2 * Sw ** 2) / d_c ** 2
    return Yw - s_loo, V


def wellmean_correct(Yw):
    return Yw - (Yw.sum(0)[None] - Yw) / (len(Yw) - 1)


rel = lambda est, tru: float(np.linalg.norm(est - tru) / max(np.linalg.norm(tru), 1e-12))
D = {e: build(e) for e in EXPTS}

# ---------------- T1 ----------------
rows = []
for e in ("expt1", "expt3"):
    d = D[e]
    tgt = f"DMSO_6hr_{e}"
    Yw, Sw = d["Y"][tgt], np.sqrt(d["NOISE"][tgt])
    base = {"robust": robust_correct(Yw, Sw)[0], "well mean": wellmean_correct(Yw)}
    prof = {dr: d["Y"][dr] - d["Y"][f"DMSO_24hr_{e}"] for dr in DRUGS[e]}
    L = len(d["lines"])
    for q in QS:
        m = int(round(q * L))
        for rep in range(NREP):
            inj = rng.choice(L, m, replace=False)
            for kind in ("line-specific", "shared"):
                add = np.zeros_like(Yw)
                if kind == "shared":
                    sh = prof[rng.choice(DRUGS[e])][rng.choice(inj)]
                for i in inj:
                    add[i] = sh if kind == "shared" else prof[rng.choice(DRUGS[e])][i]
                Ym = Yw + add
                mod = {"robust": robust_correct(Ym, Sw)[0], "well mean": wellmean_correct(Ym)}
                for meth, Cm in mod.items():
                    rows.append(dict(expt=e, q=q, rep=rep, kind=kind, method=meth,
                                     rel_error=float(np.median([rel(Cm[i] - base[meth][i], add[i]) for i in inj]))))
T1 = pd.DataFrame(rows)
tab = T1.groupby(["kind", "q", "method"]).rel_error.median().unstack("method")
print("\nT1: relative error of the recovered response (median over draws and the two targets)")
print(tab.round(3).to_string())
print(T1[T1.kind == "line-specific"].groupby(["expt", "q", "method"]).rel_error.median().unstack("method").round(3).to_string())
ls = tab.loc["line-specific"]
T1a = bool(all(ls.loc[q, "robust"] < ls.loc[q, "well mean"] for q in (0.1, 0.3)))
T1b = bool(ls.loc[0.1, "robust"] <= 0.10 and ls.loc[0.3, "robust"] <= 0.20)
print(f"  T1a (robust < well mean at q = 0.1, 0.3): {'PASS' if T1a else 'FAIL'}")
print(f"  T1b (robust <= 0.10 at q = 0.1 and <= 0.20 at q = 0.3): {'PASS' if T1b else 'FAIL'}")


# ---------------- T2 and T3 on a pair of control conditions ----------------
def control_pair(e, A, B, n_pairs=300):
    d = D[e]
    YA, YB = d["Y"][A], d["Y"][B]
    SA, SB = np.sqrt(d["NOISE"][A]), np.sqrt(d["NOISE"][B])
    L = len(d["lines"])
    sp_r, sp_u, sp_m = [], [], []
    for _ in range(n_pairs):
        a, b = rng.choice(L, 2, replace=False)
        keep = np.array([i for i in range(L) if i not in (a, b)])
        sA, _ = huber(YA[keep], SA[keep]); sB, _ = huber(YB[keep], SB[keep])
        da, db = (YA[a] - sA) - (YB[a] - sB), (YA[b] - sA) - (YB[b] - sB)
        sp_r.append(spearmanr(da, db)[0])
        ua, ub = YA[a] - YB[a], YA[b] - YB[b]
        sp_u.append(spearmanr(ua - ua.mean(), ub - ub.mean())[0])
        mA, mB = YA[keep].mean(0), YB[keep].mean(0)
        sp_m.append(spearmanr((YA[a] - mA) - (YB[a] - mB), (YA[b] - mA) - (YB[b] - mB))[0])
    CA, VA = robust_correct(YA, SA); CB, VB = robust_correct(YB, SB)
    z = (CA - CB) / np.sqrt(SA ** 2 + SB ** 2 + VA + VB)
    cov = float(np.mean(np.mean(np.abs(z) <= 1.96, 1)))
    return dict(robust=float(np.median(sp_r)), uncorrected=float(np.median(sp_u)), well_mean=float(np.median(sp_m)),
                coverage=cov, lines=L)


P2 = control_pair("expt2", "sgLACZ_expt2", "sgOR2J2_expt2")
P1 = control_pair("expt1", "DMSO_6hr_expt1", "Untreated_6hr_expt1")
print("\nT2 / T3: two control conditions (median Spearman between two lines' differences; coverage of |z| <= 1.96)")
print(pd.DataFrame({"sgLACZ vs sgOR2J2 (primary)": P2, "DMSO vs untreated, 6 h (descriptive)": P1}).round(3).to_string())
T2ok = bool(P2["robust"] <= 0.05)
print(f"  T2 (robust <= 0.05): {'PASS' if T2ok else 'FAIL'} | T3 coverage (descriptive): {P2['coverage']:.3f}")
ALL = T1a and T1b and T2ok
print(f"\nSummary: T1a {'PASS' if T1a else 'FAIL'} | T1b {'PASS' if T1b else 'FAIL'} | T2 {'PASS' if T2ok else 'FAIL'}"
      f"  ->  {'MIX-Seq REPLICATES' if ALL else 'not replicated'}")
OUTD = "results/cache/aim2_mixseq"; os.makedirs(OUTD, exist_ok=True)
T1.to_csv(os.path.join(OUTD, "D2_T1.csv"), index=False)
pd.DataFrame({"expt2": P2, "expt1": P1}).to_csv(os.path.join(OUTD, "D2_T2_T3.csv"))
print(f"Saved {OUTD} | {time.time()-t0:.0f}s")
