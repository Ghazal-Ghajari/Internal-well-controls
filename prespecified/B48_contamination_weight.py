# B48. Hierarchical estimator with a contamination term for wells with few internal controls.
#
# WHY. In B47 (criteria A and C passed; B failed), the out-of-plate discrepancy between the internal mean and the
#   prior was much larger in wells with few internal controls (V_hat about 0.060 with 1-4 controls, 0.029 with 5-9,
#   0.012 with >= 10). In such wells most lines respond, so the remaining "non-responders" can include missed
#   responders (Proposition 3 (iii)), and s* gave them too much weight. This version is written AFTER seeing B47, so it
#   is a second, separately reported version, and it is judged only on outcomes that B47 did not look at (Tests D, G).
#
# PRE-SPECIFIED BEFORE RUNNING (upload this file to GitHub BEFORE running it; the criteria below are the record):
#   Estimator. As B47, with an extra variance kappa for the internal mean in wells with few controls:
#       s*_k = m + w (s_int - m),   w_g = V_g / (V_g + sigma2_g / n + kappa_g),   kappa_g = phi[bin(N)] * V_g,
#   where N is the number of internal controls of the well (bins 1-4, 5-9, 10-19; phi = 0 for N >= 20, so Tests A and
#   C of B47, whose wells all have >= 20 controls, are unchanged by construction), and n the number of controls used
#   for the entry. Posterior variance P_g = V_g q_g / (V_g + q_g), q_g = sigma2_g / n + kappa_g. phi[bin] is estimated
#   WITHOUT the target plate, from the B47 out-of-plate errors (VROWS) of wells in that bin:
#       phi[bin] = max(0, mean over wells and genes of (e2 - sigma2_g / N - V_g) / mean over genes of V_g).
#   Identifying assumption: the excess discrepancy in low-control wells belongs to the internal mean, not to the prior.
#   Tests D and G check it with outcomes that do not rest on it.
#   Test D (primary; all 14 plates). Real wells with 3 <= N <= 19 controls. Each control line in turn is held out as the
#     target; the signature is estimated from the other N - 1 controls; error = mean over genes of
#     (y_held - B_held * estimate)^2, averaged over held-out lines within a well, then over wells. If missed responders
#     are shared by the held-out line, this test favours the internal mean, so it is conservative for s*_k.
#     Criterion D: mean error of s*_k < mean error of s* (B47) over all wells with 3-19 controls.
#   Test G (primary; all 14 plates). Genotype AUROC (carriers vs non-carriers of the drug's target variant, B4 rules)
#     of the response size ||x - median of treated wells of that line|| in every drug well with >= 2 carriers and >= 2
#     non-carriers, for each method; priors from the leave-one-plate-out fits (g+t here is cross-fitted, MODEL[p]).
#     Criterion G1: median AUROC of s*_k + B g >= median AUROC of g+t (cross-fitted) - 0.01 (same wells).
#     Criterion G2: median AUROC of s*_k >= median AUROC of within-well (flags at 8) - 0.01 (same wells).
#     Descriptive: the same for the wells with < 8 controls (flagged), with their count.
#   Test B (secondary; plates 6 and 14; data already seen in B47, so no new criterion): the B47 table with s*_k and
#     s*_k + g added, phi estimated without plates 6 and 14.
#
# Run right after B47 in the same kernel (uses PL, STAT, MODEL, MODEL_B, HYP, VR, E2, prior, s_star, parts, pear,
# PA, PB, match). After a restart: Restore, threshold-8 cell, B19c, B47, then this. About 1-3 minutes.
t0 = time.time()
assert all(x in globals() for x in ["MODEL", "MODEL_B", "HYP", "VR", "E2", "prior", "match"]), "run B47 first"
from scipy.stats import wilcoxon

BINS = [("1-4", 1, 4), ("5-9", 5, 9), ("10-19", 10, 19)]


def bin_of(N):
    for lab, lo, hi in BINS:
        if lo <= N <= hi:
            return lab
    return None                                             # N = 0 (no internal mean) or N >= 20 (phi = 0)


def phi_without(excl):
    """phi[bin] from the B47 out-of-plate errors of plates not in excl; sigma2 and V of the first excluded plate."""
    sig2, V, _ = HYP[excl[0]]
    keep = ~VR.plate.isin(excl).values
    phi, cnt = {}, {}
    for lab, lo, hi in BINS:
        sel = keep & (VR.n.values >= lo) & (VR.n.values <= hi)
        cnt[lab] = int(sel.sum())
        if sel.sum() == 0:
            phi[lab] = 0.0; continue
        exc = (E2[sel] - sig2[None, :] / VR.n.values[sel, None] - V[None, :]).mean()
        phi[lab] = max(float(exc / V.mean()), 0.0)
    return phi, cnt


PHI = {p: phi_without([p])[0] for p in PL}
PHI_B = phi_without([PA, PB])[0]
PH = pd.DataFrame(PHI).T
print("phi (extra variance of the internal mean, in units of V), leave-one-plate-out: min / median / max over plates")
print(PH.agg(["min", "median", "max"]).round(2).to_string())
print("wells per bin (all plates):", {lab: int(((VR.n >= lo) & (VR.n <= hi)).sum()) for lab, lo, hi in BINS})


def kappa(p, N, phi=None):
    lab = bin_of(N)
    ph = (PHI[p] if phi is None else phi).get(lab, 0.0) if lab else 0.0
    return ph * HYP[p][1]


def s_star_k(p, m, Vp, s_int, n, kap):
    if n == 0:
        return m, Vp
    q = HYP[p][0] / n + kap
    w = Vp / (Vp + q)
    return m + w * (s_int - m), Vp * q / (Vp + q)


# ---------------- Test D: leave-one-control-out in real wells with 3-19 controls ----------------
rowsD = []
for p in PL:
    Y0, ok, B, ref, obs = parts(p)
    for k in range(Y0.shape[0]):
        ctrl = np.where(ok[k] & obs[k])[0]
        N = len(ctrl)
        if ref[k] or N < 3 or N > 19:
            continue
        m, Vp = prior(p, k)
        kap = kappa(p, N)
        tot = Y0[k, ctrl].sum(0)
        e = {"within-well": 0.0, "s*": 0.0, "s*_k": 0.0, "outside only (n = 0)": 0.0}
        for a in ctrl:
            s_int = (tot - Y0[k, a]) / (N - 1)
            est = {"within-well": s_int, "s*": s_star(p, m, Vp, s_int, N - 1)[0],
                   "s*_k": s_star_k(p, m, Vp, s_int, N - 1, kap)[0], "outside only (n = 0)": m}
            for name, v in est.items():
                e[name] += float(((Y0[k, a] - B[a] * v) ** 2).mean()) / N
        rowsD.append(dict(plate=p, well=str(TAH[p]["well"][k]), N=N, bin=bin_of(N), **e))
D = pd.DataFrame(rowsD)
MD = ["within-well", "s*", "s*_k", "outside only (n = 0)"]
TD = D.groupby("bin")[MD].mean().reindex([b[0] for b in BINS])
TD["wells"] = D.groupby("bin").size()
TD.loc["all 3-19"] = list(D[MD].mean()) + [len(D)]
print(f"\nTest D: leave-one-control-out error per gene (wells with 3-19 controls, {len(D)} wells)")
print(TD.round(5).to_string())
D_ok = bool(D["s*_k"].mean() < D["s*"].mean())
print(f"  s*_k better than s* in {(D['s*_k'] < D['s*']).mean():.0%} of wells | "
      f"Wilcoxon p = {wilcoxon(D['s*_k'], D['s*']).pvalue:.2g}" if len(D) > 5 else "")
print(f"  D (mean error of s*_k < s* over wells with 3-19 controls): {'PASS' if D_ok else 'FAIL'}")


# ---------------- one corrector for Tests G and B ----------------
def correct_all(p, methods, model, phi):
    """Corrected entries [K, C, G] per method, minus the treated-well median of each line; and N per well."""
    Y0, ok, B, ref, obs = parts(p)
    g, t, npos, _ = model
    out = {m_: np.full_like(Y0, np.nan) for m_ in methods}
    Nw = np.zeros(Y0.shape[0], int)
    for k in range(Y0.shape[0]):
        if ref[k]:
            continue
        m, Vp = prior(p, k, model)
        w = str(TAH[p]["well"][k]); gk = g.get(str(KEY[p][k]), 0.0)
        ctrl = np.where(ok[k] & obs[k])[0]
        N = len(ctrl); Nw[k] = N
        tot = Y0[k, ctrl].sum(0) if N else 0.0
        kap = kappa(p, N, phi)
        for c in np.where(obs[k])[0]:
            isc = bool(ok[k, c])
            nn = N - isc
            s_int = (tot - Y0[k, c] * isc) / nn if nn else 0.0
            x, b = Y0[k, c], B[c]
            for m_ in methods:
                if m_ == "uncorrected":
                    v = x
                elif m_ == "within-well (flags at 8)":
                    v = x - b * s_int if nn >= 8 else x
                elif m_ == "g+t (cross-fitted)" or m_ == "g+t (paper)":
                    if nn >= 8:
                        v = x - b * s_int + b * gk
                    else:
                        v = x - b * t[w] if npos.get(w, 0) >= MINPOS else x
                elif m_ == "s*":
                    v = x - b * s_star(p, m, Vp, s_int, nn)[0]
                elif m_ == "s*_k":
                    v = x - b * s_star_k(p, m, Vp, s_int, nn, kap)[0]
                elif m_ == "s*_k + g":
                    v = x - b * s_star_k(p, m, Vp, s_int, nn, kap)[0] + b * gk
                elif m_ == "s* + g":
                    v = x - b * s_star(p, m, Vp, s_int, nn)[0] + b * gk
                elif m_ == "pool (uncorrected + g)":
                    v = x + b * gk
                out[m_][k, c] = v
    for m_ in methods:
        out[m_] = out[m_] - np.nanmedian(out[m_][~ref], axis=0, keepdims=True)
    return out, Nw


# ---------------- Test G: genotype AUROC on all 14 plates ----------------
if "rule_for" not in globals() or "carriers" not in globals():
    VARIANT_RULES = {
        "KRAS G12C": (["adagrasib", "sotorasib", "divarasib"], {"KRAS"}, r"G12C"),
        "KRAS G12D": (["mrtx1133"], {"KRAS"}, r"G12D"),
        "EGFR activating": (["osimertinib", "almonertinib", "erlotinib", "gefitinib", "afatinib", "dacomitinib",
                             "lazertinib", "furmonertinib", "icotinib", "aumolertinib", "befotertinib"],
                            {"EGFR"}, r"L858R|T790M|G719|L861Q|E746|L747|del|ins"),
        "BRAF V600": (["vemurafenib", "dabrafenib", "encorafenib"], {"BRAF"}, r"V600"),
        "MAPK active": (["trametinib", "cobimetinib", "binimetinib", "selumetinib", "mirdametinib"],
                        {"BRAF", "KRAS", "NRAS", "HRAS"}, r"V600|G12|G13|Q61"),
        "PIK3CA hotspot": (["alpelisib", "inavolisib"], {"PIK3CA"}, r"H1047|E545|E542"),
    }
    if "var" not in globals():
        CL = pd.read_parquet(os.path.join(TAHOE_META, "cell_line_metadata.parquet"))
        var = {l: list(zip(g_.Driver_Gene_Symbol.astype(str).str.upper(),
                           g_.Driver_ProtEffect_or_CdnaEffect.astype(str)))
               for l, g_ in CL.groupby(CL.cell_name.astype(str))}

    def rule_for(drug):
        d = str(drug).lower()
        for name, rule in VARIANT_RULES.items():
            if any(x in d for x in rule[0]):
                return name, rule
        return None, None

    def carriers(rule):
        _, genes, rx = rule
        return np.array([any(g_ in genes and re.search(rx, e_) for g_, e_ in var.get(l, [])) for l in LINES])

MG = ["uncorrected", "within-well (flags at 8)", "g+t (cross-fitted)", "s*", "s*_k", "s*_k + g"]
rowsG = []
for p in PL:
    T = TAH[p]
    wells_g = []
    for k, d in enumerate(T["drug"]):
        name, rule = rule_for(d)
        if rule is None or T["ref"][0, k]:
            continue
        car = carriers(rule)
        if car.sum() >= 2 and (~car).sum() >= 2:
            wells_g.append((k, d, name, car))
    if not wells_g:
        continue
    OUTp, Nw = correct_all(p, MG, MODEL[p], PHI[p])
    for k, d, name, car in wells_g:
        row = dict(plate=p, well=str(T["well"][k]), drug=d, variant=name, N=int(Nw[k]))
        for m_ in MG:
            sz = np.linalg.norm(OUTp[m_][k], axis=-1)
            row[m_] = auroc(sz[car], sz[~car])
        rowsG.append(row)
GG = pd.DataFrame(rowsG).dropna(subset=MG)
GG["flagged"] = GG.N < 8
TG = pd.DataFrame({"all": GG[MG].median(), "flagged (< 8 controls)": GG[GG.flagged][MG].median(),
                   "unflagged": GG[~GG.flagged][MG].median()})
print(f"\nTest G: genotype AUROC, median over drug wells ({len(GG)} wells, {int(GG.flagged.sum())} flagged)")
print(TG.round(3).to_string())
G1 = bool(GG["s*_k + g"].median() >= GG["g+t (cross-fitted)"].median() - 0.01)
G2 = bool(GG["s*_k"].median() >= GG["within-well (flags at 8)"].median() - 0.01)
print(f"  G1 (s*_k + g >= g+t cross-fitted - 0.01): {'PASS' if G1 else 'FAIL'}")
print(f"  G2 (s*_k >= within-well - 0.01): {'PASS' if G2 else 'FAIL'}")
if GG.flagged.sum() > 0:
    print("  flagged wells (descriptive):")
    print(GG[GG.flagged][["plate", "well", "drug", "N"] + MG].round(3).to_string(index=False))

# ---------------- Test B (secondary; seen data): B47 table with s*_k added ----------------
MB = ["uncorrected", "within-well (flags at 8)", "s*", "s*_k", "g+t (paper)", "s* + g", "s*_k + g",
      "pool (uncorrected + g)"]
OA, NA_ = correct_all(PA, MB, MODEL_B, PHI_B)
OB, NB_ = correct_all(PB, MB, MODEL_B, PHI_B)
nrA, nrB = RUN[PA][1][0], RUN[PB][1][0]
rowsB2 = []
for k, j in match:
    for c in range(nrA.shape[1]):
        a_, b_ = OA["uncorrected"][k, c], OB["uncorrected"][j, c]
        if np.isnan(a_[0]) or np.isnan(b_[0]) or nrA[k, c] or nrB[j, c]:
            continue
        nA_ = NA_[k] - bool(RUN[PA][2]["ok"][0][k, c]); nB_ = NB_[j] - bool(RUN[PB][2]["ok"][0][j, c])
        rec = dict(flagged=bool(nA_ < 8 or nB_ < 8))
        for m_ in MB:
            rec[m_] = pear(OA[m_][k, c], OB[m_][j, c])
        rowsB2.append(rec)
BB2 = pd.DataFrame(rowsB2)
SB2 = BB2.groupby("flagged")[MB].median().T
SB2.columns = ["unflagged" if not c else "flagged at 8" for c in SB2.columns]
SB2["all"] = BB2[MB].median()
print(f"\nTest B (secondary, seen in B47): plates 6 and 14 ({BB2.flagged.sum()} flagged, {(~BB2.flagged).sum()} "
      "unflagged); median Pearson between plates; phi without plates 6 and 14:", {k_: round(v, 2) for k_, v in PHI_B.items()})
print(SB2.round(3).to_string())

print(f"\nSummary: D {'PASS' if D_ok else 'FAIL'} | G1 {'PASS' if G1 else 'FAIL'} | G2 {'PASS' if G2 else 'FAIL'}")
PH.to_csv(os.path.join(OUT_DIR, "B48_phi.csv")); TD.to_csv(os.path.join(OUT_DIR, "B48_testD.csv"))
GG.to_csv(os.path.join(OUT_DIR, "B48_testG_wells.csv"), index=False); TG.to_csv(os.path.join(OUT_DIR, "B48_testG.csv"))
SB2.to_csv(os.path.join(OUT_DIR, "B48_testB.csv"))
print(f"Saved B48_*.csv in {OUT_DIR} | {time.time()-t0:.0f}s")
