# B25. Equal-n check of the position-only predictor (Aim 3a pilot; abstract and Claim 4 of the proposal)
#
# PRE-SPECIFIED BEFORE RUNNING (commit this cell to git before running it):
#   Primary: uncorrected targets, DMSO reference, all matched entries. For each entry, the position-only predictor is
#   rebuilt from k wells drawn at random from the other drugs at that position, where k = the number of wells behind
#   "same drug, other position" for that entry (100 draws; median correlation over draws).
#   If the equal-n position-only predictor still beats the same drug at another position in more than 60% of matched
#   entries, the claim stays with the new number. Otherwise it is weakened to: "the position-only advantage is largely
#   the lower noise of an average", and the abstract and Claim 4 are rewritten accordingly.
#   Reported alongside (not part of the decision): treated-well reference, perturbation-specific part (line mean
#   removed), responders, and the win rate by k.
#
# Framework: leave one plate out, as in B24 (predictors from the other 13 plates, uncorrected targets). For uncorrected
# targets the three-way split of B16 only reduces the training plates, so its numbers (86% and 89%) are the comparison.
# Needs: setup, cell 1 functions (contrast), Restore, B19c. ~3-6 minutes.
# Fix after commit 105d9f3: the drug-key column is now 'drug_key' (it had the same name, 'drug', as the drug
# predictor's correlation). Same seed, draws, predictors and decision rule.
t0 = time.time()
from scipy.stats import wilcoxon

PL = sorted(TAH, key=lambda s: int(re.sub(r"\D", "", s)))
TR = {p: np.where(~TAH[p]["ref"][0])[0] for p in TAH}
N_DRAWS = 100
THRESH = 0.60
rng = np.random.default_rng(SEED + 25)


def med_ref(Y, T):
    return Y[0] - np.nanmedian(Y[0][~T["ref"][0]], axis=0, keepdims=True)


def rowcorr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


REFS = {"DMSO ref": lambda Y, q: contrast(Y, TAH[q]["ref"])[0], "treated median": lambda Y, q: med_ref(Y, TAH[q])}
print(f"Pre-specified: equal-n position-only wins in > {THRESH:.0%} of matched entries "
      f"(uncorrected, DMSO ref, all) -> claim stays with the new number; otherwise it is weakened.\n")

out = []
for rname, fr in REFS.items():
    Rt = {q: fr(RUN[q][0]["naive"], q).astype(np.float32) for q in PL}
    for p in PL:
        Tr = [q for q in PL if q != p]
        line_mean = np.nanmean(np.concatenate([Rt[q][TR[q]] for q in Tr]), 0)
        for k in TR[p]:
            w, key = TAH[p]["well"][k], KEY[p][k]
            pos = [Rt[q][j] for q in Tr for j in np.where(TAH[q]["well"] == w)[0]
                   if KEY[q][j] != key and not TAH[q]["ref"][0, j]]
            drg = [Rt[q][j] for q in Tr for j in np.where(KEY[q] == key)[0] if TAH[q]["well"][j] != w]
            if not pos or not drg:
                continue
            kd = len(drg)
            y = Rt[p][k]
            ok = ~np.isnan(y[:, 0])
            P = np.stack(pos)                                   # [n_pos, C, G]
            D = np.nanmean(drg, 0)
            ok &= ~np.isnan(D[:, 0]) & ~np.isnan(np.nanmean(P, 0)[:, 0])
            if not ok.any():
                continue
            lm = line_mean[ok]
            yo, Do = y[ok], D[ok]
            r_drug, r_drug_d = rowcorr(yo, Do), rowcorr(yo - lm, Do - lm)
            Pall = np.nanmean(P, 0)[ok]
            r_all, r_all_d = rowcorr(yo, Pall), rowcorr(yo - lm, Pall - lm)
            m = min(kd, len(P))
            draws, draws_d = [], []
            for _ in range(N_DRAWS):
                Pe = np.nanmean(P[rng.choice(len(P), m, replace=False)], 0)[ok]
                draws.append(rowcorr(yo, Pe)); draws_d.append(rowcorr(yo - lm, Pe - lm))
            draws, draws_d = np.array(draws), np.array(draws_d)    # [draws, lines]
            r_eq, r_eq_d = np.nanmedian(draws, 0), np.nanmedian(draws_d, 0)
            win_eq = np.nanmean(draws > r_drug[None], 0)            # share of draws in which the position wins
            nr = RUN[p][1][0][k][ok]
            for i, c in enumerate(np.where(ok)[0]):
                out.append((rname, p, w, key, c, bool(nr[i]), kd, len(P), m < kd,
                            r_drug[i], r_all[i], r_eq[i], win_eq[i], r_drug_d[i], r_all_d[i], r_eq_d[i]))
    del Rt
    print(rname, f"{time.time() - t0:.0f}s", flush=True)

EQ = pd.DataFrame(out, columns=["reference", "plate", "well", "drug_key", "line", "nonresponder", "k_drug", "n_pos",
                               "pos_fewer_than_k", "drug", "pos_all", "pos_equal_n", "draw_win_share",
                               "drug_delta", "pos_all_delta", "pos_equal_n_delta"])
EQ.to_csv(os.path.join(OUT_DIR, "benchmark_equal_n.csv.gz"), index=False)
print(f"\nMatched entries per reference: {EQ.groupby('reference').size().to_dict()} | "
      f"entries where fewer position wells than k exist: {EQ.pos_fewer_than_k.mean():.1%}")

rows = []
for rname, sub0 in EQ.groupby("reference"):
    for subset, sub in [("all", sub0), ("responders", sub0[~sub0.nonresponder])]:
        for part, (cd, ca, ce) in [("whole response", ("drug", "pos_all", "pos_equal_n")),
                                   ("perturbation-specific", ("drug_delta", "pos_all_delta", "pos_equal_n_delta"))]:
            d_all, d_eq = sub[ca] - sub[cd], sub[ce] - sub[cd]
            rows.append(dict(reference=rname, entries=subset, part=part, n=len(sub),
                             position_wins_all_wells=(d_all > 0).mean(), position_wins_equal_n=(d_eq > 0).mean(),
                             median_diff_all_wells=d_all.median(), median_diff_equal_n=d_eq.median(),
                             wilcoxon_p_equal_n=wilcoxon(d_eq).pvalue if len(sub) > 10 else np.nan))
RES = pd.DataFrame(rows)
RES.to_csv(os.path.join(OUT_DIR, "benchmark_equal_n_summary.csv"), index=False)
pd.set_option("display.width", 250)
print("\nPosition-only against the same drug at another position (diff = position - drug):")
print(RES.round(3).to_string(index=False))

# win rate by k (uncorrected, DMSO ref, whole response)
sub = EQ[EQ.reference == "DMSO ref"].copy()
sub["k_bin"] = pd.cut(sub.k_drug, [0, 1, 2, 3, 5, 10, 1000], labels=["1", "2", "3", "4-5", "6-10", ">10"])
byk = sub.groupby("k_bin", observed=True).apply(lambda g: pd.Series(dict(
    entries=len(g), position_wins_all_wells=((g.pos_all - g.drug) > 0).mean(),
    position_wins_equal_n=((g.pos_equal_n - g.drug) > 0).mean(), median_pos_equal_n=g.pos_equal_n.median(),
    median_pos_all=g.pos_all.median(), median_drug=g.drug.median())))
byk.to_csv(os.path.join(OUT_DIR, "benchmark_equal_n_by_k.csv"))
print("\nBy k, the number of wells behind the drug predictor (DMSO ref, whole response):")
print(byk.round(3).to_string())

prim = RES[(RES.reference == "DMSO ref") & (RES.entries == "all") & (RES.part == "whole response")].iloc[0]
verdict = "CLAIM STAYS" if prim.position_wins_equal_n > THRESH else "CLAIM WEAKENED"
print(f"\nPRE-SPECIFIED DECISION: equal-n position-only wins in {prim.position_wins_equal_n:.1%} of {int(prim.n)} entries "
      f"(all wells: {prim.position_wins_all_wells:.1%}) -> {verdict}")

fig, ax = plt.subplots(figsize=(6, 4.2))
x = np.arange(len(byk))
ax.plot(x, byk.position_wins_all_wells, "o-", color="#c44e52", label="position only, all wells")
ax.plot(x, byk.position_wins_equal_n, "o-", color="#2b6cb0", label="position only, same number of wells as the drug")
ax.axhline(0.5, color="k", ls=":", lw=.8); ax.axhline(THRESH, color="#9e9e9e", ls="--", lw=.8)
ax.set_xticks(x); ax.set_xticklabels([f"{i}\n(n={int(n)})" for i, n in zip(byk.index, byk.entries)], fontsize=8)
ax.set_xlabel("wells behind the same-drug predictor (k)"); ax.set_ylabel("share of entries where the position wins")
ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
png = os.path.abspath(os.path.join(OUT_DIR, "benchmark_equal_n.png"))
fig.savefig(png, dpi=200); fig.savefig(png.replace(".png", ".pdf")); plt.show()
print("Saved:", png)
stamp(t0, "equal-n position check")
