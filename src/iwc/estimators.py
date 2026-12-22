"""Within-well estimators: the well mean, the signature estimator (masks, per-gene slopes, flags) and its robust
version (Huber, no responder calls)."""
import numpy as np


def _obs(Y):
    return ~np.isnan(Y[..., 0])


def centre(Y, ok):
    """Remove each (unit, cell type) mean over the wells in `ok` (all observed wells if none)."""
    D, K, C, G = Y.shape
    Y0 = np.empty_like(Y)
    for d in range(D):
        for c in range(C):
            m = ok[d, :, c]
            Y0[d, :, c] = Y[d, :, c] - (Y[d, m, c].mean(0) if m.any() else np.nanmean(Y[d, :, c], 0))
    return Y0


def contrast(Y1, ref):
    """Response against the reference wells of each unit: Y1[d] - mean(Y1[d, ref[d]])."""
    out = np.empty_like(Y1)
    for d in range(Y1.shape[0]):
        out[d] = Y1[d] - np.nanmean(Y1[d, ref[d]], 0)
    return out


def treated_median_reference(Y1, ref):
    """Response against the median of each cell type over the treated (non-reference) wells of its unit."""
    out = np.empty_like(Y1)
    for d in range(Y1.shape[0]):
        out[d] = Y1[d] - np.nanmedian(Y1[d][~ref[d]], axis=0, keepdims=True)
    return out


# ---------------------------------------------------------------- responder calls
def _fit_shared(Y0, ok, R, n_iter=30, ridge=1e-3):
    U, C, G = Y0.shape
    full = ok.all(1)
    base = Y0[full] if full.sum() > 3 * R else Y0
    _, _, Vt = np.linalg.svd(base.reshape(len(base), C * G), full_matrices=False)
    L = Vt[:R].reshape(R, C, G).transpose(1, 0, 2).copy()
    w = ok.astype(float)
    for _ in range(n_iter):
        Gm = np.einsum("crg,csg->crs", L, L)
        b = np.einsum("crg,ucg->ucr", L, Y0)
        A = np.einsum("uc,crs->urs", w, Gm) + ridge * np.eye(R)
        z = np.linalg.solve(A, np.einsum("uc,ucr->ur", w, b)[..., None])[..., 0]
        for c in range(C):
            m = ok[:, c]
            if m.sum() > R:
                L[c] = np.linalg.lstsq(z[m], Y0[m, c], rcond=None)[0]
    return z, L


def _low_rank(Y, nr, R):
    D, K, C, G = Y.shape
    obs = _obs(Y)
    ok = nr & obs
    Y0f = np.nan_to_num(centre(Y, ok)).reshape(D * K, C, G)
    z, L = _fit_shared(Y0f, ok.reshape(D * K, C), R)
    Y1 = (Y0f - np.einsum("ur,crg->ucg", z, L)).reshape(D, K, C, G)
    Y1[~obs] = np.nan
    return Y1


def _unit_score(Y1u, ref_u):
    r = Y1u - np.nanmean(Y1u[ref_u], 0)
    med = np.nanmedian(r, 0)
    sd = 1.4826 * np.nanmedian(np.abs(r - med), 0) + 1e-3
    return np.nanmean((r / sd) ** 2, -1)


def _nr_rule(sc, ref_u, k):
    med = np.nanmedian(sc, 0)
    mad = 1.4826 * np.nanmedian(np.abs(sc - med), 0)
    nr = sc <= med + k * mad
    nr[ref_u] = True
    return nr


def discover_responders(Y, ref, rank=5, rounds=2, k=3.0):
    """Non-responder mask [D, K, C] (True = does not respond), called within each unit and refined with a
    low-rank well effect, as in the paper. Reference wells are non-responders by definition."""
    nr = np.stack([_nr_rule(_unit_score(Y[d], ref[d]), ref[d], k) for d in range(len(Y))])
    for _ in range(rounds):
        Y1 = _low_rank(Y, nr, rank)
        nr = np.stack([_nr_rule(_unit_score(Y1[d], ref[d]), ref[d], k) for d in range(len(Y))])
    return nr


# ---------------------------------------------------------------- estimators
def well_mean(Y):
    """Leave-one-out mean of the other observed cell types of the well, slope one, no masks, no flags."""
    obs = _obs(Y)
    Y0 = np.nan_to_num(centre(Y, obs))
    okf = obs.astype(np.float32)
    S = np.einsum("dkc,dkcg->dkg", okf, Y0)
    n_other = okf.sum(-1)[..., None] - okf
    P = (S[:, :, None, :] - okf[..., None] * Y0) / np.maximum(n_other, 1)[..., None]
    P[n_other == 0] = 0
    Y1 = Y0 - P
    Y1[~obs] = np.nan
    return Y1


def signature(Y, nr, ridge=1e-2):
    """Signature estimator: for each entry, the mean centred profile of the OTHER non-responders of its well,
    removed with a per-gene slope per cell type. Returns the corrected array (not yet flagged) and an info dict
    (Y0 centred data, ok mask, slopes B [C, G], predicted signature P, n_other = number of internal controls)."""
    obs = _obs(Y)
    ok = nr & obs
    Y0 = np.nan_to_num(centre(Y, ok))
    okf = ok.astype(np.float32)
    S = np.einsum("dkc,dkcg->dkg", okf, Y0)
    n_other = okf.sum(-1)[..., None] - okf
    P = (S[:, :, None, :] - okf[..., None] * Y0) / np.maximum(n_other, 1)[..., None]
    P[n_other == 0] = 0
    w = okf[..., None]
    B = (w * P * Y0).sum((0, 1)) / ((w * P * P).sum((0, 1)) + ridge)
    Y1 = Y0 - B[None, None] * P
    Y1[~obs] = np.nan
    return Y1, dict(Y0=Y0, ok=ok, B=B, P=P, n_other=n_other)


# ---------------------------------------------------------------- robust signature (no responder calls)
def _safe_b(B):
    return np.where(np.abs(B) > 0.2, B, np.where(B < 0, -0.2, 0.2))


def _robust_sigma(Y0u, B, obsu):
    """Noise SD of each cell type and gene on one unit: 1.4826 x median over wells of |y - b s0|,
    with s0 the median over cell types of y / b in each well."""
    Yb = np.where(obsu[..., None], Y0u / _safe_b(B)[None], np.nan)
    s0 = np.nanmedian(Yb, 1)                                             # [K, G]
    r = np.where(obsu[..., None], np.abs(Y0u - B[None] * s0[:, None]), np.nan)
    sig = 1.4826 * np.nanmedian(r, 0)                                    # [C, G]
    sig = np.where(np.isnan(sig), np.nanmedian(sig), sig)
    return np.maximum(sig, 0.1 * np.nanmedian(sig))


def _huber_weights(Yw, Bw, Sw, k, n_iter):
    """Weighted Huber M-estimate of s over the cell types of one well; returns s [G] and a_j = w_j b_j / sigma_j^2."""
    s = np.median(Yw / _safe_b(Bw), 0)
    for _ in range(n_iter):
        r = (Yw - Bw * s) / Sw
        w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
        a = w * Bw / Sw ** 2
        s = (a * Yw).sum(0) / np.maximum((a * Bw).sum(0), 1e-12)
    r = (Yw - Bw * s) / Sw
    w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
    return s, w * Bw / Sw ** 2


def _robust_well(Yw, Bw, Sw, k, z, n_iter):
    """Leave-one-out robust correction of every cell type of one well (exact for the final IRLS weights).
    Returns corrected [n, G], variance of s^(-c) [n, G] and the share f [G] of cell types with |residual| > z SDs."""
    s, a = _huber_weights(Yw, Bw, Sw, k, n_iter)
    den = (a * Bw).sum(0)
    d_c = np.maximum(den[None] - a * Bw, 1e-12)
    s_loo = s[None] - a * (Yw - Bw * s[None]) / d_c
    V = ((a ** 2 * Sw ** 2).sum(0)[None] - a ** 2 * Sw ** 2) / d_c ** 2
    f = (np.abs((Yw - Bw * s) / Sw) > z).mean(0)
    return Yw - Bw * s_loo, V, f


def robust_signature(Y, B=None, nr=None, k=1.345, z=3.0, max_share=0.40, n_iter=20, min_types=3):
    """Robust signature estimator, which needs no responder calls (the paper's robust version).

    For each well and gene, the shared signature s is the weighted Huber M-estimate (tuning constant `k`) over the
    observed cell types of y_c = b_c s + e_c, sd(e_c) = sigma_c, with sigma_c per unit, cell type and gene from the
    median absolute residual over wells. Each entry is corrected with the leave-one-out signature,
    x_c - b_c s^(-c), exact for the final weights; its variance is sigma_c^2 + b_c^2 V^(-c).
    A (well, gene) where more than `max_share` of the cell types lie more than `z` SDs from the fit is left
    uncorrected and flagged (too many responders for the robust fit); wells with fewer than `min_types` observed
    cell types are left uncorrected and flagged as well.

    B: per-gene slopes [C, G] (e.g. info["B"] of `signature`, as in the paper); default 1 (no slopes).
    nr: optional non-responder mask, used only to centre each cell type (as in the paper's run); by default each
    (unit, cell type, gene) is centred at its median over wells, so that no responder calls are needed.
    Returns (corrected array, info) with info keys Y0, B, sigma [D, C, G], V [D, K, C, G], share [D, K, G] and
    gene_flags [D, K, G] (True = left uncorrected)."""
    obs = _obs(Y)
    D, K, C, G = Y.shape
    if nr is not None:
        Y0 = np.nan_to_num(centre(Y, nr & obs))
    else:
        Y0 = np.nan_to_num(Y - np.nanmedian(Y, axis=1, keepdims=True))
    B = np.ones((C, G)) if B is None else np.asarray(B, float)
    Y1 = Y0.copy()
    V = np.full(Y.shape, np.nan)
    share = np.full((D, K, G), np.nan)
    gflag = np.ones((D, K, G), bool)
    sigma = np.empty((D, C, G))
    for d in range(D):
        sigma[d] = _robust_sigma(Y0[d], B, obs[d])
        for kk in range(K):
            L = np.where(obs[d, kk])[0]
            if len(L) < min_types:
                continue
            corr, v, f = _robust_well(Y0[d, kk, L], B[L], sigma[d, L], k, z, n_iter)
            bad = f > max_share
            corr[:, bad] = Y0[d, kk][L][:, bad]
            Y1[d, kk, L] = corr
            V[d, kk, L] = v
            share[d, kk] = f
            gflag[d, kk] = bad
    Y1[~obs] = np.nan
    return Y1, dict(Y0=Y0, B=B, sigma=sigma, V=V, share=share, gene_flags=gflag)


def flag(Y1, info, min_controls):
    """Set entries with fewer than `min_controls` internal controls to NaN. Returns (flagged array, flag mask)."""
    fl = info["n_other"] < min_controls
    out = Y1.copy()
    out[fl] = np.nan
    return out, fl


def correct(Y, ref, method="signature", min_controls=8, nr=None, B=None, **kw):
    """One call: 'signature' (responders called if `nr` is None), 'robust' (no responder calls; see
    `robust_signature`, which takes `B` and its own keyword arguments) or 'well_mean'. Returns (corrected, info).
    `min_controls` (signature only): entries with fewer other non-responders in their well are flagged (NaN). The
    paper uses 8 for Tahoe-100M (about 50 lines per well) and 2 for Parse and OP3 (five or six cell types per well)."""
    if method == "well_mean":
        return well_mean(Y), {}
    if method == "robust":
        return robust_signature(Y, B=B, nr=nr, **kw)
    if method != "signature":
        raise ValueError("method must be 'signature', 'robust' or 'well_mean'")
    nr = discover_responders(Y, ref, **kw) if nr is None else nr
    Y1, info = signature(Y, nr)
    Y1, fl = flag(Y1, info, min_controls)
    info.update(nr=nr, flags=fl)
    return Y1, info
