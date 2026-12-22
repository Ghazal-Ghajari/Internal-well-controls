import numpy as np
import iwc
from iwc.estimators import _huber_weights, _robust_well
from test_estimators import _same_well_similarity


def test_robust_removes_shared_well_effect_without_responder_calls():
    s = iwc.simulate_screen(n_types=30, seed=11)
    Y, ref, nr = s["Y"], s["ref"], s["nr_true"]
    rng = np.random.default_rng(0)
    before = _same_well_similarity(iwc.contrast(Y, ref), nr, ref, rng)
    Y1, info = iwc.robust_signature(Y, B=s["slope"])
    after = _same_well_similarity(iwc.treated_median_reference(Y1, ref), nr, ref, rng)
    assert before > 0.5
    assert abs(after) < 0.15


def test_robust_keeps_responses():
    s = iwc.simulate_screen(n_types=30, seed=12)
    Y, ref, nr, tau = s["Y"], s["ref"], s["nr_true"], s["tau"]
    Y1, _ = iwc.correct(Y, ref, method="robust", B=s["slope"])
    R = iwc.treated_median_reference(Y1, ref)
    R0 = iwc.treated_median_reference(Y, ref)
    d, k, c = np.where(~nr)
    err1 = np.median([np.linalg.norm(R[i, j, l] - tau[i, j, l]) for i, j, l in zip(d, k, c)])
    err0 = np.median([np.linalg.norm(R0[i, j, l] - tau[i, j, l]) for i, j, l in zip(d, k, c)])
    assert err1 < err0


def test_robust_leave_one_out_is_exact_for_final_weights():
    rng = np.random.default_rng(3)
    n, G = 12, 5
    Yw, Bw, Sw = rng.normal(size=(n, G)), rng.uniform(0.6, 1.4, (n, G)), rng.uniform(0.5, 1.5, (n, G))
    corr, _, _ = _robust_well(Yw, Bw, Sw, 1.345, 3.0, 20)
    _, a = _huber_weights(Yw, Bw, Sw, 1.345, 20)
    for c in range(n):
        m = np.arange(n) != c
        s_c = (a[m] * Yw[m]).sum(0) / (a[m] * Bw[m]).sum(0)
        assert np.allclose(corr[c], Yw[c] - Bw[c] * s_c)


def test_robust_flags_genes_where_most_types_respond():
    s = iwc.simulate_screen(n_types=30, all_respond=(5,), response_sd=3.0, seed=13)
    Y1, info = iwc.robust_signature(s["Y"], B=s["slope"])
    assert info["gene_flags"][:, 5].mean() > 0.5
    assert info["gene_flags"][:, 10].mean() < 0.1
