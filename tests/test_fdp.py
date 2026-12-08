import numpy as np
import pytest

from decoyfs import fdp as F


def test_paired_statistic_picks_the_matching_copy():
    p = 4
    c = np.arange(3 * p, dtype=float)
    idx = dict(real=np.arange(p), rand=np.arange(p, 2 * p), shad=np.arange(2 * p, 4 * p))
    c = np.concatenate([np.arange(p) + 10.0, np.zeros(p), np.arange(p), 2 * np.arange(p)])
    assert np.allclose(F.paired_statistic(c, idx, 0), 10.0)
    assert np.allclose(F.paired_statistic(c, idx, 1), 10.0 - np.arange(p))
    with pytest.raises(ValueError):
        F.paired_statistic(c, idx, 2)


def test_select_knockoff_controls_fdp_on_symmetric_nulls():
    rng = np.random.default_rng(0)
    p_sig, p_null = 40, 400
    W = np.r_[rng.uniform(3, 6, p_sig), rng.normal(0, 1, p_null)]
    sel = F.select_knockoff(W, 0.10)
    assert (sel < p_sig).sum() >= 30
    assert (sel >= p_sig).sum() <= 0.2 * max(1, len(sel))
    assert len(F.select_knockoff(rng.normal(0, 1, 50), 0.05)) == 0


def test_select_pooled_is_monotone_in_q_and_conservative():
    rng = np.random.default_rng(2)
    p, m, B = 200, 2, 6
    sig = np.arange(p) < 30
    reals = [np.where(sig, rng.normal(3, 0.5, p), rng.normal(0, 1, p)) for _ in range(B)]
    shads = [rng.normal(0, 1, p * m) for _ in range(B)]
    sizes = [len(F.select_pooled(reals, shads, q)) for q in (0.05, 0.10, 0.20)]
    assert sizes == sorted(sizes) and sizes[0] > 0
    sel = F.select_pooled(reals, shads, 0.10)
    assert (sel >= 30).sum() <= 0.10 * len(sel) + 1
    assert len(F.select_pooled([rng.normal(0, 1, 50)], [rng.normal(0, 1, 50)], 0.05)) == 0


def test_pi0_storey_and_matched_variants():
    rng = np.random.default_rng(3)
    p, m, B = 400, 2, 4
    sig = np.arange(p) < 120
    reals = [np.where(sig, rng.normal(3, 0.5, p), rng.normal(0, 1, p)) for _ in range(B)]
    shads = [rng.normal(0, 1, p * m) for _ in range(B)]
    Rm = np.mean(reals, axis=0)
    pi = F.pi0_storey(Rm, np.concatenate(shads))
    assert 0.5 < pi <= 1.0
    assert F.pi0_storey(rng.normal(0, 1, 300), rng.normal(0, 1, 3000)) > 0.85
    base = F.select_pooled(reals, shads, 0.05)
    assert len(F.select_pooled(reals, shads, 0.05, pi0="storey")) >= len(base)
    assert len(F.select_pooled(reals, shads, 0.05, pi0=0.5)) >= len(base)
    assert len(F.select_pooled(reals, shads, 0.05, matched=True, pi0="storey")) > 50
    with pytest.raises(ValueError):
        F.select_pooled(reals, shads, 0.05, pi0="x")
    with pytest.raises(ValueError):
        F.select_pooled(reals, shads, 0.05, pi0=1.5)


def test_gknock_control_and_seeded_synthetic_names():
    import decoyfs
    from decoyfs.bench.data import load_dataset, split_seeded
    from decoyfs.controls import build_controls
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(120, 6))
    Z[:, 1] = Z[:, 0] + 0.3 * rng.normal(size=120)
    X, idx = build_controls(Z, rng, ("random", "gknock"))
    assert "gknock" in decoyfs.list_controls() and X.shape[0] == 120 and len(idx["shad"]) == 6
    assert np.all(np.isfinite(X))
    with pytest.raises(ValueError):
        build_controls(Z, rng, ("random", "shadow", "gknock"))
    assert split_seeded("syn07_s3") == ("syn07", 3) and split_seeded("wdbc") == ("wdbc", 0)
    a, b, c = load_dataset("syn01"), load_dataset("syn01_s1"), load_dataset("syn01_s1")
    assert b.name == "syn01_s1" and not np.array_equal(a.X, b.X) and np.array_equal(b.X, c.X)


def test_ebh_agrees_with_simple_cases_and_is_stable():
    assert len(F.ebh(np.zeros(10), 0.1)) == 0
    E = np.r_[np.full(5, 1000.0), np.zeros(95)]
    assert set(F.ebh(E, 0.1)) == set(range(5))
    rng = np.random.default_rng(1)
    Ws = [np.r_[rng.uniform(2, 5, 30), rng.normal(0, 1, 200)] for _ in range(8)]
    sel = F.select_ebh(Ws, 0.10)
    assert (sel < 30).sum() >= 20 and (sel >= 30).sum() <= 3
    assert len(F.select_ebh([rng.normal(0, 1, 100) for _ in range(5)], 0.1)) == 0
