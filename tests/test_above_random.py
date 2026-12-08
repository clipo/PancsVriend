"""The one 'above random' rule (above_random.py, 2026-11-27).

Above random only if the paired test vs the initial grids (Holm over the
scenarios) passes AND the size floor holds: for DI a mean change of at least
one agent's move, 1/160 (2026-12-08); for the other metrics the pooled Cohen's
d >= 0.2 (2026-12-01; before that (mean - c0) / sigma0); each old rule stays
reachable by name.
"""
import numpy as np
import pytest

import above_random as ar


def _pairs(rng, n=10000):
    ini = rng.normal(0.1254, 0.033, n)
    return {
        # tiny but very consistent excess: test passes, size fails (Rule A said above)
        "tiny": (ini + 0.0003, ini),
        # large excess: both pass
        "big": (ini + rng.normal(0.05, 0.02, n), ini),
        # no change at all: test fails
        "none": (ini.copy(), ini),
    }


def test_chance_reference_is_the_monte_carlo_baseline():
    c0, sd0 = ar.chance_reference("dissimilarity_index")
    assert c0 == pytest.approx(0.12542, abs=1e-5)
    assert sd0 == pytest.approx(0.0334, abs=1e-3)


def test_both_parts_are_required():
    rec = ar.classify(_pairs(np.random.default_rng(0)), "dissimilarity_index")
    assert rec["tiny"]["passes_test"] and not rec["tiny"]["passes_size"]
    assert not rec["tiny"]["above_random"]
    assert rec["big"]["above_random"]
    assert not rec["none"]["passes_test"] and not rec["none"]["above_random"]
    assert rec["none"]["p_raw"] == 1.0                      # degenerate: all changes zero


def test_old_rules_stay_reachable():
    pairs = _pairs(np.random.default_rng(1))
    holm = ar.classify(pairs, "dissimilarity_index", rule="holm")
    assert holm["tiny"]["above_random"]                     # Rule A: test only
    floor = ar.classify(pairs, "dissimilarity_index", rule="floor")
    assert not floor["tiny"]["above_random"] and floor["big"]["above_random"]
    with pytest.raises(ValueError):
        ar.classify(pairs, "dissimilarity_index", rule="nonsense")


def test_holm_matches_step_down_definition():
    p = [0.01, 0.04, 0.03, 0.2]
    assert np.allclose(ar.holm(p), [0.04, 0.09, 0.09, 0.2])


def test_inverted_metric_direction():
    # clusters: FEWER clusters = more segregated, so a drop is a positive change
    rng = np.random.default_rng(2)
    ini = rng.normal(60, 5, 5000)
    rec = ar.classify({"s": (ini - 20, ini)}, "clusters")["s"]
    assert rec["change"] > 0 and rec["direction"] == -1


def test_d_is_pooled_like_every_other_comparison():
    # 2026-12-01: d = mean change / pooled SD of final and initial values,
    # the same Cohen's d as between two scenarios.
    rng = np.random.default_rng(3)
    ini = rng.normal(0.125, 0.033, 4000)
    fin = ini + rng.normal(0.02, 0.03, 4000)
    rec = ar.classify({"s": (fin, ini)}, "dissimilarity_index")["s"]
    want = (fin - ini).mean() / np.sqrt((fin.var(ddof=1) + ini.var(ddof=1)) / 2)
    assert rec["cohen_d"] == pytest.approx(want)
    old = ar.classify({"s": (fin, ini)}, "dissimilarity_index", d_kind="random_sd")["s"]
    assert old["cohen_d"] == pytest.approx(old["cohen_d_random_sd"])


def test_one_move_shifts_di_by_exactly_0_or_1_over_160():
    # every agent x empty-cell move on random grids: |dDI| is 0 or 1/160, never between
    from DissimilarityIndex import compute_dissimilarity_from_int_grid as di
    rng = np.random.default_rng(4)
    base = np.array([0] * 160 + [1] * 160 + [-1] * 80, dtype=np.int8)
    seen = set()
    for _ in range(3):
        g = rng.permutation(base).reshape(20, 20)
        d0 = di(g)
        agents, empties = np.argwhere(g >= 0), np.argwhere(g < 0)
        for (r, c) in agents[rng.choice(len(agents), 40, replace=False)]:
            for (r2, c2) in empties:
                h = g.copy(); h[r2, c2], h[r, c] = h[r, c], -1
                seen.add(round(abs(di(h) - d0), 9))
    assert seen == {0.0, round(1 / 160, 9)}
    assert ar.di_one_move() == 1 / 160


def test_size_floor_is_one_move_for_di_and_d_for_others():
    assert ar.size_ok("dissimilarity_index", 1 / 160, d=0.01)        # d ignored for DI
    assert not ar.size_ok("dissimilarity_index", 0.006, d=5.0)
    assert ar.size_ok("clusters", 0.001, d=-0.2)                      # others: |d| >= 0.2
    assert not ar.size_ok("clusters", 100.0, d=0.19)
    rng = np.random.default_rng(5)
    ini = rng.normal(0.125, 0.033, 10000)
    rec = ar.classify({"above": (ini + 0.0065, ini), "below": (ini + 0.006, ini)},
                      "dissimilarity_index")
    assert rec["above"]["above_random"] and not rec["above"]["passes_d"]   # d ~0.2 would have failed
    assert rec["below"]["passes_test"] and not rec["below"]["above_random"]
