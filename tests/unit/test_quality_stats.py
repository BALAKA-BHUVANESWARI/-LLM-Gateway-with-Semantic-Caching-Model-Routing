"""The statistics helpers shared by the live sampler and the offline evaluation tools."""
import math

import numpy as np
import pytest

from app.quality.stats import (BAND_LABELS, bootstrap_ci, cohens_kappa, paired_proportion_ci, similarity_band, spearman,
                               two_proportion_test, wilson_interval)


def test_wilson_interval_matches_known_values_and_edge_cases():
    lo, hi = wilson_interval(8, 10)
    assert (round(lo, 3), round(hi, 3)) == (0.49, 0.943)             # textbook value for 8/10
    assert wilson_interval(0, 0) == (0.0, 1.0)                        # no data: the whole range, not a made-up number
    lo0, hi0 = wilson_interval(0, 20)
    assert lo0 == 0.0 and 0.1 < hi0 < 0.2                             # 0/20 is NOT "0% for sure"
    lo1, hi1 = wilson_interval(20, 20)
    assert hi1 == 1.0 and 0.8 < lo1 < 0.9
    narrow = wilson_interval(500, 1000)
    wide = wilson_interval(5, 10)
    assert narrow[1] - narrow[0] < wide[1] - wide[0]                  # more data, tighter interval


def test_two_proportion_test():
    diff, p = two_proportion_test(10, 100, 30, 100)
    assert diff == pytest.approx(-0.2) and p < 0.01
    _, p_same = two_proportion_test(10, 100, 11, 100)
    assert p_same > 0.5
    assert two_proportion_test(0, 0, 5, 10) == (0.0, 1.0)             # undefined -> never "significant"
    assert two_proportion_test(0, 50, 0, 50) == (0.0, 1.0)            # identical, degenerate variance
    assert two_proportion_test(0, 50, 50, 50)[1] == pytest.approx(0.0, abs=1e-9)


def test_bootstrap_ci_is_deterministic_and_brackets_the_estimate():
    values = [0, 1, 1, 1, 0, 1, 1, 0, 1, 1] * 5
    a = bootstrap_ci(values, seed=3)
    assert a == bootstrap_ci(values, seed=3) and a != bootstrap_ci(values, seed=4)
    est, lo, hi = a
    assert est == pytest.approx(0.7) and lo < est < hi and 0.55 < lo and hi < 0.85
    assert bootstrap_ci([]) is None


def newcombe_by_the_book(both, only_a, only_b, neither):
    """Newcombe (1998), method 10, written out from the paper's formulas (the implementation under test is shorter)."""
    n = both + only_a + only_b + neither
    p1, p2 = (both + only_a) / n, (both + only_b) / n
    (l1, u1), (l2, u2) = wilson_interval(both + only_a, n), wilson_interval(both + only_b, n)
    big_a = (both + only_a) * (only_b + neither) * (both + only_b) * (only_a + neither)
    phi = 0.0 if big_a == 0 else (both * neither - only_a * only_b) / math.sqrt(big_a)
    d = p1 - p2
    return (d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)),
            d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)))


def pairs(both, only_a, only_b, neither):
    a = [True] * both + [True] * only_a + [False] * only_b + [False] * neither
    b = [True] * both + [False] * only_a + [True] * only_b + [False] * neither
    return a, b


def test_paired_proportion_ci_matches_the_formulas_for_a_mix_of_agreement_and_disagreement():
    for cells in [(10, 5, 2, 3), (30, 0, 4, 6), (3, 8, 8, 1), (25, 1, 1, 13)]:
        est, lo, hi = paired_proportion_ci(*pairs(*cells))
        want = newcombe_by_the_book(*cells)
        assert (est, lo, hi) == pytest.approx(want), cells
        assert lo < est < hi or est in (lo, hi)
    est, lo, hi = paired_proportion_ci(*pairs(10, 5, 2, 3))                   # a is better in 5 pairs, b in 2: +3 of 20
    assert est == pytest.approx(0.15) and lo < 0 < hi                         # ...which 20 items cannot tell from nothing


def test_paired_proportion_ci_does_not_claim_certainty_when_the_two_systems_never_disagree():
    est, lo, hi = paired_proportion_ci(*pairs(19, 0, 0, 0))                   # 19 of 19 adequate in both arms
    assert est == 0.0 and lo == pytest.approx(-0.168, abs=0.002) and hi == pytest.approx(0.168, abs=0.002)
    est, lo, hi = paired_proportion_ci(*pairs(0, 0, 0, 12))                   # all wrong in both arms: the same width
    assert est == 0.0 and lo < -0.1 and hi > 0.1
    narrow = paired_proportion_ci(*pairs(190, 0, 0, 0))
    assert narrow[2] - narrow[1] < (hi - lo) / 3                              # ten times the data, a much tighter interval


def test_paired_proportion_ci_is_antisymmetric_bounded_and_picks_up_a_clear_gap():
    est, lo, hi = paired_proportion_ci(*pairs(5, 12, 1, 2))
    est2, lo2, hi2 = paired_proportion_ci(*pairs(5, 1, 12, 2))                # the same data with the two systems swapped
    assert (est2, lo2, hi2) == pytest.approx((-est, -hi, -lo))
    assert lo > 0                                                             # 12 vs 1 disagreements: a real difference
    est3, lo3, hi3 = paired_proportion_ci(*pairs(0, 0, 12, 0))                # every item favours b
    assert est3 == -1.0 and lo3 == -1.0 and -1.0 <= hi3 < -0.5
    assert paired_proportion_ci([], []) is None
    with pytest.raises(ValueError):
        paired_proportion_ci([True, False], [True])


def test_spearman_matches_scipy_including_ties():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for _ in range(5):
        x = rng.integers(1, 6, size=30)
        y = np.clip(x + rng.integers(-1, 2, size=30), 1, 5)
        assert spearman(x, y) == pytest.approx(scipy_stats.spearmanr(x, y).statistic)
    assert spearman([1, 1, 1], [1, 2, 3]) is None                    # a constant side has no rank correlation
    assert spearman([1], [1]) is None
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)


def test_cohens_kappa():
    assert cohens_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert cohens_kappa(list("aabb"), list("bbaa")) == pytest.approx(-1.0)
    # the classic worked example: 20/5/10/15 -> po = 0.7, pe = 0.5 -> kappa = 0.4
    a = ["y"] * 25 + ["n"] * 25
    b = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    assert cohens_kappa(["x", "x"], ["x", "x"]) is None               # one label throughout: undefined, not "perfect"
    assert cohens_kappa([], []) is None
    with pytest.raises(ValueError):
        cohens_kappa([1], [1, 2])


def test_weighted_kappa_forgives_near_misses_more_than_far_ones():
    truth = [1, 2, 3, 4, 5] * 6
    near = [min(5, t + 1) for t in truth]
    far = [6 - t for t in truth]
    assert cohens_kappa(truth, near, weights="quadratic") > cohens_kappa(truth, far, weights="quadratic")
    assert cohens_kappa(truth, near, weights="quadratic") > cohens_kappa(truth, near)       # unweighted counts every miss alike
    with pytest.raises(ValueError):
        cohens_kappa([1, 2], [1, 2], weights="linear")


def test_similarity_bands_cover_every_value_with_a_fixed_vocabulary():
    assert BAND_LABELS == ("<0.92", "0.92-0.94", "0.94-0.96", "0.96-0.98", ">=0.98")
    cases = {0.5: "<0.92", 0.9199: "<0.92", 0.92: "0.92-0.94", 0.9399: "0.92-0.94", 0.94: "0.94-0.96", 0.96: "0.96-0.98",
             0.9799: "0.96-0.98", 0.98: ">=0.98", 1.0: ">=0.98", -0.2: "<0.92", None: "<0.92", math.nan: "<0.92"}
    for sim, band in cases.items():
        assert similarity_band(sim) == band, sim
