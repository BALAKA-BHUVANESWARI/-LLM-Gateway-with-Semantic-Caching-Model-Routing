"""Small statistics helpers shared by the live sampler and the offline evaluation tools.

numpy and the standard library only: the gateway image does not ship scipy.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

# Similarity bands used to label cache audits: the metric label is one of these fixed strings (bounded cardinality).
_BANDS = ((0.92, "<0.92"), (0.94, "0.92-0.94"), (0.96, "0.94-0.96"), (0.98, "0.96-0.98"))
BAND_LABELS = tuple(label for _, label in _BANDS) + (">=0.98",)


def similarity_band(similarity: float | None) -> str:
    """The audit band of a cosine similarity. Anything below 0.92 (or not a number) lands in the lowest band."""
    if similarity is None or not similarity == similarity:      # None / NaN
        return BAND_LABELS[0]
    for upper, label in _BANDS:
        if similarity < upper:
            return label
    return BAND_LABELS[-1]


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. With no observations the interval is the whole 0..1 range."""
    if n <= 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """(difference k1/n1 - k2/n2, two-sided p-value of a pooled z-test). p is 1.0 when it cannot be computed."""
    if n1 <= 0 or n2 <= 0:
        return (0.0, 1.0)
    p1, p2 = k1 / n1, k2 / n2
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return (p1 - p2, 1.0 if p1 == p2 else 0.0)
    z = (p1 - p2) / se
    return (p1 - p2, math.erfc(abs(z) / math.sqrt(2)))


def bootstrap_ci(values: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean, *, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float] | None:
    """(estimate, low, high): a percentile bootstrap interval of `stat`. None for an empty sample."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = np.array([stat(x[row]) for row in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return (float(stat(x)), float(lo), float(hi))


def paired_proportion_ci(a: Sequence[bool], b: Sequence[bool]) -> tuple[float, float, float] | None:
    """(difference, low, high): 95% interval for p(a) - p(b) when two systems answered the same items and each answer is a yes/no.

    Newcombe's hybrid score interval for paired proportions (Statistics in Medicine 1998, method 10). It is used instead of a
    bootstrap on purpose: a bootstrap of the per-item differences collapses to the single point "+0% to +0%" whenever the two
    systems never disagree, which would claim certainty from a few dozen items. Here 19 pairs that all agree still leave room
    for a difference of about 17 points either way. None when there are no pairs.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    n = len(a)
    if n == 0:
        return None
    both = sum(1 for x, y in zip(a, b) if x and y)
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    neither = n - both - only_a - only_b
    p1, p2 = (both + only_a) / n, (both + only_b) / n
    l1, u1 = wilson_interval(both + only_a, n)
    l2, u2 = wilson_interval(both + only_b, n)
    spread = (both + only_a) * (only_b + neither) * (both + only_b) * (only_a + neither)
    phi = 0.0 if spread == 0 else (both * neither - only_a * only_b) / math.sqrt(spread)      # agreement beyond chance, 0 if undefined
    diff = p1 - p2
    low = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)))
    high = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)))
    return (diff, max(-1.0, low), min(1.0, high))


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean of their positions), as in Spearman's rho."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Rank correlation. None when it is undefined (fewer than two items, or one side is constant)."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) != len(b):
        raise ValueError("samples must have the same length")
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def cohens_kappa(a: Sequence, b: Sequence, *, weights: str | None = None) -> float | None:
    """Chance-corrected agreement of two raters over the same items.

    weights=None counts every disagreement the same; weights="quadratic" (numeric labels, e.g. 1-5 scores) penalises a
    disagreement by the square of its distance, so 4 vs 5 costs much less than 1 vs 5. None when kappa is undefined:
    no items, or both raters use one identical label throughout.
    """
    if len(a) != len(b):
        raise ValueError("ratings must have the same length")
    n = len(a)
    if n == 0:
        return None
    labels = sorted(set(a) | set(b), key=lambda v: (str(type(v)), v))
    k = len(labels)
    pos = {label: i for i, label in enumerate(labels)}
    observed = np.zeros((k, k))
    for x, y in zip(a, b):
        observed[pos[x], pos[y]] += 1
    observed /= n
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    if weights == "quadratic":
        values = np.array([float(v) for v in labels])
        span = values.max() - values.min()
        w = np.zeros((k, k)) if span == 0 else ((values[:, None] - values[None, :]) / span) ** 2
    elif weights is None:
        w = 1.0 - np.eye(k)
    else:
        raise ValueError("weights must be None or 'quadratic'")
    denom = float((w * expected).sum())
    if denom == 0:
        return None
    return float(1.0 - (w * observed).sum() / denom)

def kappa_ci(a: Sequence, b: Sequence, *, weights: str | None = None, n_boot: int = 2000, alpha: float = 0.05,
             seed: int = 0) -> tuple[float, float, float] | None:
    """(kappa, low, high): Cohen's kappa with a bootstrap interval over items. None when kappa is undefined for the data.
    Resamples where kappa is undefined (one label throughout) are left out, so a tiny or one-sided sample gives a wide interval."""
    point = cohens_kappa(a, b, weights=weights)
    if point is None:
        return None
    rng = np.random.default_rng(seed)
    n = len(a)
    arr_a, arr_b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        k = cohens_kappa(arr_a[idx].tolist(), arr_b[idx].tolist(), weights=weights)
        if k is not None:
            draws.append(k)
    if len(draws) < n_boot // 10:                      # almost every resample degenerate: the data cannot support an interval
        return point, -1.0, 1.0
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)

def sign_test(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value for "A and B are equally likely to win" given how many pairs only A won and only B won
    (pairs both won or both lost carry no information). 1.0 when nothing separates them."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
