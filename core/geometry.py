from typing import List, Tuple

import numpy as np

EPS = 1e-10
Interval = Tuple[float, float]
Intervals = List[Interval]


def wrap01(x: float) -> float:
    """Map scalar x to [0, 1)."""
    x = float(x) % 1.0
    return 0.0 if abs(x - 1.0) < 1e-12 else x


def wrap_array(x: np.ndarray) -> np.ndarray:
    """Map array to [0, 1)."""
    return np.asarray(x, dtype=float) % 1.0


def circle_dist(z: float, x: float) -> float:
    """Shortest arc distance on the unit circle."""
    d = abs(float(z) - float(x))
    return min(d, 1.0 - d)


def circular_delta(a, b):
    """Signed shortest displacement from b to a on the unit circle."""
    return (np.asarray(a) - np.asarray(b) + 0.5) % 1.0 - 0.5


def circular_maxdiff(a, b) -> float:
    return float(np.max(np.abs(circular_delta(a, b))))


def merge_intervals(intervals: Intervals, eps: float = EPS) -> Intervals:
    """Merge overlapping intervals on [0, 1]."""
    cleaned = [(max(0.0, a), min(1.0, b)) for a, b in intervals if b - a > eps]
    if not cleaned:
        return []

    cleaned.sort()
    merged = [list(cleaned[0])]

    for a, b in cleaned[1:]:
        if a <= merged[-1][1] + eps:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])

    return [(float(a), float(b)) for a, b in merged if b - a > eps]


def interval_length(intervals: Intervals) -> float:
    return float(sum(b - a for a, b in intervals))


def intersect_intervals(a: Intervals, b: Intervals, eps: float = EPS) -> Intervals:
    """Intersection of two finite unions of intervals."""
    out = []

    for a1, b1 in a:
        for a2, b2 in b:
            left = max(a1, a2)
            right = min(b1, b2)
            if right - left > eps:
                out.append((left, right))

    return merge_intervals(out, eps=eps)
