from typing import Dict

import numpy as np

from .geometry import EPS, Intervals, circle_dist, merge_intervals, wrap01, wrap_array


def build_affine_pieces(positions: np.ndarray):
    """
    Split [0,1] into intervals where every distance d(z, x_i)
    is affine in z.

    Returns list of:
        (L, R, coeffs)

    coeffs[i] = (a_i, b_i), so on [L, R]:
        d(z, x_i) = a_i * z + b_i
    """
    x = wrap_array(positions)

    points = [0.0, 1.0]

    for xi in x:
        points.append(wrap01(xi))
        points.append(wrap01(xi + 0.5))

    points = sorted(points)

    bounds = []
    for p in points:
        if not bounds or abs(p - bounds[-1]) > 1e-12:
            bounds.append(p)

    if bounds[0] != 0.0:
        bounds = [0.0] + bounds
    if bounds[-1] != 1.0:
        bounds = bounds + [1.0]

    bounds[0] = 0.0
    bounds[-1] = 1.0

    pieces = []

    for L, R in zip(bounds[:-1], bounds[1:]):
        if R - L <= EPS:
            continue

        z1 = L + (R - L) / 3.0
        z2 = L + 2.0 * (R - L) / 3.0

        coeffs = []

        for xi in x:
            d1 = circle_dist(z1, xi)
            d2 = circle_dist(z2, xi)

            a = (d2 - d1) / (z2 - z1)
            b = d1 - a * z1

            coeffs.append((float(a), float(b)))

        pieces.append((float(L), float(R), coeffs))

    return pieces


def winner_subsegments(
    L: float,
    R: float,
    coeffs,
    tau: np.ndarray,
    extras: np.ndarray,
    tie_tol: float = 1e-10,
) -> Dict[int, Intervals]:
    """
    On one affine piece, find subsegments where each firm minimizes total cost.

    Total cost:
        tau[i] * d(z, x_i) + extras[i]

    Ties are broken by the smallest index. Exact positive-measure ties are
    non-generic and should be avoided in interpretation or handled separately.
    """
    n = len(tau)

    m = [0.0] * n
    c = [0.0] * n

    for i, (a, b) in enumerate(coeffs):
        m[i] = float(tau[i] * a)
        c[i] = float(tau[i] * b + extras[i])

    pts = [L, R]

    for i in range(n):
        for j in range(i + 1, n):
            den = m[i] - m[j]

            if abs(den) <= 1e-12:
                continue

            z_cross = (c[j] - c[i]) / den

            if L + EPS < z_cross < R - EPS:
                pts.append(float(z_cross))

    pts = sorted(pts)

    out = {i: [] for i in range(n)}

    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= EPS:
            continue

        mid = 0.5 * (a + b)
        winner = 0
        min_cost = m[0] * mid + c[0]

        for i in range(1, n):
            cost = m[i] * mid + c[i]

            if cost < min_cost - tie_tol:
                min_cost = cost
                winner = i

        out[winner].append((float(a), float(b)))

    return out
