"""Finite-row moment checks for length-weighted gaps. No random sampling.

Run: python check_ordering.py       (Python 3.10+, NumPy and SciPy)

X_l counts every maximal gap of length l, including the two end gaps.
D_j = (k-1-j) X_{k-1-j} - (k-2-j) X_{k-2-j}, for j = 0, 1, 2.
The first part computes means and covariances under the exact open-row
model, using floating-point FFTs and checking small cases independently
with rational arithmetic. The last part checks only the normal-tail
approximation to the asymptotic formula, not finite-row order probabilities.
"""
from fractions import Fraction
from functools import lru_cache
from math import exp, log, pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.signal import fftconvolve
from scipy.special import erfc, erfcx, exp1


def first_split(k, nmax):
    """Return E[D_j(n)] and Cov(D_0(n),D_j(n)) for all 0 <= n <= nmax.

    Given the first rod, the subrows have lengths u and m-u, where
    m=n-k, u is uniform on {0,...,m}, and their future histories are
    conditionally independent. The two bounding gaps remain distinct.
    For M_j = E[D_j] and Q_j = E[D_0 D_j], this yields

      (m+1) M_j(n) = 2 sum_{u=0}^m M_j(u),
      (m+1) Q_j(n) = 2 (sum_{u=0}^m Q_j(u) + (M_0 * M_j)(m)).

    Each prefix sum needed in a new block of k rows is already known.
    The convolution here is linear, not periodic.
    """
    if k < 4 or nmax < k:
        raise ValueError("Need k >= 4 and nmax >= k")
    # Use D_j/k internally. Even the two point masses for n < k are O(1).
    base = np.zeros((3, k))
    for j in range(3):
        ell = k - 2 - j
        base[j, ell] = -ell / k
        base[j, ell + 1] = (ell + 1) / k

    def evolve(initial, cross=None):
        out = np.empty((3, nmax + 1))
        out[:, :k] = initial
        prefix = np.zeros((3, 1))
        for start in range(k, nmax + 1, k):
            stop = min(start + k, nmax + 1)
            lo, hi = start - k, stop - k
            total = prefix + np.cumsum(out[:, lo:hi], axis=1)
            prefix = total[:, -1:].copy()
            if cross is not None:
                total += cross[:, lo:hi]
            out[:, start:stop] = total * (2.0 / np.arange(lo + 1, hi + 1))
        return out

    mean = evolve(base)
    needed = nmax - k + 1
    cross = np.empty((3, needed))
    for j in range(3):
        cross[j] = fftconvolve(mean[0, :needed], mean[j, :needed])[:needed]
    raw = evolve(base[0] * base, cross)
    return k * mean, (k * k) * (raw - mean[0] * mean)


def exact_occupancy(k, n):
    """Enumerate configurations using legal moves, without splitting rows.

    Each state is the occupied-site bit mask. Consecutive occupied runs
    consist of whole rods, so their internal zero gaps do not affect D_j.
    """
    rods = tuple(((1 << k) - 1) << x for x in range(n - k + 1))

    @lru_cache(None)
    def visit(mask):
        next_states = [visit(mask | rod) for rod in rods if mask & rod == 0]
        if next_states:
            return tuple(sum(column) / len(next_states) for column in zip(*next_states))
        histogram = [0] * k
        run = 0
        for site in range(n):
            if mask & (1 << site):
                if run:
                    histogram[run] += 1
                run = 0
            else:
                run += 1
        if run:
            histogram[run] += 1
        weighted = [j * freq for j, freq in enumerate(histogram)]
        d = tuple(Fraction(weighted[k-1-j] - weighted[k-2-j]) for j in range(3))
        return d + tuple(d[0] * v for v in d)

    result = visit(0)
    mu = result[:3]
    return mu, tuple(result[3+j] - mu[0] * mu[j] for j in range(3))


def exact_checks():
    worst = 0.0
    count = 0
    for k in range(4, 9):
        mu, cov = first_split(k, 22)
        for n in range(23):
            m, v = exact_occupancy(k, n)
            actual = np.r_[mu[:, n], cov[:, n]]
            exact = np.array(m + v, dtype=float)
            worst = max(worst, np.max(np.abs(actual - exact)))
            count += 1
    assert worst < 1e-10, worst
    print(f"Independent rational occupancy checks: {count} rows, "
          f"maximum absolute error {worst:.3g}")


def constants():
    """Uncertified numerical integrals for the large-k predictions."""
    def moment(j):
        return quad(lambda t: j * exp(-j*t - 2*exp1(t)), 0.0, np.inf,
                    epsabs=2e-14, epsrel=2e-14, limit=250)[0]
    a, b = moment(1), moment(2)
    j0 = exp(-2 * np.euler_gamma)
    c = 1 - 2*a
    scale = 4 / (j0 * c*c)
    slope = 4*(a-b)/c + 2 - 2*a
    print(f"J={j0:.13f}, c*={c:.13f}, C={scale:.10f}, h={slope:.12f}")
    print(f"1/(h sqrt(4 pi))={1/(slope*sqrt(4*pi)):.12f}")
    return j0, c, scale, slope


def finite_rows(j0, c, scale):
    print("\nOpen-row moments. Columns are normalized per site.")
    print("The diff row subtracts the n=100k moments from n=200k and divides")
    print("by 100k to suppress end effects. C_eff = 2 v00 / (k^2 mu0)^2.")
    print("   k     n    k^2 mu0     k^2 mu1     k^2 mu2      v00         v01"
          "         v02      C_eff")
    for k in (10, 30, 100, 300, 1000, 3000):
        n = 100 * k
        mu, cov = first_split(k, 2*n)
        for label, lo, hi in (("100k", 0, n), ("200k", 0, 2*n), ("diff", n, 2*n)):
            m = k*k * (mu[:, hi] - mu[:, lo]) / (hi-lo)
            v = (cov[:, hi] - cov[:, lo]) / (hi-lo)
            proxy = 2*v[0] / m[0]**2
            row = "".join(f"{value:12.7f}" for value in np.r_[m, v])
            print(f"{k:4d} {label:>5} {row} {proxy:10.3f}")
    limit = np.array([j0*c]*3 + [2*j0, -j0, 0.0])
    print("limit      " + "".join(f"{value:12.7f}" for value in limit)
          + f" {scale:10.3f}")
    np.testing.assert_allclose(m, limit[:3], atol=3e-4, rtol=0)
    np.testing.assert_allclose(v, limit[3:], atol=0.003, rtol=0)


def normal_tail_diagnostic(h, b=0.0):
    """Endpoint-linearized normal-tail proxy for the mean number of failures.

    Set log k = L, lambda = L - 1.5 log L + b. Approximate the tail for
    gap index k-2-j by Phi(-sqrt(2 lambda (1+h j/k))). The decreasing
    sum and its leading Riemann integral differ by at most three times
    the j=0 term. Evaluate the integral after u=lambda*h*j/k, using
    k exp(-lambda) = L**1.5 exp(-b) and scaling out the Gaussian decay.
    """
    print(f"\nNormal-tail proxy only (b={b:g}), with linearized endpoint rate.")
    print("       k      lambda     discrete sum       integral   3*max-tail")
    for power in (3, 6, 12, 30, 100, 300):
        logk = power * log(10)
        lam = logk - 1.5 * log(logk) + b
        factor = logk**1.5 * exp(-b) / (2*lam*h)
        integral = factor * quad(lambda u: exp(-u)*erfcx(sqrt(lam+u)),
                                 0, min(lam*h, 60), epsabs=1e-14)[0]
        error = 1.5 * erfc(sqrt(lam))
        discrete = "    -"
        if power <= 6:
            k = 10**power
            x = np.arange(k-1, dtype=float) / k
            total = 0.5 * np.sum(erfc(np.sqrt(lam * (1 + h*x))))
            assert abs(total-integral) < error + 1e-13
            discrete = f"{total:.10f}"
        print(f"{'1e'+str(power):>8} {lam:11.5f} {discrete:>16} "
              f"{integral:14.10f} {error:12.2e}")
    target = exp(-b) / (h*sqrt(4*pi))
    print(f"Endpoint prediction = {target:.10f}")
    assert abs(integral/target - 1) < 0.03


if __name__ == "__main__":
    exact_checks()
    J, C_STAR, C, H = constants()
    finite_rows(J, C_STAR, C)
    normal_tail_diagnostic(H)
