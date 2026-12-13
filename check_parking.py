"""Independent checks for parking_gaps.tex. Python 3.10+.

All finite calculations and the polynomial certificate use exact arithmetic.
Pass --numeric to also compute quadratures with SciPy (diagnostic only).
No files are created. Example: python check_parking.py --numeric --max-k 80
"""
from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import lru_cache
from math import exp, fsum


def threshold(k):
    if k == 2:
        return 3
    m, total = k - 2, Q(0)
    while 2 * total <= 1:
        m += 1
        total += Q(1, m)
    return 2 * k - 1 + m


def expected_counts(k, limit):
    """First-placement recursion for the entire expected histogram."""
    prefix = [Q(0)] * k
    history = []
    for n in range(limit + 1):
        if n < k:
            row = [Q(j == n) for j in range(k)]
        else:
            prefix = [x + y for x, y in zip(prefix, history[n - k])]
            row = [2 * x / (n - k + 1) for x in prefix]
        history.append(row)
        assert k * (sum(row) - 1) + sum(j * v for j, v in enumerate(row)) == n
        yield row


def direct(k, n):
    """Enumerate legal adsorption histories by occupied sites, without splitting."""
    rods = tuple(((1 << k) - 1) << j for j in range(n - k + 1))

    @lru_cache(None)
    def visit(mask):
        children = [visit(mask | rod) for rod in rods if not mask & rod]
        if children:
            return tuple(sum(col) / len(children) for col in zip(*children))
        counts = [Q(0)] * k
        start = 0
        for rod in rods:
            if mask & rod == rod and rod.bit_length() - k >= start:
                counts[rod.bit_length() - k - start] += 1
                start = rod.bit_length()
        counts[n - start] += 1
        return tuple(counts)

    return visit(0)


def check_finite(kmax):
    checked = 0
    for k in range(2, kmax + 1):
        last_failure = -1
        for n, row in enumerate(expected_counts(k, 5 * k)):
            if k <= 6 and n <= 20:
                assert tuple(row) == direct(k, n), (k, n)
                checked += 1
            diffs = [(j + 1) * row[j + 1] - j * row[j] for j in range(k - 1)]
            if min(diffs) <= 0:
                last_failure = n
            if k == 10 and n in (32, 33):
                print(f"k={k}, n={n}: D_8 = {diffs[8]} = {float(diffs[8]):+.9f}")
        assert last_failure + 1 == threshold(k), (k, last_failure)
    print(f"Finite thresholds agree through k={kmax}, n<=5k. "
          f"Direct occupancy checks: {checked}.")


def check_certificate():
    # Coefficients in ascending order of -[(1-t^2)6P]' + 4t^2*6P - 12t.
    out = [0, -12, 0, 0, 0, 0, 0, 0]
    for j, a in enumerate([3, 0, -3, 4, -3, 1]):
        if j:
            out[j - 1] -= j * a
        out[j + 1] += (j + 2) * a
        out[j + 2] += 4 * a
    assert out == [0, 0, 0, 0, 3, -2, -5, 4]
    print("Polynomial certificate holds over the integers.")


def quadrature():
    from scipy.integrate import quad
    from scipy.special import exp1

    def integral(fun, hi=1.0):
        return quad(fun, 0, hi, epsabs=1e-13, epsrel=1e-13, limit=250)[0]

    a = integral(lambda t: exp(-t - 2 * exp1(t)), float("inf"))
    b = 2 * integral(lambda t: exp(-2*t - 2*exp1(t)), float("inf"))
    c, slope = 1 - 2*a, 4*a*a - b
    print(f"A={a:.14f}, c*={c:.14f}, 4A^2-B={slope:.14f}")
    print("  k      minimal ratio       k*(c_k-c*)")
    prev = 1.1
    for k in (2, 3, 5, 10, 20, 50, 100, 250, 500):
        def moment(j):
            def integrand(s):
                exponent = 2 * fsum((s**i-1)/i for i in range(1, k))
                return 2 * (1-s) * s**j * exp(exponent)
            return integral(integrand)
        tail = moment(k-2)
        ck = (k-1)*moment(k-1)/tail - (k-2)
        assert abs(ck - (1 - 2 * moment(2*k-2)/tail)) < 1e-8
        assert c < ck < prev
        prev = ck
        print(f"{k:3d}       {ck:.10f}       {k*(ck-c):.9f}")
    assert abs(k*(ck-c) - slope) < 0.004


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--numeric", action="store_true")
    parser.add_argument("--max-k", type=int, default=50)
    args = parser.parse_args()
    check_certificate()
    check_finite(args.max_k)
    if args.numeric:
        quadrature()
