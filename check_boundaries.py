"""Checks for boundaries.tex. Run python -B check_boundaries.py.

Uses only the standard library and the companion bound_constants.py.
Intervals use integer endpoints in units of 1/Q. No Monte Carlo estimates.
"""

from fractions import Fraction as F
from functools import lru_cache
from math import factorial

from bound_constants import (
    Q, add, ein_at_midpoint, exact, exp_negative, multiply, positive_ratio,
    scale, subtract,
)


def integrals(c):
    """Enclose J_c and N_c using the derivative of t^c exp(-c Ein(t)).

    F = exp(-t - c Ein(t)). The integrands are c t^(c-1) F and t^c F.
    Taylor expansion on [0,48] at unit-interval centres, order 104.
    """
    assert c in (1, 2)
    total, moment = exact(0), exact(0)
    for b in range(1, 96, 2):
        # b/2 is the midpoint. h(t) = (1-exp(-t))/t.
        r = exp_negative(scale(exact(b), 1, 2))
        h = [scale(subtract(exact(1), r), 2, b)]
        f = [exp_negative(add(scale(exact(b), 1, 2), scale(ein_at_midpoint(b), c)))]
        for i in range(1, 105):
            r = scale(r, -1, i)
            h.append(scale(add(r, h[-1]), -2, b))
            # F' = -F - c h F
            v = f[-1]
            for j in range(i):
                v = add(v, scale(multiply(h[j], f[i - 1 - j]), c))
            f.append(scale(v, -1, i))

        def t_times(coeff):
            return [add(scale(x, b, 2), coeff[i - 1] if i else exact(0))
                    for i, x in enumerate(coeff)]

        def integrate(coeff):
            result = exact(0)
            for i in range(0, 105, 2):
                result = add(result, scale(coeff[i], 1, (i + 1) * 2**i))
            return result

        base = f if c == 1 else t_times(f)
        total = add(total, scale(integrate(base), c))
        moment = add(moment, integrate(t_times(base)))

    # On disks of radius one, Re(t)>=-1/2, |t|<=49, Re Ein(t)>=-1.
    # Thus |F|<21, and Cauchy's bound gives <1e-22 error per integral.
    assert 48 * 2 * 49**2 * 21 * 10**22 < 2**104
    # For t>=1, Ein(t)>=log(t), so tails are <=2 exp(-48)<1e-20.
    assert 2 * 10**20 * 10**48 < 27**48
    err = (-Q // 10**22, Q // 10**22 + Q // 10**20)
    return add(total, err), add(moment, err)


def check_constants():
    j1, n1 = integrals(1)
    j2, n2 = integrals(2)
    assert j1[0] > 56 * Q // 100
    cc = subtract(exact(1), scale(positive_ratio(n2, j2), 2))
    assert cc[0] > 48 * Q // 1000
    aa = subtract(j2, scale(n2, 2))
    bb = subtract(j1, n1)
    assert aa[0] > 15 * Q // 1000
    assert F(24 * 2**22, factorial(26)) < F(3, 10**19)
    assert F(24 * 2**23, factorial(27)) < F(2, 10**20)
    # Each endpoint coefficient is within 6*2e-20 of its limiting value.
    # At the two bracket endpoints, the error in I_L(1) is < 4e-18.
    assert 30 * 6 * 2 < 4 * 100
    for length, direction in [(2646629410104509, -1), (2646629410104510, 1)]:
        w = subtract(scale(aa, length + 10**14, 10**14), scale(bb, 2))
        assert scale(w, direction)[0] > 4 * Q // 10**18
    print("Certified: 26.46629410104509 < L_* < 26.46629410104510")
    for label, val in [("D", j1), ("A", positive_ratio(n2, j2)),
                       ("C", positive_ratio(n1, j1)), ("a", aa), ("b", bb)]:
        p = val[0] * 10**16 // Q
        assert (p + 1) * Q > val[1] * 10**16
        print(f"{label}: 0.{p:016d} ...")


def exact_increment(k, ell, stop):
    """Use fractions when rounding alone cannot distinguish equality."""
    u, v = [], []
    su, sv = F(0), F(0)
    for n in range(stop + 1):
        if n < k:
            d = e = F((ell + 1) * (n == ell + 1) - ell * (n == ell))
        else:
            d = 2 * u[n - k] / (n - k + 1)
            e = v[n - k] / (n - k + 1)
        su += d
        sv += e
        u.append(su)
        v.append(sv)
    return d - 2 * e


def threshold(k):
    """Outward-rounded recurrence for the last failing comparison, n<32k.

    For each gap length ell, propagate all-gap and left-boundary weighted
    differences d and e. The internal difference is d-2e for n>=k.
    A result is reported only if the two last-failure bounds coincide.
    """
    definite = k - 1
    unresolved = []
    for ell in range(k - 1):
        u, v = [], []
        su, sv = exact(0), exact(0)
        for n in range(32 * k):
            if n < k:
                d = e = exact((ell + 1) * (n == ell + 1) - ell * (n == ell))
            else:
                d = scale(u[n - k], 2, n - k + 1)
                e = scale(v[n - k], 1, n - k + 1)
                lo, hi = subtract(d, scale(e, 2))
                if hi <= 0:
                    definite = max(definite, n)
                elif lo <= 0:
                    unresolved.append((n, ell))
            su, sv = add(su, d), add(sv, e)
            u.append(su)
            v.append(sv)
    for n, ell in sorted(unresolved, reverse=True):
        if n <= definite:
            break
        if exact_increment(k, ell, n) <= 0:
            definite = n
            break
    return definite + 1


def brute(k, n):
    """Independent placement-history enumeration using occupied sites."""
    rods = tuple(((1 << k) - 1) << i for i in range(n - k + 1))

    @lru_cache(None)
    def visit(mask):
        choices = [visit(mask | rod) for rod in rods if not mask & rod]
        if choices:
            return tuple(sum(column) / len(choices) for column in zip(*choices))
        row = [F(0)] * k
        # The positive gaps bounded by two rods are exactly the inner zero runs.
        for gap in bin(mask)[2:].strip("0").split("1"):
            if gap:
                row[len(gap)] += 1
        return tuple(j * val for j, val in enumerate(row))

    return visit(0)


def check_small():
    count = 0
    for k in range(2, 7):
        for n in range(k, 21):
            actual = brute(k, n)
            for ell in range(k - 1):
                d, e = [], []
                for i in range(n + 1):
                    if i < k:
                        initial = F((ell + 1) * (i == ell + 1) - ell * (i == ell))
                        d.append(initial)
                        e.append(initial)
                    else:
                        t = i - k + 1
                        d.append(2 * sum(d[:t]) / t)
                        e.append(sum(e[:t]) / t)
                assert d[n] - 2 * e[n] == actual[ell + 1] - actual[ell]
            count += 1
    print(f"Direct placement enumeration agrees for {count} small rows.")


if __name__ == "__main__":
    check_constants()
    check_small()
    rows = {2: 5, 3: 11, 4: 19, 5: 30, 6: 43, 7: 57, 8: 73, 9: 89,
            10: 106, 20: 311, 50: 1041, 100: 2333}
    for k, expected in rows.items():
        value = threshold(k)
        assert value == expected, (k, value)
        print(f"k={k:3}   N_int={value:4}   N_int/k={F(value, k)}")
