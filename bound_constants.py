"""Certified bounds for two constants in one-dimensional random parking.

Run with Python 3, using only its standard library. No floating point arithmetic
or numerical quadrature libraries are used. A pair (lo, hi) represents the
closed interval [lo / Q, hi / Q]. All interval operations round outwards.

Write S(y) = exp(-2 integral_0^y du / (-log u)), and let Y have density -S'.
The targets are A = E[Y] and B = E[Y**2]. For t > 0 put

    Ein(t) = integral_0^1 (1 - exp(-tu)) du / u
    F_j(t) = exp(-jt - 2 Ein(t)).

The logarithmic derivatives of t**2 exp(-2 Ein(t)) and S(exp(-t)) agree.
Their constant ratio equals J = 2 integral_0^infinity t F_1(t) dt, as follows
by integrating the derivative of t**2 exp(-2 Ein(t)) from 0 to infinity.
The survival-function formula for moments therefore gives

    A = integral_0^infinity t**2 F_1(t) dt / J,
    B = 2 integral_0^infinity t**2 F_2(t) dt / J.

The tail bounds and the analytic quadrature error are documented below.
"""

from math import factorial


Q = 10**90
STOP = 48
DEGREE = 104


def exact(n):
    return n * Q, n * Q


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def scale(a, p, d=1):
    """Multiply by the rational p/d, where d is positive."""
    assert d > 0
    u, v = sorted((p * a[0], p * a[1]))
    return u // d, -((-v) // d)


def multiply(a, b):
    products = a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]
    return min(products) // Q, -((-max(products)) // Q)


def positive_ratio(a, b):
    assert a[0] > 0 and b[0] > 0
    return a[0] * Q // b[1], -((-a[1] * Q) // b[0])


def exp_negative(x):
    """Enclose exp(-x) by range reduction and the alternating Taylor series."""
    assert 0 <= x[0] <= x[1] <= 256 * Q
    result = exact(1)
    for i in range(80, 0, -1):
        result = subtract(exact(1), scale(multiply(x, result), 1, 256 * i))
    # At x/256 in [0, 1], the first omitted term is at most 1/81!.
    assert Q < factorial(81)
    result = add(result, (-1, 1))
    for _ in range(8):
        result = multiply(result, result)
    return result


def ein_at_midpoint(b):
    """Return Ein(b/2) for 0 < b/2 < STOP."""
    assert 0 < b < 2 * STOP
    power, value = exact(1), exact(0)
    for n in range(1, 301):
        power = scale(power, -b, 2 * n)
        value = subtract(value, scale(power, 1, n))
    # The terms alternate and decrease in magnitude past n=300.
    assert STOP < 300 and Q * STOP**301 < 301 * factorial(301)
    return add(value, (-1, 1))


def coefficients(j, b):
    """Taylor coefficients of F_j at c=b/2 up to DEGREE.

    r is a coefficient of exp(-t), h holds those of (1-exp(-t))/t,
    and g holds those of F_j. Use t h(t) = 1-exp(-t) and
    F_j'(t) = -(j + 2 h(t)) F_j(t) to compute the next coefficients.
    """
    r = exp_negative(scale(exact(b), 1, 2))
    h = [scale(subtract(exact(1), r), 2, b)]
    g = [exp_negative(add(scale(ein_at_midpoint(b), 2), scale(exact(j * b), 1, 2)))]
    for i in range(1, DEGREE + 1):
        r = scale(r, -1, i)
        derivative = scale(g[-1], -j)
        for ell in range(i):
            product = multiply(h[ell], g[i - 1 - ell])
            derivative = subtract(derivative, scale(product, 2))
        g.append(scale(derivative, 1, i))
        h.append(scale(add(r, h[-1]), -2, b))
    return g


def integrate(j, m, prefactor):
    """Enclose prefactor * integral_0^infinity t**m F_j(t) dt."""
    assert (j, m, prefactor) in ((1, 1, 2), (1, 2, 1), (2, 2, 2))
    result = exact(0)
    for left in range(STOP):
        b = 2 * left + 1
        g = coefficients(j, b)
        # Multiply by (b/2 + u)**m, then integrate over -1/2 <= u <= 1/2.
        # The odd terms integrate to zero.
        for i in range(0, DEGREE + 1, 2):
            if m == 1:
                term = add(scale(g[i], b, 2), g[i - 1] if i else exact(0))
            else:
                lower = add(scale(g[i - 1], b), g[i - 2]) if i else exact(0)
                term = add(scale(g[i], b * b, 4), lower)
            result = add(result, scale(term, 1, (i + 1) * 2**i))
    result = scale(result, prefactor)

    # On each complex disk |z-c| <= 1, Re(z) >= -1/2 and |z| <= STOP+1.
    # Re Ein(z) >= -integral_0^1 (exp(u/2)-1) du/u >= -1 by convexity.
    # Thus |F_j(z)| <= exp(3) < 21. Cauchy's coefficient bound times
    # sum_{i>DEGREE} (1/2)**i gives the following global error allowance.
    assert STOP * 2 * (STOP + 1) ** 2 * 21 * 10**22 < 2**DEGREE
    result = add(result, (-Q // 10**22, Q // 10**22))

    # For t >= 1, Ein(t)-log(t) = Ein(1)-integral_1^t exp(-u) du/u > 0
    # since Ein(1) >= 1-1/4 and the subtracted integral is at most 1/e.
    # Each omitted tail is therefore nonnegative and at most 2 exp(-STOP).
    assert 2 * 10**20 * 10**STOP < 27**STOP  # e > 2.7
    return add(result, (0, Q // 10**20))


def report(label, interval):
    """Print strict decimal bounds using 18 fractional digits."""
    unit = Q // 10**18
    lower, upper = interval[0] // unit, -((-interval[1]) // unit)
    assert 0 <= lower < upper < 10**18
    assert lower * unit < interval[0] and interval[1] < upper * unit
    print(f"0.{lower:018d} < {label} < 0.{upper:018d}")


def main():
    normalizer = integrate(1, 1, 2)
    a = positive_ratio(integrate(1, 2, 1), normalizer)
    b = positive_ratio(integrate(2, 2, 2), normalizer)
    report("A", a)
    report("B", b)
    report("1 - 2A", subtract(exact(1), scale(a, 2)))
    report("4A^2 - B", subtract(scale(multiply(a, a), 4), b))


if __name__ == "__main__":
    main()
