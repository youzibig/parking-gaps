"""Verify the n=4k first-order residual and margin bounds for boundaries.tex.

Uses only Python's standard library. Run with assertions enabled:
    python -E -B -u check_boundaries_step.py
"""

from decimal import Decimal as D, localcontext
from fractions import Fraction as F


def residual(k, c):
    """Continuum value minus its discrete update at n=4k, x=1-."""
    h = D(1) / k

    def w(t):
        val = c * (1 - c + c * (t - 2).ln()) / (t - 1)
        return val / (t + 1) if c == 2 else val

    beta = D(8) / 15 if c == 2 else D(1) / 3
    b = h * beta / (1 + h / 3)
    return w(D(4)) - (1 - b) * w(4 - h) - b * w(D(3))


def threshold_margin():
    """Rational implications of the enclosures in boundaries.tex, Section 7."""
    d, a, c, b = map(F, ("0.56145948", "0.47563940", "0.62432998", "0.284"))
    assert F("0.78") * b * (1 - F("0.625")) > (1 - 2 * F("0.475")) * F("0.625")
    ratio = d * (1 - 2 * a) / (1 - c)
    margin = F("0.20") * (F("27.467") * ratio - 2)
    assert margin > F("0.00001")
    print("Lower bound for the endpoint margin at 26.467:", float(margin))
    print(
        "Lower bound for the increment-ratio margin at 26:",
        float((F("0.078") * 27 - 2) * d / 3),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    with localcontext() as ctx:
        ctx.prec = 60
        print("k          k*tau_U           k*tau_V")
        for k in (100, 1000, 10000, 1000000):
            u, v = k * residual(k, 2), k * residual(k, 1)
            print(f"{k:7d}    {u:.13f}   {v:.13f}")
            assert abs(u - D(4) / 15) < D(1) / k and abs(v - D(1) / 6) < D(1) / k
    threshold_margin()
    print("All boundary step checks passed.")
