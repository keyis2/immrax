"""Integer reference for exact binary64 inputs. All function values scaled by S."""
from functools import cache
from math import isfinite

BITS = 3456  # resolves even sin(min_subnormal) - min_subnormal
S = 1 << BITS
GUARD = 1100
ERROR = 1 << 16  # absolute bound in fixed point units, see report


def fixed(x):
    assert isfinite(x)
    n, d = float(x).as_integer_ratio()
    return n * (S // d)


def atan_inv(d):
    n = (S << GUARD) // d
    result = 0
    for i in range(2048):
        term = n // (2*i + 1)
        if not term:
            return result
        result += term if i % 2 == 0 else -term
        n //= d*d
    raise ArithmeticError("atan series")


HALF = 8 * atan_inv(5) - 2 * atan_inv(239)


@cache
def point(x):
    """Floor of 2x/pi and fixed-point sine and cosine."""
    if x == 0:
        return 0, 0, S
    t = fixed(x) << GUARD
    q = (t + HALF//2) // HALF
    r = (t - q*HALF) >> GUARD
    assert 2 < abs(r) < S
    # Compute both sums with a shared alternating power recurrence.
    term, sin, cos = S, 0, S
    for i in range(1, 1024):
        term = term * abs(r) // (i*S)
        if not term:
            break
        signed = -term if i % 4 >= 2 else term
        if i % 2:
            sin += signed
        else:
            cos += signed
    else:
        raise ArithmeticError("trig series")
    sin = -sin if r < 0 else sin
    cycle = (sin, cos, -sin, -cos)
    return q - int(r < 0), cycle[q % 4], cycle[(q+1) % 4]


def reference(l, u, kind):
    """Endpoint range and exact critical-point membership (closed interval)."""
    assert l <= u
    left, right = point(l), point(u)
    first = left[0] + int(l != 0)  # only zero can equal a critical grid point
    last = right[0]
    index = 1 if kind == "sin" else 2
    maximum = 2 - index
    def hit(k):
        return first + (k - first) % 4 <= last
    a, b = left[index], right[index]
    return min(a, b), max(a, b), hit(maximum + 2), hit(maximum)
