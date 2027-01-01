"""Local alternatives only. No registration, global flags or dtype changes."""
import jax
import jax.numpy as jnp

from immrax.inclusion import Interval, nif, paired_quadratic as pq, taylor as tm
from immrax.inclusion import quadratic_polynomial as qp


def _magnitude(t):
    bits = 8 * t.dtype.itemsize
    return t.view(f"uint{bits}") & ((1 << (bits - 1)) - 1)


def _trig(x, function, derivative):
    """Keep the classifier. Allow one neighbor for a faithfully evaluated endpoint."""
    result = nif._trig(x, function, derivative)
    # Arithmetic comparisons with zero may flush subnormals on CPU.
    tiny = jnp.finfo(x.dtype).tiny

    def subnormal(t):
        magnitude = _magnitude(t)
        return (magnitude > 0) & (magnitude < (1 << jnp.finfo(t.dtype).nmant))

    near = subnormal(x.lower) | subnormal(x.upper)
    lo, hi = result.lower, result.upper
    if function is jnp.sin:
        lo = jnp.where(near, jnp.minimum(lo, -tiny), lo)
        hi = jnp.where(near, jnp.maximum(hi, tiny), hi)
    else:
        hi = jnp.where(near, 1., hi)

    def outward(v, target):
        # Preserve exact sine zeros. Clamp the outer edge at the real extrema.
        zeros = (_magnitude(x.lower) | _magnitude(x.upper)) == 0
        return jnp.where(zeros | (v == 0), v, jnp.nextafter(v, jnp.full_like(v, target)))

    return Interval(outward(lo, -1.), outward(hi, 1.))


def pair_trig(kind, x):
    """Use the same sectors for global selection and local curvature."""
    f, df = (jnp.sin, jnp.cos) if kind == "sin" else (jnp.cos, lambda v: -jnp.sin(v))
    bounds = pq.pair_range(x)
    left, right = df(bounds.lower), df(bounds.upper)
    increasing = left > 0
    monotone = ((bounds.upper - bounds.lower < jnp.pi)
                & ((increasing & (right > 0)) | ((left < 0) & (right < 0))))

    def curvature(p):
        box = pq.quadratic_range(p)
        h = _trig(box, f, df)
        c = 0.5 * box.lower + 0.5 * box.upper
        delta = p - c
        low, high = pq.quadratic_square(delta)
        core = f(c) + delta * df(c)
        return (core + pq._where(h.upper <= 0, low, high) * (-0.5 * h.upper),
                core + pq._where(h.lower <= 0, high, low) * (-0.5 * h.lower))

    ll, lu = curvature(x.lower)
    ul, uu = curvature(x.upper)

    # Do not lose constant subnormal endpoints in a range sum or midpoint.
    def constant(p):
        return ~jnp.any(_magnitude(p.linear), -1) & ~jnp.any(_magnitude(p.quadratic), (-2, -1))

    flat = constant(x.lower) & constant(x.upper)
    box = Interval(jnp.where(flat, x.lower.constant, bounds.lower),
                   jnp.where(flat, x.upper.constant, bounds.upper))
    hull = _trig(box, f, df)
    use_curve = ~flat & (monotone | pq._exact_singleton(x))
    lower = pq._where(use_curve, pq._where(increasing, ll, ul),
                      pq.constant_quadratic(hull.lower, x.source_size))
    upper = pq._where(use_curve, pq._where(increasing, uu, lu),
                      pq.constant_quadratic(hull.upper, x.source_size))
    return pq._finish(lower, upper, pq._input_valid(x))


def _dot_general(a, b, **params):
    """Retain the old point lift when zero terms can affect type promotion."""
    for model, point in ((a, b), (b, a)):
        if isinstance(model, tm.TaylorModel) and not tm._is_abstract(point):
            if any(v.dtype != model.dtype for v in jax.tree.leaves(model)):
                a, b = tm._promote(a, model), tm._promote(b, model)
            break
    return tm._dot_general(a, b, **params)


def _one_source(c, linear, quadratic):
    """Guard just the new interior vertex, assuming ordinary normal arithmetic."""
    r = qp._one_source(c, linear, quadratic)
    a, q = jnp.abs(linear[..., 0]), quadratic[..., 0, 0]
    interior = (a > 0) & (a < jnp.abs(q))

    def up(v):
        return jnp.nextafter(v, jnp.full_like(v, jnp.inf))

    ratio = up(a / jnp.where(interior, jnp.abs(q), 1))
    radius = up(up(0.5 * ratio) * a)
    return Interval(jnp.where(interior & (q > 0), -up(radius - c), r.lower),
                    jnp.where(interior & (q < 0), up(c + radius), r.upper))
