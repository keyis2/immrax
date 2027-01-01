"""Proposed local natif rules. No registry mutation on import."""
from functools import partial
import math

import jax
import jax.numpy as jnp
from jax import lax


def integer(dtype):
    return jnp.issubdtype(dtype, jnp.integer)


def widen(lo, hi, unsafe):
    info = jnp.iinfo(lo.dtype)
    return (jnp.where(unsafe, jnp.full_like(lo, info.min), lo),
            jnp.where(unsafe, jnp.full_like(hi, info.max), hi))


def cast_bounds(lo, hi, **params):
    """Integral source and destination. Never compute a width in a narrow dtype."""
    a = lax.convert_element_type_p.bind(lo, **params)
    b = lax.convert_element_type_p.bind(hi, **params)
    src, dst = jnp.iinfo(lo.dtype), jnp.iinfo(a.dtype)
    outside = jnp.zeros_like(lo, dtype=bool)
    if dst.min > src.min:
        outside |= lo < dst.min
    if dst.max < src.max:
        outside |= hi > dst.max
    return widen(a, b, (lo > hi) | ((lo != hi) & outside))


def sum_bounds(a, b, c, d):
    def endpoint(x, y):
        z = x + y
        return z, ((y > 0) & (z < x)) | ((y < 0) & (z > x))

    lo, left = endpoint(a, c)
    hi, right = endpoint(b, d)
    return widen(lo, hi, (left | right) & ((a != b) | (c != d)))


def rules(nif):
    """Return overrides for a private copy of the bad2e4b interpreter."""
    box, Interval = nif.interval, nif.Interval
    choices = nif._discrete_enclosure

    def attach(lo, hi, mask, source):
        return nif._with_discrete_enclosure(Interval(lo, hi), lo, hi, mask, source)

    def cast(x, **params):
        dst = params["new_dtype"]
        if dst == jnp.bool_ and integer(x.dtype):
            return Interval((x.lower > 0) | (x.upper < 0),
                            (x.lower != 0) | (x.upper != 0))
        if not (integer(x.dtype) and integer(dst)):
            return nif._inclusion_convert_element_type_p(x, **params)
        d = choices(x)
        if d is None:
            return Interval(*cast_bounds(x.lower, x.upper, **params))
        return attach(*cast_bounds(d.lower, d.upper, **params), d.mask, d.source)

    def add(x, y):
        a, b = box(x), box(y)
        if not integer(a.dtype):
            return nif._inclusion_add_p(x, y)
        d = choices(a) or choices(b)
        if d is not None:
            left, right = (nif._scenario_bounds(v, d.source, d.lower.shape[-1])
                           for v in (a, b))
            if left is not None and right is not None:
                al, au, am = left
                bl, bu, bm = right
                return attach(*sum_bounds(al, au, bl, bu), am & bm, d.source)
        return Interval(*sum_bounds(a.lower, a.upper, b.lower, b.upper))

    def extrema(rule, x, **params):
        out = rule(x, **params)
        # One token cannot identify several independent winners.
        return Interval(out.lower, out.upper) if out.size != 1 else out

    def read(primitive, operand, *indices, **params):
        if not any(isinstance(i, Interval) for i in indices):
            return nif._make_inclusion_passthrough_p(primitive)(operand, *indices, **params)
        data = box(operand)
        shape = jax.eval_shape(partial(primitive.bind, **params), data.lower,
                               *(box(i).lower for i in indices)).shape
        lo, hi = jnp.min(data.lower), jnp.max(data.upper)
        if params.get("mode") == lax.GatherScatterMode.FILL_OR_DROP:
            fill = params["fill_value"]
            if fill is None or not math.isfinite(fill):
                raise NotImplementedError("need finite gather fill")
            lo, hi = jnp.minimum(lo, fill), jnp.maximum(hi, fill)
        return Interval(jnp.broadcast_to(lo, shape), jnp.broadcast_to(hi, shape))

    def scatter(operand, indices, updates, **params):
        if params.get("update_jaxpr") is not None:
            raise NotImplementedError("replacement scatter only")
        base, idx, val = map(box, (operand, indices, updates))
        if not val.size:
            return Interval(base.lower, base.upper)
        dims = lax.ScatterDimensionNumbers((), (0,), (0,))
        if (params["dimension_numbers"] != dims or len(base.shape) != 1
                or idx.shape != val.shape + (1,) or idx.dtype not in (jnp.int32, jnp.int64)
                or params["mode"] not in (lax.GatherScatterMode.FILL_OR_DROP,
                                          lax.GatherScatterMode.PROMISE_IN_BOUNDS)):
            return Interval(jnp.minimum(base.lower, jnp.min(val.lower)),
                            jnp.maximum(base.upper, jnp.max(val.upper)))

        # Axes: writes, destinations, alternatives. Never zip distinct writes.
        d = choices(idx)
        if d is None:
            lo, hi, live = idx.lower[..., None], idx.upper[..., None], True
        else:
            lo, hi, live = d.lower, d.upper, d.mask
        grid = jnp.arange(base.size)[None, :, None]
        lo, hi = (x.reshape(val.size, 1, -1) for x in (lo, hi))
        live = jnp.broadcast_to(live, idx.shape + (lo.shape[-1],)).reshape(lo.shape)
        may = (live & (lo <= grid) & (grid <= hi)).any(-1)
        may |= ~live.any(-1)  # No witness: conservatively allow any destination.
        must = live.any(-1) & (~live | ((lo == grid) & (hi == grid))).all(-1)
        # Union every possible winner. Retain the old value unless overwritten.
        def side(old, new, reduce):
            candidates = new.reshape(-1, 1)
            filler = jnp.where(must.any(0), candidates[must.argmax(0), 0], old)
            return reduce(jnp.vstack([filler, jnp.where(may, candidates, filler)]), axis=0)

        return Interval(side(base.lower, val.lower, jnp.min),
                        side(base.upper, val.upper, jnp.max))

    def refuse(*args, **params):
        raise NotImplementedError("reduction scatter needs a separate rule")

    return {
        lax.argmin_p: partial(extrema, nif._inclusion_argmin_p),
        lax.argmax_p: partial(extrema, nif._inclusion_argmax_p),
        lax.convert_element_type_p: cast,
        lax.add_p: add,
        lax.dynamic_slice_p: partial(read, lax.dynamic_slice_p),
        lax.gather_p: partial(read, lax.gather_p),
        lax.scatter_p: scatter,
        lax.scatter_add_p: refuse,
        lax.scatter_max_p: refuse,
        lax.scatter_min_p: refuse,
    }
