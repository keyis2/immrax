"""Separate critical point decisions from endpoint evaluation."""
from decimal import Decimal
from math import inf, nextafter, pi, ulp
import sys

import jax
import jax.numpy as jnp
import numpy as np

from immrax.inclusion import interval, natif, nif, pqif, PairedQuadratic, QuadraticPolynomial
import correction
from oracle import ERROR, S, fixed, point, reference


def cases():
    tiny = ulp(0.)
    yield from [(-0., -0.), (0., 0.), (-0., 0.), (0., -0.),
                (-tiny, tiny), (-1., tiny), (tiny, tiny),
                (1., 1.), (-1., -1.), (-sys.float_info.max, sys.float_info.max)]
    # All three neighboring representable endpoints, plus windows ending at
    # the next extremum of either kind and the next matching extremum.
    for k in [*range(-12, 13), -(2**30), 2**30, -(2**48), 2**48]:
        x = k*(pi/2)
        for w in (0., pi, 2*pi):
            y = x + w
            for l in (nextafter(x, -inf), x, nextafter(x, inf)):
                for u in (nextafter(y, -inf), y, nextafter(y, inf)):
                    if l <= u:
                        yield l, u
    for k in (40, 50, 52, 53, 54, 55, 60, 500, 1023):
        x = float(2**k)
        for i in range(16):
            l, u = x + i*ulp(x), x + (i+1)*ulp(x)
            yield l, l
            yield l, u
            yield -u, -l


class Errors:
    def __init__(self):
        self.rows = []

    def record(self, label, gap, l, u, *observed):
        if gap > ERROR:
            self.rows.append((gap, label, l, u, tuple(map(float, observed))))

    def show(self, title):
        if not self.rows:
            print(title, "0 resolved")
            return
        gap, label, l, u, values = max(self.rows)
        print(title, len(self.rows), f"worst {Decimal(gap)/S:.10E}", label,
              l.hex(), u.hex(), "got", values)


def check():
    if not hasattr(nif, "_trig"):
        values = jnp.array([ulp(0.), 1., 2.**53])
        for f in (jnp.sin, jnp.cos):
            out = natif(f)(interval(values))
            print("legacy", f.__name__, [float(x).hex() for x in out.lower],
                  [float(x).hex() for x in out.upper])
        return
    rows = list(cases())
    l, u = map(jnp.array, zip(*rows))
    x = interval(l, u)
    nonfinite = interval(jnp.array([-inf, 1., inf, -inf, jnp.nan, 0.]),
                         jnp.array([0., inf, inf, -inf, 1., jnp.nan]))
    endpoint, classes, excess, actual = (Errors() for _ in range(4))
    paired, inverted, combine = Errors(), Errors(), Errors()
    guarded, guarded_pair = Errors(), Errors()
    print("finite intervals per function", len(rows))
    for name, f, df in (("sin", jnp.sin, jnp.cos), ("cos", jnp.cos, lambda v: -jnp.sin(v))):
        natural = natif(f)
        out = natural(x)
        # Zero endpoint payload reveals precisely which +/-1 branches were
        # forced by the original classifier, even when f rounds to +/-1.
        forced = jax.jit(lambda box: nif._trig(box, jnp.zeros_like, df))(x)
        raw_l, raw_u = np.asarray(f(l)), np.asarray(f(u))
        lo, hi = np.asarray(out.lower), np.asarray(out.upper)
        minus, plus = np.asarray(forced.lower) == -1, np.asarray(forced.upper) == 1
        ref_lo = np.where(minus, -1, np.minimum(raw_l, raw_u))
        ref_hi = np.where(plus, 1, np.maximum(raw_l, raw_u))
        invalid = natural(nonfinite)
        assert np.all(invalid.lower == -1) and np.all(invalid.upper == 1)
        print(name, "signed zero endpoints", list(zip(lo[:4].tolist(), hi[:4].tolist())),
              "nonfinite hulls", len(invalid.lower))
        guarded_rule = jax.jit(lambda box: correction._trig(box, f, df))
        fixed_out = guarded_rule(x)
        fl, fu = np.asarray(fixed_out.lower), np.asarray(fixed_out.upper)
        bad = guarded_rule(nonfinite)
        assert np.all(bad.lower == -1) and np.all(bad.upper == 1)
        pair = pqif(f)(x)
        primitive = getattr(jax.lax, name + "_p")
        rules = {primitive: lambda v, **_: correction.pair_trig(name, v)}
        fixed_pair = pqif(f, primitive_rules=rules)(x)
        np.testing.assert_array_equal(fixed_pair.valid, pair.valid)
        pl, pu = np.asarray(fixed_pair.lower.constant), np.asarray(fixed_pair.upper.constant)
        valid = np.asarray(pair.valid)
        assert np.array_equal(~valid, np.array([b-a == inf for a, b in rows]))
        p, q = np.asarray(pair.lower.constant), np.asarray(pair.upper.constant)
        assert np.all(np.isfinite(p[valid])) and np.all(np.isfinite(q[valid]))
        assert np.all(np.isnan(p[~valid])) and np.all(np.isnan(q[~valid]))
        assert np.all(np.isnan(pl[~valid])) and np.all(np.isnan(pu[~valid]))
        for i, (a, b) in enumerate(rows):
            left, right, minimum, maximum = reference(a, b, name)
            low, high = (-S if minimum else left), (S if maximum else right)
            # Exact endpoints with only the observed critical decisions applied.
            cl = -S if minus[i] else left
            ch = S if plus[i] else right
            classes.record(name, max(cl-low, high-ch), a, b, minus[i], plus[i])
            excess.record(name, max(low-cl, ch-high), a, b, minus[i], plus[i])
            for t, value in ((a, raw_l[i]), (b, raw_u[i])):
                endpoint.record(name, abs(fixed(value)-point(t)[1 if name == "sin" else 2]),
                                t, t, value)
            combine.record(name, max(fixed(lo[i])-fixed(ref_lo[i]), fixed(ref_hi[i])-fixed(hi[i])),
                           a, b, lo[i], hi[i])
            actual.record(name, max(fixed(lo[i])-low, high-fixed(hi[i])), a, b, lo[i], hi[i])
            guarded.record(name, max(fixed(fl[i])-low, high-fixed(fu[i])), a, b, fl[i], fu[i])
            if not valid[i]:
                continue
            guarded_pair.record(name, max(fixed(pl[i])-low, high-fixed(pu[i])), a, b, pl[i], pu[i])
            paired.record(name, max(fixed(p[i])-low, high-fixed(q[i])), a, b, p[i], q[i])
            inverted.record(name, fixed(p[i])-fixed(q[i]), a, b, p[i], q[i])
        for t in (1., 2.**53, ulp(0.)):
            v = float(raw_l[next(i for i, row in enumerate(rows) if row == (t, t))])
            print(name, t.hex(), v.hex(), "signed endpoint error",
                  f"{Decimal(fixed(v)-point(t)[1 if name == 'sin' else 2])/S:.10E}")
    for errors, label in [(endpoint, "endpoint abs (uses)"), (classes, "classification inward"),
                          (excess, "classification outward"), (combine, "assembly inward"), (actual, "natural inward"),
                          (paired, "paired inward"), (inverted, "paired reversed"),
                          (guarded, "guarded natural inward"), (guarded_pair, "guarded paired inward")]:
        errors.show(label)
    assert not guarded.rows and not guarded_pair.rows
    check_fibers()


def check_fibers():
    # Nonconstant monotone, singleton critical, nonsingleton critical and
    # invalid rows. Check the end fibers using exact stored coefficients.
    def polynomial(c):
        return QuadraticPolynomial(jnp.array(c), jnp.full((5, 1), .125), jnp.zeros((5, 1, 1)))

    x = PairedQuadratic(polynomial([.25, 0., 1.5, -2., .25]),
                        polynomial([.5, 0., 1.75, -1., .5]), [True]*4 + [False])

    def at(p, i, z):
        return (fixed(p.constant[i]) + fixed(p.linear[i, 0])*z
                + fixed(p.quadratic[i, 0, 0])//2)

    for name in ("sin", "cos"):
        bound = correction.pair_trig(name, x)
        np.testing.assert_array_equal(bound.valid, x.valid)
        assert np.isnan(bound.lower.constant[-1]) and np.isnan(bound.upper.constant[-1])
        for i in range(4):
            for z in (-1, 1):
                l = float(x.lower.constant[i]) + z/8
                u = float(x.upper.constant[i]) + z/8
                a, b, minimum, maximum = reference(l, u, name)
                assert at(bound.lower, i, z) <= (-S if minimum else a)
                assert at(bound.upper, i, z) >= (S if maximum else b)
    print("guarded nonconstant pairs, 16 end fibers and invalid flags checked")
