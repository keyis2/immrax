"""Focused CPU probes. Run python -m review.staging.regression from the root."""

import sys

import jax
import jax.numpy as jnp
from jax import lax

from immrax.inclusion import Interval, PairedQuadratic, QuadraticPolynomial, natif, pqif, tmif
from immrax.inclusion.paired_quadratic import pair_range, pair_status
from immrax.inclusion.taylor import register_taylor_rule, taylor_inclusion_registry
from immrax.inclusion.taylor import TaylorModel, normalized_taylor_seed, taylor_range


def abstract(transform, lo, hi):
    if transform is natif:
        return Interval(lo, hi)
    seed = normalized_taylor_seed(lo, hi)
    if transform is tmif:
        return seed
    p = QuadraticPolynomial(seed.constant, seed.linear, seed.quadratic)
    return PairedQuadratic(p, p)


def box(value):
    if isinstance(value, TaylorModel):
        return taylor_range(value)
    if isinstance(value, PairedQuadratic):
        assert jnp.all(value.valid)
        return pair_range(value)
    return value if isinstance(value, Interval) else Interval(value, value)


def same(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for x, y in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        assert jnp.shape(x) == jnp.shape(y) and jnp.array_equal(x, y), (x, y)


def recurrence(x, *, length, reverse, no_xs, lag, explicit=False):
    a, b = x[0], x[1]

    def step(carry, z):
        p, (q,) = carry
        v = p + a + (b if no_xs else z)
        return (v, (p,)), (v + b, p if lag else v + q)

    state = (0., (1.,))
    if not explicit:
        return lax.scan(step, state, None if no_xs else x[:length],
                        length=length, reverse=reverse)
    # Keep the unchanged one-step lag as an array in the filtered trace.
    state = jax.tree.map(jnp.asarray, state)
    rows = [None] * length
    for i in reversed(range(length)) if reverse else range(length):
        state, rows[i] = step(state, None if no_xs else x[i])
    return state, tuple(jnp.stack(col) for col in zip(*rows))


def check_scan(transform, length, reverse=False, no_xs=False, lag=False):
    lo = jnp.array([1., -2., 4., 3.])
    hi = lo + .5
    arg = abstract(transform, lo, hi)

    def run(x, explicit=False):
        return recurrence(x, length=length, reverse=reverse, no_xs=no_xs,
                          lag=lag, explicit=explicit)

    scan, = (e for e in jax.make_jaxpr(run)(lo).jaxpr.eqns if e.primitive is lax.scan_p)
    assert scan.params["num_consts"] == 2 and scan.params["num_carry"] == 2
    outputs = transform(run)(arg)
    if length:
        same(outputs, transform(lambda x: run(x, True))(arg))
    for sample in (lo, (lo + hi) / 2, hi, lo + jnp.array([.5, 0., .25, .5])):
        actual = jax.tree.leaves(run(sample))
        if length:
            same(actual, jax.tree.leaves(run(sample, True)))
        for out, point in zip(outputs, actual, strict=True):
            bounds = box(out)
            assert jnp.shape(bounds.lower) == jnp.shape(point)
            assert jnp.all((bounds.lower <= point) & (point <= bounds.upper))


def check_weak(transform):
    # JAX promotes the weak initial scalar to the strong float32 carry dtype.
    def run(x):
        return lax.scan(lambda c, z: (c + z, c), 0., x)

    lo = jnp.array([1., 2.], dtype=jnp.float32)
    hi = lo + .5
    out = transform(run)(abstract(transform, lo, hi))
    for value, lower, upper in zip(out, run(lo), run(hi), strict=True):
        bounds = box(value)
        same(bounds, Interval(lower, upper))
        for endpoint in (bounds.lower, bounds.upper):
            assert endpoint.dtype == lo.dtype and not endpoint.weak_type


def check_predicate(transform):
    # The true domain identifies which part of x can be multiplied by one.
    def run(x):
        def step(mask, _):
            return x > 0., x * mask
        return lax.scan(step, x > 0., None, length=2)[1]

    arg = Interval(jnp.array([-1.]), jnp.array([2.]))
    same(transform(run)(arg), Interval(jnp.zeros((2, 1)), jnp.full((2, 1), 2.)))


def check_last_step(transform):
    # erf sees a point at step 1 and needs an abstract rule only at step 2.
    def scan(x, length):
        return lax.scan(lambda c, _: (c + x, lax.erf(c)),
                        jnp.zeros_like(x), None, length=length)

    lo = jnp.array([-1.])
    arg = abstract(transform, lo, lo + 2)
    try:
        transform(lambda x: scan(x, 2))(arg)
    except NotImplementedError as exc:
        assert "erf" in str(exc)
    else:
        raise AssertionError("second step bypassed erf")
    final, ys = transform(lambda x: scan(x, 1))(arg)
    same(box(final), box(arg))
    same(ys, jnp.zeros((1, 1)))


def check_closed(transform):
    gain = jnp.array([2., 3.])
    offset = jnp.array([4., 5.])

    @jax.jit
    def inner(x):
        return x * gain + offset

    lo = jnp.array([1., 2.])
    hi = lo + 1
    eq, = jax.make_jaxpr(inner)(lo).jaxpr.eqns
    assert len(eq.params["jaxpr"].consts) == 2
    same(box(transform(inner)(abstract(transform, lo, hi))), Interval(inner(lo), inner(hi)))


def check_guard(transform):
    root = jax.jit(lax.sqrt)
    x = jnp.array([1., -1.])
    arg = abstract(transform, x, x + .5)
    results = transform(lambda v: (root(v), root(v + 2.)))(arg)
    for i, result in enumerate(results):
        expected = jnp.array([True, bool(i)])
        direct = transform(lambda v: root(v + 2. * i))(arg)
        if transform is pqif:
            for key in ("valid", "finite", "ordered"):
                same(pair_status(result)[key], pair_status(direct)[key])
            same(result.valid, expected)
        else:
            def finite(y):
                r = box(y)
                return jnp.isfinite(r.lower) & jnp.isfinite(r.upper)
            same(finite(result), finite(direct))
            same(finite(result), expected)


def check_unsupported(transform):
    inner = jax.jit(lax.erf)
    x = jnp.array([1.])
    arg = abstract(transform, x, x + .5)

    def dead(v):
        inner(v)
        inner(v + 1.)
        return v

    same(transform(dead)(arg), arg)
    try:
        transform(lambda v: (inner(v), inner(v + 1.)))(arg)
    except NotImplementedError as exc:
        assert "erf" in str(exc)
    else:
        raise AssertionError("live erf bypassed")


def check_registry():
    inner = jax.jit(lax.stop_gradient)
    run = lambda x: (inner(x), inner(x + 2.))
    lo = jnp.array([1.])
    a, b = jax.make_jaxpr(run)(lo).jaxpr.eqns[::2]
    assert a.params["jaxpr"] is b.params["jaxpr"]

    def build(accept):
        def rule(x):
            return PairedQuadratic(x.lower, x.upper, x.valid & accept)
        return pqif(run, primitive_rules={lax.stop_gradient_p: rule})

    yes, no = build(True), build(False)
    for fn, accept, x in ((yes, True, lo), (no, False, lo), (yes, True, lo + 4)):
        for i, y in enumerate(fn(abstract(pqif, x, x + 1))):
            same(y.valid, jnp.array([accept]))
            same(y.lower.constant, x + .5 + 2 * i)


def check_metadata(transform):
    # A pure rule records a certificate on a fresh object. The second rule
    # requires it. Neither mutates an operand or depends on invocation count.
    inner = jax.jit(lax.neg)
    x = jnp.array([1.])
    arg = abstract(transform, x, x + .5)

    def mark(v):
        y = -v
        y.certified = True
        return y

    def use(v):
        if transform is pqif:
            return PairedQuadratic(v.lower, v.upper, v.valid & getattr(v, "certified", False))
        assert getattr(v, "certified", False), "missing Taylor certificate"
        return v

    rules = {lax.neg_p: mark, lax.stop_gradient_p: use}
    one = lambda v: lax.stop_gradient(inner(v))
    two = lambda v: (one(v), one(v + 2.))
    if transform is pqif:
        apply = lambda f: pqif(f, primitive_rules=rules)(arg)
        assert apply(one).valid.all()
        first, second = apply(two)
        assert first.valid.all() and second.valid.all(), "certificate lost, valid=False"
    else:
        before = taylor_inclusion_registry.copy()
        try:
            for op, rule in rules.items():
                register_taylor_rule(op, rule)
            tmif(one)(arg)
            tmif(two)(arg)
        finally:
            taylor_inclusion_registry.clear()
            taylor_inclusion_registry.update(before)


def install_review_helpers():
    """Wire only this fresh CLI process, before test registrations or traces."""
    from functools import partial
    from immrax.inclusion import nif, paired_quadratic_transform as pair, taylor
    from review.staging.correction import scan, trusted_calls

    paired_defaults = pair.pair_primitive_rules.copy()
    taylor_defaults = taylor.taylor_inclusion_registry.copy()
    pair.repeated_calls = lambda eqs, evaluate: trusted_calls(
        eqs, evaluate, evaluate.keywords["registry"], paired_defaults)
    taylor.repeated_calls = lambda eqs, evaluate: trusted_calls(
        eqs, evaluate, taylor.taylor_inclusion_registry, taylor_defaults)
    pair.scan = taylor.scan = scan
    nif.inclusion_registry[lax.scan_p] = partial(scan, nif.natif_jaxpr)


def main():
    failures = []
    check_registry()
    print("paired local rules ok")
    for transform in (natif, tmif, pqif):
        scans = [
            ("closed", check_closed),
            ("zero", lambda t: check_scan(t, 0, reverse=True)),
            ("one", lambda t: check_scan(t, 1)),
            ("last-step", check_last_step),
            ("weak", check_weak),
            ("reverse", lambda t: check_scan(t, 4, reverse=True)),
            ("no-xs", lambda t: check_scan(t, 4, no_xs=True)),
            ("lag", lambda t: check_scan(t, 4, lag=True)),
            ("reverse-lag", lambda t: check_scan(t, 4, reverse=True, lag=True)),
        ]
        calls = [("guard", check_guard), ("unsupported", check_unsupported),
                 ("metadata", check_metadata)] if transform is not natif else [("predicate", check_predicate)]
        for label, check in scans + calls:
            try:
                check(transform)
            except Exception as exc:
                failures.append((transform.__name__, label))
                print(*failures[-1], type(exc).__name__, str(exc).split("\n")[0][:160])
            else:
                print(transform.__name__, label, "ok")
    if failures:
        raise SystemExit(f"{len(failures)} failed")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    if "--fixed" in sys.argv:
        install_review_helpers()
    if "--bench" in sys.argv:
        from benchmarks.mujodico import CASES, measure, scan
        print("transform,trace_s,compile_s,eqns,warm_s,max_width")
        for transform in (natif, tmif, pqif):
            print(transform.__name__, measure(scan, transform, CASES[scan]), sep=",")
    else:
        main()
