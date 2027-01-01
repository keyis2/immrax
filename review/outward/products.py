"""Small exact operands, one-source fibers, and public transform dispatch."""
from fractions import Fraction as F

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

import correction
from immrax.inclusion import interval, tmif, taylor as tm, quadratic_polynomial as qp
from immrax.inclusion import paired_quadratic as pq, pqif


def same(x, y):
    left, right = jax.tree.leaves(x), jax.tree.leaves(y)
    assert len(left) == len(right)
    for a, b in zip(left, right):
        np.testing.assert_array_equal(a, b, strict=True)


def rejects(kind, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except kind:
        return
    raise AssertionError("missing rejection")


def model(c, a, q, low, high):
    return tm.TaylorModel(c, jnp.asarray(a)[..., None], jnp.asarray(q)[..., None, None],
                          interval(low, high))


def dot(a, b):
    return lax.dot_general(a, b, (((0,), (0,)), ((), ())))


def dimensions():
    # Two free dimensions, two permuted batch axes, two contractions.
    shape = (2, 2, 3, 2, 2)
    c = jnp.arange(np.prod(shape), dtype=float).reshape(shape) % 5 - 2
    x = model(c, c+1, -c, c-2, c+1)
    b = jnp.arange(72., dtype=float).reshape(3, 2, 3, 2, 2) % 7 - 3
    for dims, rhs, expr in [
        ((((2, 0), (0, 4)), ((4, 1), (1, 3))), b, "abcde,cegba->ebdg"),
        ((((), ()), ((), ())), b[0, 0, :, 0, 0], "abcde,g->abcdeg"),
    ]:
        fn = lambda a, b: lax.dot_general(a, b, dims)
        def contract(v, w=rhs):
            return np.einsum(expr, np.asarray(v), np.asarray(w))
        pos, neg = np.maximum(rhs, 0), np.minimum(rhs, 0)
        def bound(l, u):
            return contract(l, pos) + contract(u, neg)
        expected = model(contract(c), contract(c+1), contract(-c),
                         bound(c-2, c+1), bound(c+1, c-2))
        same(tmif(fn)(x, rhs), expected)
        same(tmif(fn)(x, tm.constant_taylor_model(rhs, 1)), expected)
    print("batch, multiple contractions and outer product exact")


def taylor():
    dimensions()
    x = model([2., -3.], [1., -2.], [-2., 4.], [-1., 3.], [2., 5.])
    y = jnp.array([-2., 3.])
    for factor in (y, tm.constant_taylor_model(y, 1)):
        for args in ((x, factor), (factor, x)):
            same(tmif(dot)(*args), model(-13., -8., 16., 5., 17.))
    other = model([-3.], [2.], [2.], [-2.], [1.])
    same(tmif(dot)(x[:1], other), model(-6., 1., 14., -24., 13.))
    seed = tm.normalized_taylor_seed(jnp.array([-2., 1.]), jnp.array([2., 3.]))
    masked = tmif(lambda x: dot(x, (x > 0).astype(x.dtype)))(seed)
    same(masked, tm.TaylorModel(2., jnp.ones(2), jnp.zeros((2, 2)), interval(-1., 1.)))
    rejects(ValueError, tmif(dot), x, seed)
    print("signed scales, crossed remainders, converted mask and mismatch rejection checked")

    one = tm.constant_taylor_model(jnp.ones(1), 1)
    top = tm._top_like(one)
    for v in (2., -2., 0., -0., np.inf, np.nan):
        factor = jnp.array([v])
        lifted = tm.constant_taylor_model(factor, 1)
        res = tmif(dot)(top, factor)
        old = tmif(dot)(top, lifted)
        assert np.isnan(old.remainder.lower) and np.isnan(old.remainder.upper)
        print("top times", v, "raw R", float(res.remainder.lower), float(res.remainder.upper),
              "lifted R NaN")
        if not np.isfinite(v):
            assert np.isnan(tmif(dot)(one, factor).remainder.lower)
    bad = tm.normalized_taylor_seed(jnp.array([1.]), jnp.array([0.]))
    assert np.isnan(tmif(dot)(bad, jnp.ones(1)).constant)
    negzero = tmif(dot)(one, jnp.array([-0.]))
    print("negative zero linear sign bit", bool(np.signbit(negzero.linear[0])))

    # Exact fractions evaluate the actual stored coefficients as reals.
    t = 1. + 2.**-52
    result = tmif(dot)(tm.constant_taylor_model(jnp.array([t]), 1), jnp.array([t]))
    gap = F(t)**2 - F(float(result.constant))
    assert gap == F(1, 2**104) and result.remainder.upper == 0
    seed = tm.normalized_taylor_seed(jnp.array([-1.]), jnp.array([1.]))
    z = tmif(lambda x: dot(jnp.concatenate((x, x)), jnp.array([1., 2.**-53])))(seed)
    same(z, model(0., 1., 0., 0., 0.))
    print("FP64 product short by", float(gap), "sum at z=1 short by", 2.**-53)

    # Public constructor accepts heterogeneous coefficient arrays.
    a = jnp.array([1., 2.**-24], dtype=jnp.float32)
    b = jnp.ones_like(a)
    zeros = jnp.zeros_like(a)
    mixed = model(jnp.ones(2), a, zeros, zeros, zeros)
    out = tmif(dot)(mixed, b)
    lifted = tmif(dot)(mixed, tm.constant_taylor_model(b, 1))
    print("mixed linear raw/lifted", out.linear.dtype, float(out.linear[0]),
          lifted.linear.dtype, float(lifted.linear[0]), "gap", float(lifted.linear[0]-out.linear[0]))
    preferred = lambda x, y: lax.dot_general(x, y, (((0,), (0,)), ((), ())),
                                             preferred_element_type=jnp.float64)
    print("preferred output point/model", preferred(a, b).dtype,
          tmif(preferred)(tm.constant_taylor_model(a, 1), b).dtype)
    params = {"dimension_numbers": (((0,), (0,)), ((), ()))}
    for args in ((mixed, b), (b, mixed)):
        same(correction._dot_general(*args, **params), lifted)
    same(correction._dot_general(x, y, **params), tmif(dot)(x, y))
    rejects(ValueError, correction._dot_general, x, tm.constant_taylor_model(y, 2), **params)
    print("guarded mixed operands agree with lift on both sides")

def quadratic():
    # Small dyadic coefficients make the grid evaluations exact. Include
    # nonsymmetric matrices and every multiplicity type through degree four.
    a = jnp.arange(8., dtype=float).reshape(2, 4) - 3
    q = jnp.arange(32., dtype=float).reshape(2, 4, 4) % 9 - 4
    x = qp.QuadraticPolynomial(jnp.array([-1., 2.]), a, q)
    y = qp.QuadraticPolynomial(-x.constant, 2-a, -q)
    linear, quad = qp._component_ranges(x)
    same(linear, interval(jnp.array([-6., -10.]), jnp.array([6., 10.])))
    for r in range(2):
        diag = [float(q[r, i, i])/2 for i in range(4)]
        off = sum(abs(float(q[r, i, j]+q[r, j, i]))/2 for i in range(4) for j in range(i))
        assert quad.lower[r] == sum(min(t, 0) for t in diag)-off
        assert quad.upper[r] == sum(max(t, 0) for t in diag)+off
    z = np.indices((3,)*4).reshape(4, -1).T - 1.
    def evaluate(p):
        return (np.asarray(p.constant) + np.einsum("...i,ni->n...", p.linear, z)
                + np.einsum("...ij,ni,nj->n...", p.quadratic, z, z)/2)
    def covers(bounds, value):
        lo, hi = map(evaluate, bounds)
        assert np.all(lo <= value) and np.all(value <= hi)
    for options in ({}, {"reduction": None}, {"collect_cubic": True},
                    {"reduction": "chebyshev3"}, {"reduction": "chebyshev4"}):
        covers(qp.quadratic_product(x, y, **options), evaluate(x)*evaluate(y))
        covers(qp.quadratic_sum_products(x, y, **options), (evaluate(x)*evaluate(y)).sum(1))
    copy = qp.QuadraticPolynomial(x.constant, a, q)
    same(qp.quadratic_product(x, x), qp.quadratic_product(x, copy))
    for policy in (None, "chebyshev3"):
        covers(qp.quadratic_square(x, reduction=policy), evaluate(x)**2)
    for rule in (qp.quadratic_product, qp.quadratic_sum_products):
        rejects(ValueError, rule, x, x, collect_cubic=True, reduction="chebyshev3")
        rejects(ValueError, rule, x, x, reduction="unknown")
    rejects(ValueError, qp.quadratic_sum_products, x, y, axis=1)
    rejects(ValueError, qp.quadratic_square, x, reduction="chebyshev4")
    print("component ranges, dyadic grid (81 sources), policies and rejections checked")

    p = qp.QuadraticPolynomial(1., [2.**-53, 0.], jnp.zeros((2, 2)))
    pair = pq.PairedQuadratic(p, p)
    assert qp.quadratic_range(p).upper == 1 and pq.pair_range(pair).upper == 1
    assert pq.pair_status(pair)["ordered"]
    print("range at (1,0) short by", 2.**-53, "valid ordered singleton")
    p = qp.QuadraticPolynomial(0., [1.], [[3.]])
    r = qp.quadratic_range(p)
    print("vertex lower", float(r.lower), "signed error",
          float(F(float(r.lower)) + F(1, 6)), "upper", float(r.upper))
    if hasattr(qp, "_one_source"):
        # Positive and negative stationary points, cancellation and boundary ties.
        c = jnp.array([0., 0., 1./6, -1./6, 0., 0.])
        a = jnp.ones((6, 1))
        q = jnp.array([3., -3., 3., -3., 1., -1.])[:, None, None]
        g = jax.jit(correction._one_source)(c, a, q)
        for i in range(6):
            target = F(float(c[i])) - 1 / (2*F(float(q[i, 0, 0])))
            assert F(float(g.lower[i])) <= target <= F(float(g.upper[i]))
        print("guarded vertex lower", float(g.lower[0]), "plus sign, cancellation and ties checked")
    # Pair flags are local to contributing axes, not Taylor top.
    pair = pq.pair_from_interval(interval(jnp.array([[1., 1.], [0., 1.]]),
                                          jnp.array([[2., 2.], [1., 0.]])), 1)
    out = pqif(lambda x: x @ jnp.ones(2))(pair)
    np.testing.assert_array_equal(out.valid, [True, False])
    print("paired dot validity", np.asarray(out.valid).tolist())
