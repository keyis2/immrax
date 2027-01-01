import jax
import jax.numpy as jnp
import pytest

from immrax.inclusion import Interval, natif


@pytest.mark.parametrize("function", [jnp.sin, jnp.cos])
def test_trig_periods_and_points(function):
    lo = jnp.array([0., -4., 1., 3., -2., -3., 1e17])
    hi = lo + jnp.array([0., 5., 2., 1., 7., 4., 0.])
    result = natif(function)(Interval(lo, hi))
    samples = function(jnp.linspace(lo, hi, 257))
    # Interpolation near 1e17 can leave the singleton.
    samples = samples.at[:, -1].set(function(lo[-1]))
    assert jnp.all(result.lower <= samples)
    assert jnp.all(samples <= result.upper)
    assert result.lower[-1] == result.upper[-1] == function(lo[-1])


def test_same_variable_is_distinct_from_same_box():
    box = Interval(jnp.array(-.005), jnp.array(.015))
    same = natif(lambda x: x*x)(box)
    separate = natif(lambda x, y: x*y)(box, box)
    assert same.lower == 0
    assert separate.lower < 0
    points = jnp.linspace(box.lower, box.upper, 101)
    assert jnp.all((same.lower <= points**2) & (points**2 <= same.upper))
    products = points[:, None] * points
    assert jnp.all((separate.lower <= products) & (products <= separate.upper))


def test_one_source_interior_extrema_and_linear_case():
    from immrax.inclusion import QuadraticPolynomial
    from immrax.inclusion.quadratic_polynomial import quadratic_range

    a = jnp.array([1., -1., 0., 3., 1.])
    q = jnp.array([2., -2., 0., 1., 0.])
    p = QuadraticPolynomial(jnp.zeros_like(a), a[:, None], q[:, None, None])
    r = quadratic_range(p)
    assert r.lower[0] == -.25 and r.upper[1] == .25
    t = jnp.linspace(-1., 1., 257)[:, None]
    y = a*t + q*t*t/2
    assert jnp.all((r.lower <= y) & (y <= r.upper))


@pytest.mark.parametrize("function,lo,hi,point", [
    (lambda x: jax.lax.cond(x > 0, lambda: 1., lambda: 0.), -1., 1., 1.),
    (lambda x: jax.lax.while_loop(lambda y: y < 1, lambda y: y+1, x), 0., 1., .5),
    (lambda x: jnp.arctan2(x, -1.), -1., 1., 0.),
    (lambda x: x.astype(bool), -1., 1., 0.),
    (jnp.sqrt, -1., 1., 1.),
    (jnp.log, -1., 1., 1.),
    (jnp.log1p, -2., 0., 0.),
])
def test_interior_and_partial_domains(function, lo, hi, point):
    box = natif(function)(Interval(jnp.array(lo), jnp.array(hi)))
    assert box.lower <= function(jnp.array(point)) <= box.upper


@pytest.mark.parametrize("function", [
    lambda i: jnp.array([0., 1., 0.])[i],
    lambda i: jnp.zeros(3).at[i].set(1.),
    lambda i: jnp.zeros(3).at[i].add(1.),
])
def test_untracked_indices_include_interior_destinations(function):
    actual = natif(function)(Interval(jnp.array(0), jnp.array(2)))
    for i in range(3):
        assert jnp.all((actual.lower <= function(i)) & (function(i) <= actual.upper))


def test_arcsine_endpoints_and_point():
    box = Interval(jnp.array([-1., 0., .2]), jnp.array([.1, 0., 1.]))
    out = natif(jnp.arcsin)(box)
    samples = jnp.arcsin(jnp.linspace(box.lower, box.upper, 51))
    assert jnp.all((out.lower <= samples) & (samples <= out.upper))
