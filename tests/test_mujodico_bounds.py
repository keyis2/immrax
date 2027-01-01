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
