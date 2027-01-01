import jax
import jax.numpy as jnp
import pytest

from benchmarks.mujodico import bounds, scan, solve
from immrax.inclusion import Interval, natif, tmif, pqif


@pytest.mark.parametrize("transform", [natif, tmif, pqif])
def test_scan_rolls_and_contains(transform):
    x = jnp.array([0., 1.])
    run = bounds(scan, transform)
    traced = jax.make_jaxpr(run)(x, x + 1)
    assert "scan[" in str(traced)
    result = run(x, x + 1)
    for point in (x, x + .5, x + 1):
        y = scan(point)
        assert jnp.all((result.lower <= y + 1e-12) & (y <= result.upper + 1e-12))


@pytest.mark.parametrize("length", [0, 1, 4])
def test_reverse_scan_with_point_initial_state(length):
    def f(x):
        return jax.lax.scan(lambda c, v: (c + v, c + v), 0., x, reverse=True)

    x = jnp.arange(length, dtype=float)
    result = natif(f)(Interval(x, x + 1))
    for actual, expected in zip(result, f(x + 1)):
        assert jnp.array_equal(actual.upper if isinstance(actual, Interval) else actual, expected)


def test_cholesky_substitutions():
    x = jnp.array([0.2, 0.1, 0.3])
    result = bounds(solve, natif)(x - .001, x + .001)
    y = solve(x)
    assert jnp.all((result.lower <= y) & (y <= result.upper))
