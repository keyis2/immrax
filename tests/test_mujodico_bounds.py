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
