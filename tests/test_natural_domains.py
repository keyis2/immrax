"""Counterexamples for natural inclusion of control flow and partial domains."""

import jax.numpy as jnp
from jax import lax
import pytest

from immrax.inclusion import interval, natif


@pytest.mark.parametrize("function, lo, hi, witness", [
    (lambda x: lax.cond(x > 0, lambda: 1., lambda: 0.), -1., 1., 1.),
    (lambda x: lax.while_loop(lambda y: y < 1, lambda y: y + 1, x), 0., 1., .5),
    (jnp.sqrt, -1., 1., 1.),
    (jnp.log, -1., 1., 1.),
])
def test_contains_concrete_result(function, lo, hi, witness):
    bound = natif(function)(interval(lo, hi))
    assert bound.lower <= function(jnp.asarray(witness)) <= bound.upper


def test_cond_keeps_both_outputs_and_only_feasible_branches():
    def choose(flag, x):
        return lax.cond(flag, lambda a: (a, 2.), lambda a: (-a, 8.), x)

    for lower, upper, expected in [
        (False, True, (-4., 4., 2., 8.)),
        (True, True, (3., 4., 2., 2.)),
    ]:
        x, y = natif(choose)(interval(lower, upper), interval(3., 4.))
        assert (x.lower, x.upper, y.lower, y.upper) == expected


def test_while_distinguishes_definite_exit_and_mixed_exit_after_a_step():
    def run(x, limit, delta):
        return lax.while_loop(lambda s: s[0] < limit,
                              lambda s: (s[0] + delta, s[1] + 1, True),
                              (x, jnp.int32(0), False))

    step = natif(run)
    x, count, flag = step(interval(0., .25), 1., 1.)
    assert (x.lower, x.upper, count.lower, count.upper) == (1., 1.25, 1, 1)
    assert flag.lower and flag.upper

    x, count, flag = step(interval(0., .25), 1.125, 1.)
    assert (x.lower, x.upper) == (-jnp.inf, jnp.inf)
    info = jnp.iinfo(jnp.int32)
    assert (count.lower, count.upper) == (info.min, info.max)
    assert not flag.lower and flag.upper


@pytest.mark.parametrize("function", [jnp.sqrt, jnp.log])
def test_domain_crossing_only_widens_affected_coordinates(function):
    x = natif(function)(interval(jnp.array([-1., 1.]), jnp.array([1., 1.])))
    assert (x.lower[0], x.upper[0]) == (-jnp.inf, jnp.inf)
    assert x.lower[1] == x.upper[1] == function(1.)


@pytest.mark.parametrize("function, lo, hi, witness", [
    (jnp.log1p, -2., 0., -.5),
    (lambda y: jnp.arctan2(y, -1.), -1., 1., 0.),
    (lambda y: jnp.arctan2(y, -1.), 0., 1., -0.),
    (lambda x: x.astype(bool), -1., 1., 0.),
    (lambda x: x.astype(bool), -1, 1, 0),
    (lambda x: x.astype(jnp.uint8), -1, 256, 123),
])
def test_interior_value(function, lo, hi, witness):
    bound = natif(function)(interval(jnp.asarray(lo), jnp.asarray(hi)))
    assert bound.lower <= function(jnp.asarray(witness)) <= bound.upper


@pytest.mark.parametrize("access", [
    lambda t, i: t[i],
    lambda t, i: t[i[None]],
    lambda t, i: t.at[i].set(2.),
    lambda t, i: t.at[i].add(2.),
    lambda t, i: t.at[i].max(2.),
    lambda t, i: t.at[i].min(-2.),
])
def test_unresolved_address_refused(access):
    # Both endpoint reads give 0, but index 1 reads 1. Writes to it also
    # escape a pair of updates at indices 0 and 2.
    table = jnp.array([0., 1., 0.])
    with pytest.raises(NotImplementedError, match="index|indices"):
        natif(lambda x: access(table, x.astype(jnp.int32)))(interval(0., 2.))


def test_live_choice_with_uncertain_offset_widens():
    def read(scores, offset):
        return jnp.array([0., 1., 0.])[jnp.argmin(scores) + offset]

    scores = interval(jnp.array([0., 1.]), jnp.array([0., 2.]))
    result = natif(read)(scores, interval(jnp.int32(0), jnp.int32(2)))
    assert result.lower <= 1. <= result.upper


def test_in_range_integer_conversion_preserves_endpoints():
    x = interval(jnp.int32(-2), jnp.int32(7))
    result = natif(lambda i: i.astype(jnp.int8))(x)
    assert (result.lower, result.upper) == (-2, 7)
