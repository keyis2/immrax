"""Print registry inventory and small counterexamples, without accepting NaN as a bound."""

from fractions import Fraction

import jax
import jax.numpy as jnp

from immrax.inclusion import Interval, natif, nif, pair_status, taylor
from immrax.inclusion.paired_quadratic import constant_pair, pair_range, pair_reciprocal
from immrax.inclusion.paired_quadratic_transform import pair_primitive_rules


def audit():
    for name, rules in (("natural", nif.inclusion_registry),
                        ("Taylor", taylor.taylor_inclusion_registry),
                        ("paired", pair_primitive_rules)):
        print(name, len(rules), *sorted(p.name for p in rules))

    def show(name, box):
        print(name, box.lower, box.upper)

    for label, f, lo, hi in [
        ("zero / crossing", lambda x: 0. / x, -1., 1.),
        ("unbounded times zero", lambda x: x * 0., 0., jnp.inf),
        ("NaN comparison", lambda x: x > 0., jnp.nan, 1.),
        ("integer and", lambda x: x & 2, 2, 2),
        ("tan point", jnp.tan, jnp.pi, jnp.pi),
    ]:
        show(label, natif(f)(Interval(jnp.array(lo), jnp.array(hi))))
    print("point tan", jnp.tan(jnp.pi))

    scores = jnp.array([[0., 1.], [1., 0.]])
    def scatter(s):
        return jnp.zeros(2).at[jnp.argmin(s, axis=1)].set(1.)
    show("two winners", natif(scatter)(Interval(scores, scores)))
    print("point scatter", scatter(scores))

    one = jnp.array(1.)
    out = natif(lambda x: x + 2.**-53)(Interval(one, one))
    print("exact sum minus upper", 1 + Fraction(1, 2**53) - Fraction(float(out.upper)))

    for value in (0., 1e308, jnp.inf, jnp.nan):
        endpoint = jnp.array([value])
        show("Taylor point", taylor.taylor_range(taylor.normalized_taylor_seed(endpoint, endpoint)))

    result = pair_reciprocal(constant_pair(1e200, 1))
    show("paired reciprocal", pair_range(result))
    print(pair_status(result))
    try:
        natif(jnp.linalg.inv)(Interval(one.reshape(1, 1), one.reshape(1, 1)))
    except NotImplementedError as error:
        print(error)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    audit()
