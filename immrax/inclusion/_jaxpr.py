"""Control flow shared by the inclusion interpreters."""

from collections import Counter
from functools import partial

import jax
from jax.extend.core import Literal, primitives
import jax.numpy as jnp

from .interval import Interval, interval


class _PeelStep(Exception):
    """A point carry has become abstract or carries non-pytree metadata."""


def scan(evaluate, *args, jaxpr, length, reverse, num_consts, num_carry, **_):
    """Trace the recurrence once after the carry structure stabilizes.

    Constants passed by scan precede the carry and are distinct from the
    closed jaxpr's literals. A point initial state (e.g. a zero matrix) can
    become an interval after the first substitution. Execute such steps
    directly, preserving the exact sequence of operations. Keep discrete
    choices and predicate metadata outside pytree flattening as well.
    """
    consts = args[:num_consts]
    carry = args[num_consts:num_consts + num_carry]
    xs = args[num_consts + num_carry:]

    def body(state, values):
        result = evaluate(jaxpr.jaxpr, jaxpr.consts, *consts, *state, *values)
        return tuple(result[:num_carry]), tuple(result[num_carry:])

    def metadata(state):
        return any(hasattr(x, "_discrete_enclosure") or hasattr(x, "_true_domain")
                   for x in state)

    def stable(state, values):
        new, outputs = body(state, values)
        if metadata(new) or jax.tree.structure(new) != jax.tree.structure(state):
            raise _PeelStep
        return new, outputs

    prefix = []
    for i in range(length + 1):
        remaining = length - i
        try:
            if remaining and metadata(carry):
                raise _PeelStep
            tail = xs if not i else jax.tree.map(
                lambda x: x[:remaining] if reverse else x[i:], xs)
            final, ys = jax.lax.scan(stable, carry, tail, length=remaining, reverse=reverse)
            break
        except _PeelStep:
            if not remaining:
                if not length:
                    # No transition takes place. Only infer empty output shapes.
                    def empty(state, values):
                        return state, body(state, values)[1]
                    final, ys = jax.lax.scan(empty, carry, xs, length=0)
                else:
                    final, ys = carry, None
                break
            step = remaining - 1 if reverse else i
            carry, values = body(carry, jax.tree.map(lambda x: x[step], xs))
            prefix.append(values)

    if not prefix:
        return [*final, *ys]

    def join(values, tail):
        parts = list(reversed(values)) if reverse else list(values)
        if any(isinstance(x, Interval) for x in (*parts, tail)):
            parts = list(map(interval, parts))
            if tail is not None:
                tail = interval(tail)
        head = jax.tree.map(lambda *vs: jnp.stack(vs), *parts)
        if tail is None:
            return head
        order = (tail, head) if reverse else (head, tail)
        return jax.tree.map(lambda a, b: jnp.concatenate((a, b)), *order)

    return [*final, *(join(v, None if ys is None else ys[k])
                     for k, v in enumerate(zip(*prefix)))]


def live_equations(jaxpr):
    """Backward slice including effects, in original execution order."""
    live = {v for v in jaxpr.outvars if not isinstance(v, Literal)}
    kept = []
    for eqn in reversed(jaxpr.eqns):
        if eqn.effects or any(v in live for v in eqn.outvars):
            kept.append(eqn)
            live.update(v for v in eqn.invars if not isinstance(v, Literal))
    kept.reverse()
    return kept


def repeated_calls(equations, evaluate):
    """Stage repeated pure bodies locally, never cache values or registries.

    JAX specializes each body by input pytree, shape and dtype. Restrict
    reuse to this interpretation so registry overrides remain local.
    """
    counts = Counter(e.params["jaxpr"] for e in equations
                     if e.primitive is primitives.jit_p and not e.effects)
    return {body: jax.jit(partial(evaluate, body.jaxpr, body.consts))
            for body, count in counts.items() if count > 1}
