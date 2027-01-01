"""Isolated replacements for the reviewed interpreters. No installation on import."""

import jax
import jax.numpy as jnp

from immrax.inclusion import Interval, PairedQuadratic, interval
from immrax.inclusion._jaxpr import repeated_calls
from immrax.inclusion.paired_quadratic import constant_pair
from immrax.inclusion.taylor import TaylorModel, constant_taylor_model


def trusted_calls(equations, evaluate, registry, defaults):
    """Take defaults once at library initialization, before user registrations."""
    if len(registry) != len(defaults) or any(
        registry.get(op) is not rule for op, rule in defaults.items()
    ):
        return {}  # use the interpreter's existing direct recursive dispatch
    return repeated_calls(equations, evaluate)


class _Peel(Exception):
    pass


def _metadata(state):
    return any(hasattr(x, "_discrete_enclosure") or hasattr(x, "_true_domain")
               for x in state)


def _join(column, tail, reverse):
    """Embed individual point outputs exactly, retaining the tail's time axis."""
    values = list(column)
    if tail is not None:
        values.append(tail)
    models = [v for v in values if isinstance(v, (TaylorModel, PairedQuadratic))]
    if models:
        like = models[0]
        lift = constant_pair if isinstance(like, PairedQuadratic) else constant_taylor_model
        if any(type(v) is not type(like) or v.source_size != like.source_size
               for v in models) or any(isinstance(v, Interval) for v in values):
            raise TypeError("incompatible scan output representations")
        values = [v if isinstance(v, type(like)) else lift(v, like.source_size)
                  for v in values]
    elif any(isinstance(v, Interval) for v in values):
        values = list(map(interval, values))
    if tail is not None:
        tail = values.pop()
    if reverse:
        values.reverse()
    head = jax.tree.map(lambda *xs: jnp.stack(xs), *values)
    if tail is None:
        return head
    parts = (tail, head) if reverse else (head, tail)
    return jax.tree.map(lambda a, b: jnp.concatenate((a, b)), *parts)


def scan(evaluate, *args, jaxpr, length, reverse, num_consts, num_carry, **_):
    split = num_consts + num_carry
    consts, carry, xs = args[:num_consts], args[num_consts:split], args[split:]

    def body(state, row):
        out = evaluate(jaxpr.jaxpr, jaxpr.consts, *consts, *state, *row)
        return tuple(out[:num_carry]), tuple(out[num_carry:])

    def stable(state, row):
        new, ys = body(state, row)
        if _metadata(new) or jax.tree.structure(new) != jax.tree.structure(state):
            raise _Peel
        return new, ys

    if not length:
        _, empty = jax.lax.scan(lambda _, row: ((), body(carry, row)[1]),
                                (), xs, length=0)
        return [*carry, *empty]

    prefix = []
    tail = None
    for i in range(length):
        n = length - i
        if not _metadata(carry):
            rest = xs if not i else jax.tree.map(
                lambda x: x[:n] if reverse else x[i:], xs)
            try:
                carry, tail = jax.lax.scan(stable, carry, rest, length=n, reverse=reverse)
                break
            except _Peel:
                pass
        k = n - 1 if reverse else i
        carry, row = body(carry, jax.tree.map(lambda x: x[k], xs))
        prefix.append(row)

    if not prefix:
        return [*carry, *tail]
    return [*carry, *(_join(col, None if tail is None else tail[k], reverse)
                      for k, col in enumerate(zip(*prefix, strict=True)))]
