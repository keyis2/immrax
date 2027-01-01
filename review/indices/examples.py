"""Small public JAX programs and closed, inclusive integer boxes."""
import jax.numpy as jnp


def wrap(s, k):
    return (jnp.argmin(s) + k).astype(jnp.int8)


def place(s, k):
    return jnp.zeros(4).at[jnp.argmin(s) + k].set(1., mode="drop")


def point_wrap(s):
    return (jnp.argmax(s) + 126).astype(jnp.int8)


def point_place(s):
    return jnp.zeros(3).at[jnp.argmin(s)].set(1.)


def cast_collision(s):
    i = jnp.argmin(s)
    address = jnp.where(i < 1, 0, 256).astype(jnp.int8)
    return jnp.zeros(2, int).at[address].set(i + 1)


def select_wrap(s, k):
    i = jnp.argmin(s)
    v = jnp.where(i < 1, k, jnp.where(i < 2, -128, 383))
    return jnp.where(i < 1, v.astype(jnp.int8), jnp.int8(0))


def read(s, k):
    return jnp.arange(3)[(jnp.argmin(s) + k).astype(jnp.int32)]


def table(s, t):
    return t[jnp.argmax(s, axis=1)].astype(jnp.int8)


def rows(s):
    return jnp.zeros(2).at[jnp.argmin(s, axis=1)].set(1.)


def bare(k):
    return k.astype(jnp.uint8)


def bool_cast(k):
    return k.astype(bool)


def offset_overflow(s, k):
    return jnp.argmin(s).astype(jnp.int8) + k


scores = ([0, 0], [1, 1])
three = ([0, 0, 0], [1, 1, 1])
fixed_rows = ([[0, 1], [1, 0]], [[0, 1], [1, 0]])
cases = [
    (wrap, scores, (127, 129)),
    (place, scores, (0, 2)),
    (place, scores, (2**32 - 1, 2**32 + 1)),
    (point_wrap, three),
    (point_place, three),
    (cast_collision, scores),
    (select_wrap, three, (127, 128)),
    (read, scores, (0, 1)),
    (table, ([[0, 0]], [[1, 1]]), ([127, 0], [128, 0])),
    (rows, fixed_rows),
    (bare, (255, 257)),
    (bool_cast, (-1, 1)),
    (offset_overflow, ([1, 0], [1, 0]), (jnp.int8(126), jnp.int8(127))),
]


def multiply(s):
    return jnp.ones(2).at[jnp.argmin(s)].multiply(2.)


def hidden(s, k):
    u = (jnp.argmin(s) + k).astype(jnp.uint8)
    return jnp.zeros(3).at[u].set(1., mode="drop")


def inactive(s):
    i = jnp.argmin(s)
    return jnp.zeros(3, int).at[i].set(i + 1)


def no_source(k):
    return jnp.zeros(3).at[k].set(-1.)


def two_sources(s, t):
    return jnp.zeros(3).at[jnp.argmin(s) + jnp.argmax(t)].set(1.)


def unrelated(s, t):
    i, j = jnp.argmin(s), jnp.argmax(t)
    return (jnp.array([3, 4]) + j).at[i].set(j + 1)


def predicate(s):
    i = (jnp.argmax(s) < 1).astype(jnp.int64)
    return jnp.zeros(2).at[i].set(1.)


def diagonal(s):
    i = jnp.argmin(s)
    return jnp.zeros((2, 2)).at[i, i].set(1.)


def repeated(indices):
    return jnp.zeros(2, int).at[indices].set(jnp.array([-1, 2]))


def gather_rows(s):
    return jnp.array([[0, 1], [2, 3]])[jnp.argmin(s, axis=1)]


def cross(s):
    i = jnp.argmin(s, axis=1)
    return i[:, None] + i[None, :]


def gathered_index(s, k):
    return jnp.arange(3)[jnp.argmin(s, axis=1) + k]


def scatter_index(s, v):
    i = jnp.argmin(s)
    idx = jnp.zeros(2, int).at[i].set(v)
    return jnp.zeros(3).at[idx].set(1.)


def reduction(k):
    return jnp.zeros(3).at[k].add(1.)


cases += [
    (hidden, scores, (0, 256)),
    (inactive, ([0, 2, 0], [1, 2, 1])),
    (no_source, (0, 2)),
    (two_sources, scores, scores),
    (unrelated, scores, scores),
    (predicate, scores),
    (diagonal, scores),
    (rows, ([[0, 1], [0, 0]], [[0, 1], [1, 1]])),
    (repeated, ([0, 0], [0, 0])),
    (gather_rows, fixed_rows),
    (cross, fixed_rows),
    (gathered_index, ([[0, 0]], [[1, 1]]), (0, 1)),
    (scatter_index, scores, (1, 2)),
    (reduction, (0, 2)),
]
