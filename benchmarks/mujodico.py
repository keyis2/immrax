"""Run with python -m benchmarks.mujodico [case or interpreter ...]."""

import sys
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
from jax import lax
from jax.extend.core import ClosedJaxpr, Jaxpr

from immrax.inclusion import Interval, PairedQuadratic, QuadraticPolynomial, natif, pqif, tmif
from immrax.inclusion.paired_quadratic import pair_range
from immrax.inclusion.taylor import normalized_taylor_seed, taylor_range


def chain(q):
    """Seven unit rods of unit mass. Stack tips and M = sum(J'J + I w'w)."""
    idx = jnp.arange(7)
    prefix = (idx[:, None] >= idx).astype(q.dtype)
    centers = prefix - 0.5 * jnp.eye(7)
    angle = prefix @ q
    c, s = jnp.cos(angle), jnp.sin(angle)
    tips = prefix @ jnp.stack((c, s), axis=1)
    jx = centers @ (-s[:, None] * prefix)
    jy = centers @ (c[:, None] * prefix)
    mass = jx.T @ jx + jy.T @ jy + (prefix.T @ prefix) / 12
    return jnp.concatenate((tips, mass), axis=1)


def blocks(x):
    return 3 + x[0], 0.25 + x[1], 4 + x[2] + jnp.arange(6) / 10


def solve(x):
    """12 x 12 SPD system with six coupled pairs of coordinates."""
    a, b, d = blocks(x)
    eye = jnp.eye(6)
    matrix = jnp.block([[a * eye, b * eye], [b * eye, d * eye]])
    factor = lax.linalg.cholesky(matrix)
    y = lax.linalg.triangular_solve(factor, jnp.ones((12, 1)), left_side=True, lower=True)
    return lax.linalg.triangular_solve(
        factor, y, left_side=True, lower=True, transpose_a=True
    ).ravel()


def block_solve(x):
    """Same Cholesky and substitutions in primitives supported by both models."""
    a, b, d = blocks(x)
    l11 = jnp.sqrt(a)
    l21 = b / l11
    l22 = jnp.sqrt(d - l21 * l21)
    y1 = 1 / l11
    y2 = (1 - l21 * y1) / l22
    z2 = y2 / l22
    return jnp.concatenate(((y1 - l21 * z2) / l11, z2))


def cone(x):
    """Projection onto the unit friction cone, away from the normal axis."""
    r = jnp.sqrt(x[1:] @ x[1:])
    h = (r + x[0]) * 0.5
    edge = jnp.concatenate((h[None], x[1:] * (h / r)))
    return jnp.where(r <= x[0], x, jnp.where(r <= -x[0], 0., edge))


@jax.jit
def rotate(product, a):
    c, s = jnp.cos(a), jnp.sin(a)
    return product @ jnp.stack((jnp.stack((c, -s)), jnp.stack((s, c))))


def rotations(q):
    product = jnp.eye(2)
    for a in q:
        product = rotate(product, a)
    return product


def step(state, force):
    return 0.98 * state + force, None


def scan(x):
    return lax.scan(step, x, jnp.arange(30.)[:, None] / 100)[0]


def expanded_scan(x):
    for force in jnp.arange(30.)[:, None] / 100:
        x, _ = step(x, force)
    return x


CASES = {
    chain: [0.1] * 7, solve: [0.2, 0.1, 0.3], cone: [0.5, 0.4, 0.3],
    rotations: [0.1, 0.2, -0.1, 0.3], scan: [1., 0.],
}


def bounds(f, transform):
    if transform is natif:
        included = natif(f)
        return lambda lo, hi: included(Interval(lo, hi))
    included = transform(f)

    def run(lo, hi):
        seed = normalized_taylor_seed(lo, hi)
        if transform is tmif:
            return taylor_range(included(seed))
        p = QuadraticPolynomial(seed.constant, seed.linear, seed.quadratic)
        out = included(PairedQuadratic(p, p))
        return pair_range(out)
    return run


def equations(obj):
    """Count nested equations per call site, once per scan body."""
    if isinstance(obj, ClosedJaxpr):
        return equations(obj.jaxpr)
    if isinstance(obj, Jaxpr):
        return len(obj.eqns) + sum(equations(e.params) for e in obj.eqns)
    if isinstance(obj, dict):
        return sum(map(equations, obj.values()))
    if isinstance(obj, (tuple, list)):
        return sum(map(equations, obj))
    return 0


def measure(f, transform, center):
    implementation = f
    if transform is not natif:
        implementation = {solve: block_solve, scan: expanded_scan}.get(f, f)
    x = jnp.array(center)
    args = jax.block_until_ready((x - 0.001, x + 0.001))
    jax.clear_caches()
    fn = jax.jit(bounds(implementation, transform))
    start = perf_counter()
    traced = fn.trace(*args)
    middle = perf_counter()
    compiled = traced.lower().compile()
    end = perf_counter()
    result = jax.block_until_ready(compiled(*args))
    warm = []
    for _ in range(15):
        tick = perf_counter()
        jax.block_until_ready(compiled(*args))
        warm.append(perf_counter() - tick)
    for point in (x, *args):
        value = f(point)
        assert jnp.all((result.lower <= value + 1e-10) & (value <= result.upper + 1e-10))
    return (f"{middle-start:.5f},{end-middle:.5f},{equations(traced.jaxpr)},"
            f"{median(warm):.8f},{float(jnp.max(result.width)):.12g}")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    print("case,transform,trace_s,compile_s,eqns,warm_s,max_width", flush=True)
    for f, center in CASES.items():
        for t in (natif, tmif, pqif):
            if sys.argv[1:] and not {f.__name__, t.__name__}.intersection(sys.argv[1:]):
                continue
            print(f.__name__, t.__name__, measure(f, t, center), sep=",", flush=True)
