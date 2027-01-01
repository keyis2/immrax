"""Worst component width divided by exact width on a one-source box."""

import math

import jax
import jax.numpy as jnp

from benchmarks.mujodico import bounds, natif, pqif, tmif


def inverse(x):
    """Explicit inverse of [[1,t],[t,1]]."""
    t = x[0]
    d = 1 / (1 - t**2)
    return jnp.stack((d, -t*d, -t*d, d)).reshape(2, 2)


def compare(a, b):
    # Zero gives the interior extremum for trig, abs, squares and
    # diagonal inverse entries. All other extrema are at endpoints.
    near = 0. if a <= 0 <= b else min(abs(a), abs(b))
    far = max(abs(a), abs(b))
    square = far**2 - near**2
    diagonal = square / ((1 - near**2) * (1 - far**2))
    off = b / (1 - b*b) - a / (1 - a*a)
    trig = math.cos(near) - math.cos(far)
    level = 0. if near == 0 else (a + b)/2
    cases = [
        ("sin", lambda x: jnp.sin(x + jnp.pi/2), trig),
        ("cos", jnp.cos, trig),
        ("abs", jnp.abs, far - near),
        ("clip", lambda x: jnp.clip(x, level-.002, level+.002), .004),
        ("division", lambda x: 1/(2+x), 1/(2+a) - 1/(2+b)),
        ("square", lambda x: x**2, square),
        ("product", lambda x: x*x, square),
        ("inverse", inverse, jnp.array([[diagonal, off], [off, diagonal]])),
    ]
    for name, f, exact in cases:
        ratios = []
        samples = jax.vmap(f)(jnp.linspace(a, b, 201)[:, None])
        for t in (natif, tmif, pqif):
            result = bounds(f, t)(jnp.array([a]), jnp.array([b]))
            assert jnp.all(result.lower <= samples + 1e-13)
            assert jnp.all(result.upper >= samples - 1e-13)
            ratios.append(f"{float(jnp.max(result.width/exact)):.5f}")
        print(a, b, name, *ratios, sep=",")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    print("lower,upper,operation,natif,tmif,pqif")
    for lo, hi in [(-.005, .015), (-.01, .01), (.1, .12)]:
        compare(lo, hi)
