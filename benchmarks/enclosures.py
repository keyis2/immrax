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


def compare():
    # Zero gives the interior extremum for trig, abs, squares and
    # diagonal inverse entries. All other extrema are at endpoints.
    a, b = -0.005, 0.015
    square = b*b
    diagonal = square / (1 - square)
    off = b / (1 - square) - a / (1 - a*a)
    trig = 1 - math.cos(b)
    cases = [
        ("sin", lambda x: jnp.sin(x + jnp.pi/2), trig),
        ("cos", jnp.cos, trig),
        ("abs", jnp.abs, b),
        ("clip", lambda x: jnp.clip(x, -.002, .002), .004),
        ("division", lambda x: 1/(2+x), 1/(2+a) - 1/(2+b)),
        ("square", lambda x: x**2, square),
        ("product", lambda x: x*x, square),
        ("inverse", inverse, jnp.array([[diagonal, off], [off, diagonal]])),
    ]
    print("operation,natif,tmif,pqif")
    for name, f, exact in cases:
        ratios = []
        for t in (natif, tmif, pqif):
            result = bounds(f, t)(jnp.array([a]), jnp.array([b]))
            samples = jax.vmap(f)(jnp.linspace(a, b, 201)[:, None])
            assert jnp.all(result.lower <= samples + 1e-13)
            assert jnp.all(result.upper >= samples - 1e-13)
            ratios.append(f"{float(jnp.max(result.width/exact)):.5f}")
        print(name, *ratios, sep=",")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    compare()
