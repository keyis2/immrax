"""CPU comparison. Run from the checkout being measured, with PYTHONPATH=."""

import csv
import sys
from statistics import median
from time import perf_counter_ns, time_ns

import equinox
import jax
import jaxlib
import jax.numpy as jnp
from jax import lax
from jax.extend.core import ClosedJaxpr, Jaxpr, primitives

from immrax.inclusion import Interval, PairedQuadratic, QuadraticPolynomial, natif, pqif, tmif
from immrax.inclusion.paired_quadratic import pair_range
from immrax.inclusion.taylor import normalized_taylor_seed, taylor_range


def scan(x):
    return lax.scan(lambda c, z: (0.98 * c + z, None), x, jnp.arange(30.)[:, None] / 100)[0]


def expanded(x):
    for z in jnp.arange(30.)[:, None] / 100:
        x = 0.98 * x + z
    return x


@jax.jit
def update(x):
    return 0.98 * x + 0.03125


def repeated(x):
    for _ in range(30):
        x = update(x)
    return x


def bounds(function, transform):
    included = transform(function)

    def run(lo, hi):
        if transform is natif:
            return included(Interval(lo, hi))
        model = normalized_taylor_seed(lo, hi)
        if transform is tmif:
            return taylor_range(included(model))
        p = QuadraticPolynomial(model.constant, model.linear, model.quadratic)
        pair = included(PairedQuadratic(p, p))
        return pair_range(pair), pair.valid

    return run


def equations(obj, seen=None):
    if isinstance(obj, ClosedJaxpr):
        return equations(obj.jaxpr, seen)
    if isinstance(obj, Jaxpr):
        if seen is not None:
            if obj in seen:
                return 0
            seen.add(obj)
        return len(obj.eqns) + sum(equations(e.params, seen) for e in obj.eqns)
    if isinstance(obj, dict):
        obj = tuple(obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(equations(x, seen) for x in obj)
    return 0


def measure(version, case, transform, x):
    impl = expanded if version == "base" and case is scan and transform is not natif else case
    args = jax.block_until_ready((x - 0.001, x + 0.001))
    jax.clear_caches()
    fn = jax.jit(bounds(impl, transform))
    start = time_ns()
    t0 = perf_counter_ns()
    trace = fn.trace(*args)
    t1 = perf_counter_ns()
    compiled = trace.lower().compile()
    t2 = perf_counter_ns()
    outputs = jax.block_until_ready(compiled(*args))
    times = []
    for _ in range(15):
        tick = perf_counter_ns()
        jax.block_until_ready(compiled(*args))
        times.append(perf_counter_ns() - tick)
    end = time_ns()
    if transform is pqif:
        outputs, valid = outputs
        assert jnp.all(valid)
    lo, hi = outputs.lower, outputs.upper
    assert jnp.all(jnp.isfinite(lo) & jnp.isfinite(hi) & (lo <= hi))
    for point in (x, *args):
        value = case(point)
        assert jnp.all((lo <= value + 1e-10) & (value <= hi + 1e-10))
    return (start, end, t1-t0, t2-t1, equations(trace.jaxpr), equations(trace.jaxpr, set()),
            median(times), *map(float, lo), *map(float, hi), float(jnp.max(hi-lo)))


def main(version, output):
    assert version in ("base", "patched")
    jax.config.update("jax_enable_x64", True)
    assert jax.default_backend() == "cpu"
    print("jax, jaxlib, equinox", jax.__version__, jaxlib.__version__, equinox.__version__)
    x = jnp.array([1., 0.])
    sites = jax.make_jaxpr(repeated)(x).jaxpr.eqns
    assert len(sites) == 30 and all(e.primitive is primitives.jit_p for e in sites)
    assert len({e.params["jaxpr"] for e in sites}) == 1
    with open(output, "w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("version", "epoch", "case", "transform", "start_unix_ns", "end_unix_ns",
                         "trace_ns", "lower_compile_ns", "eqns", "unique_eqns", "warm_ns",
                         "lo0", "lo1", "hi0", "hi1", "max_width"))
        for epoch in range(1, 4):
            for case in (scan, repeated):
                for transform in (natif, tmif, pqif):
                    result = measure(version, case, transform, x)
                    writer.writerow((version, epoch, case.__name__, transform.__name__, *result))
                    stream.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
