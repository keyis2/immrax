"""Run from repo root with Python, JAX x64 and a local git revision."""
import argparse
import itertools
import time
import subprocess
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def load(revision):
    """Load just the public natif implementation, without unrelated root imports."""
    def source(name):
        return subprocess.check_output(
            ["git", "show", f"{revision}:immrax/inclusion/{name}.py"], text=True
        )

    def module(name, code=""):
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        exec(compile(code, name, "exec"), mod.__dict__)
        return mod

    module("immrax").__path__ = []
    module("immrax.inclusion").__path__ = []
    module("immrax.inclusion.interval", source("interval"))
    code = source("nif")
    if "from ._jaxpr" in code:
        module("immrax.inclusion._jaxpr", source("_jaxpr"))
    return module("immrax.inclusion.nif", code)


import examples as ex


def enumerate_box(lo, hi):
    ranges = [range(int(a), int(b) + 1) for a, b in zip(lo.flat, hi.flat)]
    return [jnp.array(xs, dtype=lo.dtype).reshape(lo.shape)
            for xs in itertools.product(*ranges)]


def check(nif, f, *boxes, corrected):
    boxes = [(np.array(a), np.array(b)) for a, b in boxes]
    inputs = itertools.product(*(enumerate_box(*b) for b in boxes))
    outputs = np.stack([np.asarray(f(*x)) for x in inputs])
    if f is ex.repeated:
        # One input. CPU picks one winner. Portable bounds must cover either.
        assert outputs.tolist() in ([[-1, 0]], [[2, 0]])
        outputs = np.array([[-1, 0], [2, 0]])
    args = [nif.interval(jnp.array(a), jnp.array(b)) for a, b in boxes]
    try:
        bound = nif.natif(f)(*args)
    except NotImplementedError as exc:
        if f is ex.multiply or (corrected and f is ex.reduction):
            print(f.__name__, "refused", len(outputs), str(exc))
            return 0, 0
        raise
    lo, hi = np.asarray(bound.lower), np.asarray(bound.upper)
    assert lo.shape == hi.shape == outputs.shape[1:]
    covered = ((lo <= outputs) & (outputs <= hi)).reshape(len(outputs), -1).all(1)
    missed = int((~covered).sum())

    def compact(a):
        return str(a.tolist()).replace(" ", "")

    print(f.__name__, f"{missed}/{len(outputs)}", compact(lo), compact(hi),
          "oracle", compact(outputs.min(0)), compact(outputs.max(0)))
    if corrected:
        assert not missed, (f.__name__, boxes)
        if f is ex.inactive:
            assert hi[1] == lo[1] == 0  # masked interior label
        if f is ex.cast_collision:
            assert lo[0] == 1 and hi[0] == 2
    return missed, len(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("revision", nargs="?", default="bad2e4b")
    parser.add_argument("--corrected", action="store_true")
    args = parser.parse_args()
    sha = subprocess.check_output(["git", "rev-parse", "--verify",
                                   args.revision + "^{commit}"], text=True).strip()
    print(sha, "corrected" if args.corrected else "original", jax.__version__,
          jax.default_backend())
    nif = load(sha)
    if args.corrected:
        from correction import rules
        nif.inclusion_registry.update(rules(nif))
    trace = jax.make_jaxpr(ex.place)(jnp.zeros(2, int), jnp.int64(0)).jaxpr
    assert any(e.primitive == jax.lax.convert_element_type_p
               and e.invars[0].aval.dtype == jnp.int64
               and e.outvars[0].aval.dtype == jnp.int32 for e in trace.eqns)
    assert trace.eqns[-1].primitive == jax.lax.scatter_p
    misses = total = failed = refused = 0
    for case in ex.cases + [(ex.multiply, ex.scores)]:
        count, size = check(nif, *case, corrected=args.corrected)
        misses += count
        total += size
        failed += count > 0
        refused += size == 0
    print(f"{misses}/{total} missed, {failed} failing boxes, {refused} refused, "
          f"{time.process_time():.3f} process CPU seconds")


if __name__ == "__main__":
    main()
