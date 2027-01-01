"""Run from repo root with Python, JAX x64 and a local git revision."""
import itertools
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


from examples import cases, multiply, place


def enumerate_box(lo, hi):
    ranges = [range(int(a), int(b) + 1) for a, b in zip(lo.flat, hi.flat)]
    return [jnp.array(xs, dtype=lo.dtype).reshape(lo.shape)
            for xs in itertools.product(*ranges)]


def check(nif, f, *boxes):
    boxes = [(np.array(a), np.array(b)) for a, b in boxes]
    inputs = itertools.product(*(enumerate_box(*b) for b in boxes))
    outputs = np.stack([np.asarray(f(*x)) for x in inputs])
    bound = nif.natif(f)(*(nif.interval(jnp.array(a), jnp.array(b)) for a, b in boxes))
    lo, hi = np.asarray(bound.lower), np.asarray(bound.upper)
    missed = np.count_nonzero(~((lo <= outputs) & (outputs <= hi)).reshape(len(outputs), -1).all(1))
    print(f.__name__, f"{missed}/{len(outputs)} missed", lo, hi,
          "oracle", outputs.min(0), outputs.max(0))
    return missed


if __name__ == "__main__":
    implementation = load(sys.argv[1] if len(sys.argv) > 1 else "bad2e4b")
    corrected = "--corrected" in sys.argv
    if corrected:
        from correction import rules
        implementation.inclusion_registry.update(rules(implementation))
    trace = jax.make_jaxpr(place)(jnp.zeros(2, int), jnp.int64(0)).jaxpr
    assert any(e.primitive == jax.lax.convert_element_type_p
               and e.invars[0].aval.dtype == jnp.int64
               and e.outvars[0].aval.dtype == jnp.int32 for e in trace.eqns)
    assert trace.eqns[-1].primitive == jax.lax.scatter_p
    try:
        check(implementation, multiply, ([0, 0], [1, 1]))
    except NotImplementedError as exc:
        print("unsupported", exc)
    for case in cases:
        missed = check(implementation, *case)
        if corrected:
            assert missed == 0, case
