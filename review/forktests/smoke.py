#!/usr/bin/env python3
"""Exercise an installed robot wheel, failing on unexpected feature availability."""
import argparse
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import runpy
import sys
import sysconfig


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def check_install(source):
    package = Path(sysconfig.get_path("purelib")) / "immrax"
    spec = find_spec("immrax")
    check(spec and spec.origin and Path(spec.origin).resolve() == package / "__init__.py",
          f"Missing or shadowed wheel, expected {package}, got {spec}")
    # The three trees share a version string. Check actual contents before import.
    def files(root):
        return {p.relative_to(root) for p in root.rglob("*.py")
                if "_vendor" not in p.relative_to(root).parts}

    wanted = files(source)
    check(wanted and wanted == files(package), "Stale or incomplete wheel module set")
    for path in sorted(wanted):
        check((package / path).read_bytes() == (source / path).read_bytes(),
              f"Stale wheel file {path}")
    print("Installed", package, flush=True)
    return package


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    for name in ("examples", "linprog", "vendor"):
        parser.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    root = args.checkout.resolve()
    package = check_install(root / "immrax")

    import jax
    import jax.numpy as jnp
    import numpy as np
    import immrax as ir

    check(sys.version_info[:2] == (3, 12) and np.__version__ == "2.3.5"
          and jax.__version__ == "0.8.3" and jax.default_backend() == "cpu"
          and jax.config.x64_enabled and not jax.config.jax_disable_jit,
          "Expected robot versions, CPU, x64 and JIT")
    for path in package.rglob("*.py"):
        rel = path.relative_to(package)
        if rel.parts[0] in {"_vendor", "parametric", "neural.py"}:
            continue
        name = ".".join(("immrax", *rel.with_suffix("").parts)).removesuffix(".__init__")
        import_module(name)
    for name in ir.inclusion.__all__:
        check(getattr(ir, name) is getattr(ir.inclusion, name), f"Missing export {name}")
    for old in ("affine", "affine_source_plane_experimental", "aif",
                "interval_arithmetic", "paired_quadratic_selfmap"):
        check(find_spec("immrax.inclusion." + old) is None, f"Stale {old}")

    box = ir.icentpert(jnp.zeros(2), 1.)
    f = lambda x: x + 2.
    for transform in (ir.natif, ir.jacif, ir.mjacif):
        bounds = jax.jit(transform(f))(box)
        np.testing.assert_allclose(bounds.lower, [1., 1.])
        np.testing.assert_allclose(bounds.upper, [3., 3.])
    seed = ir.taylor.normalized_taylor_seed(box.lower, box.upper)
    result = ir.taylor.taylor_range(ir.tmif(f)(seed))
    np.testing.assert_allclose(result.lower, [1., 1.])
    np.testing.assert_allclose(result.upper, [3., 3.])
    p = ir.QuadraticPolynomial(seed.constant, seed.linear, seed.quadratic)
    pair = ir.pqif(f)(ir.PairedQuadratic(p, p))
    check(jnp.all(ir.pair_status(pair)["valid"]), "Invalid pair")
    np.testing.assert_allclose(ir.evaluate_pair(pair, jnp.zeros(2)), [[2., 2.]] * 2)
    check(ir.argmin_select(jnp.array([0., 0.]), jnp.array([4., 5.])) == 4., "Tie")
    example = runpy.run_path(str(root / "examples" / "compare.py"), run_name="__main__")
    check(jnp.isfinite(example["ret"].upper).all(), "Nonfinite example")

    for name in ("casadi", "control", "ipykernel", "ipympl"):
        check((find_spec(name) is not None) == args.examples, f"Unexpected {name} availability")
        if args.examples:
            import_module(name)
    if args.examples:
        import casadi
        import control
        x = casadi.MX.sym("x")
        check(float(casadi.Function("square", [x], [x*x])(3)) == 9., "CasADi")
        np.testing.assert_allclose(control.dcgain(control.tf([1], [1, 2])), .5)

    check("linrax" not in sys.modules, "Eager solver import")
    lp = ir.refinement.LinProgRefinement(jnp.eye(2))
    if args.linprog:
        refined = lp.get_refine_func()(box)
        np.testing.assert_allclose(refined.lower, box.lower)
        np.testing.assert_allclose(refined.upper, box.upper)
    else:
        try:
            lp.get_refine_func()
        except ModuleNotFoundError as exc:
            check(exc.name == "linrax", str(exc))
        else:
            sys.exit("Unexpected linrax installation")

    if args.vendor:
        import_module("immrax.neural")
        import_module("immrax.parametric")
        check(ir.jax_verify and ir.NeuralNetwork and ir.fastlin and ir.crown
              and ir.Parametope, "Incomplete vendor exports")
        ir.neural.to_jv_interval(box)
    else:
        check(not any(hasattr(ir, n) for n in ("jax_verify", "NeuralNetwork", "Parametope")),
              "Unexpected vendor exports")
        for name in ("immrax.neural", "immrax.parametric"):
            try:
                import_module(name)
            except ImportError as exc:
                check("jax_verify" in str(exc), str(exc))
            else:
                sys.exit(f"Unexpected {name} import")

    for name, module in tuple(sys.modules.items()):
        if name == "immrax" or name.startswith("immrax."):
            path = getattr(module, "__file__", None)
            if path:
                check(Path(path).resolve().is_relative_to(package), f"Shadowed {name} at {path}")
    print("PASS", args)


if __name__ == "__main__":
    main()
