# Reachability from the robot programs

`git diff --numstat origin/main e8b387f00811` gives +14717 / −167.
Library rows below are relative to `immrax/inclusion` with .py omitted.
Tests use the stem after `tests/test_`. Coverage here means relevant test
files from source inspection, not measured branch coverage. Roots include
methods on the requested types, all registry assignments (including decorators),
nested jaxprs, optional reductions and public imports inherited from main.

| File | + / − | Reached and relevant tests |
|---|---:|---|
| .gitignore |1/0| no |
| .gitmodules |2/1| no |
| immrax/_vendor/jax_verify |1/1| no, optional neural features |
| docs/source/modules/inclusion.rst |28/0| no, affine only |
| pyproject.toml |9/3| JAX jit primitive and compatible Equinox, import prerequisite |
| __init__ |190/38| subset of exports, all import tests |
| affine |1617/0| no, affine_bound_operations, affine_inclusion |
| affine_source_plane_experimental |30/0| no, affine_source_plane_experimental |
| aif |2575/0| no, affine_inclusion, affine_composition_custom_if, aif_multiplication_experimental |
| custom_if |101/37| interval dispatch, parameters and JVP, affine_composition_custom_if, polynomial, argmin_selection |
| interval |46/0| base class yes, extra convenience methods unused, affine_bound_operations |
| interval_arithmetic |199/0| no, no dedicated tests |
| nif |1018/87| all final registrations, inclusion, argmin_selection, polynomial, cubic_spline. No targeted loop or solve tests |
| paired_quadratic |627/0| endpoints, validity and arithmetic, paired_quadratic. Normalized seed only a fixture |
| paired_quadratic_selfmap |143/0| no, paired_quadratic_selfmap |
| paired_quadratic_transform |459/0| pqif and local extensions, paired_quadratic |
| quadratic_polynomial |590/0| ranges, products and reductions, paired_quadratic. Seed only a fixture |
| selection |316/0| argmin_select registers both natural and Taylor rules, argmin_selection |
| taylor |2153/0| seed, rules, composition and range, taylor_model_experimental, taylor_abs, taylor_integer_pow_negative_two, argmin_selection. Source manipulation, affine export and endpoint products unused |

| Test stem | + | Disposition |
|---|---:|---|
| affine_bound_operations |425| remove |
| affine_composition_custom_if |261| keep natural case |
| affine_inclusion |483| remove |
| affine_source_plane_experimental |46| remove |
| aif_multiplication_experimental |152| remove |
| argmin_selection |166| keep non-affine |
| inclusion |60| keep argmin/max |
| paired_quadratic |1076| keep core |
| paired_quadratic_selfmap |153| remove |
| taylor_abs |217| keep |
| taylor_endpoint_product |468| remove |
| taylor_integer_pow_negative_two |272| keep |
| taylor_model_experimental |833| keep core |

## Public files still changed

`git diff --name-only --diff-filter=M origin/main` lists six files.

* `immrax/inclusion/__init__.py` imports the two model transforms, requested
  types and diagnostics, and loads the registered candidate-selection atom.
* `immrax/inclusion/custom_if.py` carries static parameters through point,
  batching, shape and inclusion dispatch, and supports custom JVP with
  materialized zero tangents. The removed affine dispatcher owned defaif.
* `immrax/inclusion/nif.py` supplies JAX 0.8 jit dispatch, closed constants,
  control flow, predicates, arg-extrema metadata, indexing, scalar functions,
  uncontracted dots and the factorization/solve rules. Also removes obsolete
  registrations and corrects enclosure failures listed in the audit.
* `immrax/refinement/factories.py` delays the LP import so that importing
  immrax for inclusion does not require an incompatible solver.
* `pyproject.toml` retains the branch's JAX 0.8 / Equinox 0.13 generation
  (jit primitive and tracing interfaces) including the matching CUDA extra.
  The published linrax release requires JAX 0.6. The incompatible legacy
  extras are removed. LP refinement still requires a compatible installation.
* `tests/test_inclusion.py` exercises disconnected winners, ties, batched
  argmin and the surviving custom interval dispatcher.

Before and after, AST comparison found the same arguments and defaults for
all 41 requested functions and constructors. Dynamic registry comparison
on JAX 0.8.3 found 68 → 68 natural, 45 → 46 Taylor and 40 → 40 paired rules,
no missing keys. Taylor adds scan. Paired handles scan alongside nested jit.
The private application and its own registrations were unavailable.

## Measurement notes

Run `python -m benchmarks.mujodico` at the cleaned revision. For the original
run use the benchmark from 402e6c9 alongside the library at e8b387f00811.
These are the exact commands to reproduce that combination in a fresh directory
from the repository root, without switching branches.

```sh
mkdir -p .git/benchmark-original/benchmarks
git archive e8b387f00811 immrax | tar -x -C .git/benchmark-original
git show 402e6c9:benchmarks/mujodico.py > .git/benchmark-original/benchmarks/mujodico.py
(cd .git/benchmark-original && python -m benchmarks.mujodico)
python -m benchmarks.mujodico
```

CPU FP64, Python 3.12, JAX and jaxlib 0.8.3, Equinox 0.13.8, radius 0.001.
Each row clears JAX caches, times trace and lowering plus compilation separately,
then takes the median of 15 synchronized calls after warmup. Counts include
nested equations per call site and count a scan body once. Each transform
returns interval bounds. Width is the largest component span. Center and both
diagonal corners are checked against the point function with tolerance 1e−10.
These samples do not prove enclosure. The benchmark uses a planar seven-link
chain, six coupled blocks in one 12×12 SPD system, a friction cone straddling
contact, four planar rotations and 30 forced decay steps.

[Intermediate runs](../benchmarks/changes.csv) include exploratory measurements
under varying load. Read them by commit and workload. The final two complete
sets in that file are the first baseline and the first optimized pass.
The main report uses separate consecutive runs without simultaneous tests.

| Change and example | Trace s | Compile s | Equations |
|---|---:|---:|---:|
| 31c9d27 stage scans, natural solve | .516 → .210 | 3.081 → .541 | 3627 → 659 |
| 0bd854f scale point factors and reuse ranges, Taylor chain | .252 → .375 | 1.266 → 1.090 | 2449 → 1081 |
| 9c08b0f share range kernels and static masks, paired chain | .516 → .447 | 2.154 → 2.116 | 3954 → 3554 |
| 03646dd vectorize extrema, natural rotations | .431 → .062 | .576 → .184 | 1214 → 454 |
| bad2e4b reuse nested jit traces, paired rotations | 1.771 → .469 | 3.398 → 2.633 | 9720 → 9724 |

Each comparison uses the latest preceding measurement with the same input.
They are incremental observations, not additive estimates. The Taylor chain
initially traced more slowly. Reusing nested traces adds call equations.
Even the original paired solve compiled in 15.42 s in one pass and 27.05 s
in another. Use several runs before setting time budgets.

## Test timing

Two independent pytest processes run the complete suite once, including
the last arcsine case. No distributed test plugin is required. Allow for JAX
cache teardown when measuring wall time.

```sh
time (
  python -m pytest -q --disable-warnings tests/test_paired_quadratic.py &
  pair=$!
  python -m pytest -q --disable-warnings --ignore=tests/test_paired_quadratic.py
  rest=$?
  wait "$pair" && test "$rest" -eq 0
)
```

The first cleanup run took 369.34 s with concurrent benchmarks and exposed
nine failures, including FP64 scatter and mixed-precision fixtures. The
standalone rerun with `python -m pytest -q --tb=short --durations=10 --disable-warnings`
reported 287 passed, one skipped in 291.40 s before the final arcsine test.
The archived E1 Taylor abs data were unavailable in both runs.
