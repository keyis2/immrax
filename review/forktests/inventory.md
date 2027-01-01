# Public fork inventory

Measured with pytest 9.2.0 `--collect-only -q tests`, Python 3.12.14,
NumPy 2.3.5, CPU, JIT on and JAX_ENABLE_X64=1 before Python starts.
Columns are upstream af791914a69d (U, JAX 0.6.2), e8b387f (B, 0.8.3)
and 7da1072 (R, 0.8.3). Each had a separate non-editable installation
and its own tests directory next to a link to the installed package.
Counts include parametrization and the conditional archive test. B counts
require the isolated import workaround below.

| tests/test_ stem | U | B | R | Entry points and scope |
|---|---:|---:|---:|---|
| cubic_spline |9|9|9| inclusion.cubic_spline.create_cubic_spline_coeffs and make_spline_eval_fn, polynomial, natif, JIT and both Jacobian directions |
| polynomial |45|45|45| inclusion.polynomial.polynomial, icentpert, natif, custom rule, derivatives, vector and scalar JIT |
| inclusion |13|18|19| Interval, natif, jacif, mjacif, linear map, argmin/max candidate indexing and ties, custom_if.defif |
| system_continuous |27|27|27| System.compute_trajectory via Diffrax, raw and convenience trajectories, feedback and ragged vmap |
| system_discrete |11|11|11| same API for discrete steps, stabilization and nilpotence |
| argmin_selection |0|5|5| natif through gather and replacement scatter, argmin_select custom atom, tmif, ties and batching |
| natural_domains |0|0|22| interval → natif, cond, while, sqrt/log/log1p, atan2 signed zero, casts, unresolved reads and writes and offset choice |
| paired_quadratic |0|76|76| QuadraticPolynomial, PairedQuadratic, evaluate_pair, pqif, module-level ranges, validity, reductions, trig, dot, scatter, local primitive rules and import isolation |
| taylor_abs |0|18|18| inclusion.taylor.TaylorModel and rule-level abs, taylor_range, JIT, extreme inputs, frozen E1 |
| taylor_integer_pow_negative_two |0|19|19| Taylor seed, tmif and integer power rule, crossing zero, negative and positive routes, JIT/vmap |
| taylor_model_experimental |0|43|36| retained normalized_taylor_seed, tmif, taylor_range, model arithmetic, branches, composition, trig, selection, dot and tracing |
| seven retired files below |0|105|0| historical experiments |
| **Total** | **105** | **376** | **287** | |

## Identity and removals

Compare node IDs from `tests/` onward, including parameter IDs. All 105 U
IDs survive. B and R share 262 IDs. Of 25 R-only IDs, 22 exercise the
two reviewed natural fixes. The other three are the moved
`test_natif_custom_if_behavior_is_unchanged` and two narrowed/renamed cases
(argmin selection containment without affine and vector range without
affine conversion). Equal IDs need not mean identical code. Paired tests
now build the seed from a normalized Taylor model in a fixture, drop the
quadratic seed check and omit selfmap from the subprocess. Taylor
polynomial evaluation moved to tests/taylor_helpers.py. Seed and range
helpers live in inclusion.taylor, while tmif is re-exported.

The 114 B-only IDs include the three predecessors, seven source-management
tests (remainder lifts, marginalization, hull, inflation/selection/endpoints,
margins and shape checks), and the rest of these deleted files.

* affine_bound_operations (11), affine_inclusion (58),
  affine_composition_custom_if (15 including the moved case),
  affine_source_plane_experimental (2) and aif_multiplication_experimental
  (5) followed affine.py, aif.py, source planes and affine dispatch.
* paired_quadratic_selfmap (8) and taylor_endpoint_product (6) followed
  selfmap and endpoint/ReLU product prototypes. The removed interval
  arithmetic module had no dedicated file. The old fork exposed some
  experiment names through inclusion. They are outside the retained API.

## Installation and collection traps

* All three use Hatchling and label themselves 0.3.6. Wheels omit tests.
  U requires JAX ~=0.6.1, Equinox ~=0.12.2 and linrax ~=0.1.0. Both fork
  revisions require JAX ~=0.8.1 and Equinox ~=0.13.2 and remove core
  linrax. Their pyproject files match. CUDA follows the new JAX range.
  linrax_legacy and cuda_legacy still require 0.6.x, inconsistent with
  core. The unchanged examples group adds CasADi, control, ipykernel
  and ipympl. No extra supplies pytest. No extra is needed for R tests.
* U and B import linrax.linprog eagerly via refinement/factories.py.
  B's clean collection produced 170 nodes and 11 ModuleNotFoundError
  collection errors. For inventory only B received real linrax 0.1.0
  via `--no-deps` in its own environment. This violates its JAX constraint
  and does not establish solver compatibility. R delays that import until
  LinProgRefinement.get_refine_func(), also reached by AuxVarEmbedding
  in linprog mode. No retained test solves an LP.
* Importing even inclusion initializes the package, including system
  (diffrax, immutabledict), control (jaxtyping), Equinox transforms and
  utils (Matplotlib, SciPy, Shapely, pypoman → pycddlib). See README for
  cdd/GMP build prerequisites. The vendor's Python dependencies including
  cvxpy, dm-tree, optax and dm-haiku remain core requirements, separate
  from the jax_verify source. The gitlink changed from 02bee960af5d
  upstream to 2aea284bf067 in both fork trees, with a different SSH remote
  and branch setting. No vendor checkout was used. Neural and parametric
  exports are guarded together.
* No conftest.py exists in these snapshots or their available path history.
  R collected the same 287 ordered IDs with and without --noconftest.
  tests/__init__.py makes tests a package. tests.utils and
  tests.taylor_helpers must resolve locally. The paired subprocess
  deliberately reads ../immrax/inclusion relative to tests, while a Taylor
  source check reads the imported module. An in-tree pytest can therefore
  obscure installation errors.
* Paired and all three Taylor modules set jax_enable_x64 at import.
  Earlier modules already create arrays. A full run with the environment
  unset mixes precisions. Set JAX_PLATFORMS=cpu and JAX_ENABLE_X64=1
  before collection. Keep JIT enabled. Spline data use NumPy randomness.
  The TEST_* switches are on. The existing E1 test skips if two external
  NPZs under ../tmp/npz/t_pushing/runs relative to the checkout are absent.
