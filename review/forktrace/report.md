# Safe interpreter staging on 73c604b

Adopt **interpreters.patch** with `git apply` on the stripped base. It passed
`git apply --check --index --whitespace=error` there. A detached checkout
without a review directory passed **12/12** adoption tests and **35/35**
unmodified staging probes. The base passed **14/35** (five natural failures
and eight scan failures per model). The 11 failures in the earlier proposal
are a separate comparison. See [individual probes](probes.csv) and
[raw epochs](measurements.csv).

## Scope and safety

The patch changes library code by +235/−112 lines and adds 138 test lines.
An AST comparison found unchanged argument lists for all 155 existing
top-level functions in the three interpreter modules. Line references below
are after application, relative to `immrax/inclusion`.

* **Binding and traversal.** `nif.py` 505–520 and `_jaxpr.py` 14–30, 137–146
  separate closed constants from invariant inputs, flat carry and xs. An
  open Jaxpr still receives no closed constants. Natural still evaluates
  every equation. Taylor and paired share their original reverse slice,
  keeping effects and their dependencies and restoring execution order.
  All-point binds and missing abstract rule errors stay in each interpreter.
* **Scan.** `_jaxpr.py` 98–188, `taylor.py` 1344–1352 and
  `paired_quadratic_transform.py` 379–418 reuse the interpreter as the body.
  A pure trial must return the same carry tree and leaf abstract values
  (including dtype, shape and weak type). A transition peels one actual
  step with the original operands. Only the private transition exception
  is caught. No pre-lifting of carry can make a first-step point require an
  abstract rule. In particular, erf of the old point succeeds once and
  fails when actually reached on a model. No empty tail runs after the last
  step. Genuine zero preserves carry and infers empty ys if present.
  Reverse peels from the right, reverses those rows and puts the remaining
  scan outputs first. Each column includes the tail when choosing a common
  representation. Equal endpoints or existing constant constructors embed
  finite points exactly with zero higher terms. Incompatible families or
  source sizes fail. Paired validity travels as a leaf.
* **Dispatch.** `__init__.py` 46–48 snapshots identities after selection
  registers. Paired snapshots at line 376. `_jaxpr.py` 33–95 only admits a
  plain dictionary with the same keys and rule objects. Snapshots never
  supply dispatch. Effects, nested control flow, predicates, index operations,
  custom atoms and bodies outside the small array-operation list stay on
  direct interpretation. Extra model attributes, discrete choices and
  predicate domains prevent rolling. Natural also avoids forwarding or
  duplicating carry identities across a rolled boundary. Explicit scan
  rules retain priority.
* **Repeated jit.** `taylor.py` 1433–1487 and
  `paired_quadratic_transform.py` 395–418 keep only local wrappers for
  repeated live pure ClosedJaxprs. Each call passes current inputs to JAX,
  which specializes on pytree and array signatures. There is no result
  cache or numeric object-ID key. Eager calls recurse. Taylor still looks
  up jit and requires its original rule for reuse. Private mappings,
  callbacks and changed rules fall back. Paired retains its existing jit
  precedence, captured registry and source size. Natural has no such reuse.
  No arithmetic, rounding or index rule was imported from either proposal.

## CPU results

Three cold epochs per cell on Python 3.12.14, JAX/jaxlib 0.8.3, Equinox
0.13.8, FP64. Entries show **base → patched** medians. Compile includes
lowering. Warm is the median of each epoch's 15 synchronized calls, then
the median across epochs. Equations count nested bodies per site. Unique
counts each Jaxpr once. Maximum widths are common to both versions.

| Workload | Method | Trace ms | Compile ms | Equations | Unique | Warm µs | Max width |
|---|---|---:|---:|---:|---:|---:|---:|
| Scan | Natural | 31.96 → 12.82 | 177.56 → 94.45 | 244 → 11 | 244 → 11 | 9.52 → 8.96 | 0.001090968638764345 |
| Scan | Taylor | 171.05 → 39.44 | 298.80 → 254.44 | 1012 → 112 | 953 → 111 | 9.97 → 10.68 | 0.001090968638765233 |
| Scan | Paired | 242.82 → 56.36 | 366.87 → 277.52 | 1328 → 167 | 1009 → 138 | 12.18 → 13.09 | 0.001090968638765233 |
| Repeated | Natural | 29.56 → 21.96 | 147.97 → 128.54 | 181 → 181 | 181 → 181 | 8.91 → 9.14 | 0.001090968638765011 |
| Repeated | Taylor | 238.30 → 122.07 | 301.13 → 289.62 | 919 → 949 | 860 → 136 | 10.08 → 10.68 | 0.001090968638764789 |
| Repeated | Paired | 262.33 → 61.90 | 363.04 → 221.28 | 1265 → 1295 | 946 → 164 | 12.62 → 12.07 | 0.001090968638764789 |

Both workloads start at [1, 0] ± 0.001. The scan takes 30 steps of
0.98 x + i/100 for i = 0…29. The base expands just the model scans in
Python as in 402e6c9 because both lack scan support. The second workload
chains 30 verified sites of one jitted 0.98 x + 0.03125 body. Reuse adds
30 call equations but reduces distinct traced work and median model trace
time by factors of 1.95 and 4.24. Natural is a control. All four recorded
endpoint values and max widths matched exactly across versions and epochs.
The center and two endpoint checks used the historical 1e−10 tolerance.
All paired benchmark outputs passed validity checks.

Times are noisy (patched paired scan traces ranged from 40 to 236 ms).
Warm execution sometimes slowed. These small CPU cases establish neither
a general runtime speedup nor bitwise equivalence across compiler targets.
Existing outer jit cache behavior still applies to rule changes. Arbitrary
Python attributes cannot be transported through outer jit, xs slicing or
stacked outputs. Custom zero-length output inference needs a traceable body.
No full robot workload, accelerator or optional neural submodule was used.

## Reproduction

Use an isolated environment with the versions above and the fork's import
dependencies (including linrax 0.3.0 and pypoman 1.1.1 here). Run at the
review branch root. The base probe command reports 21 failures as expected.
No helper installation or benchmark module from the candidate is needed.

```sh
R="$PWD/review/forktrace"
D=$(mktemp -d)
git worktree add --detach "$D/base" 73c604b
git worktree add --detach "$D/check" 73c604b
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=true JAX_ENABLE_COMPILATION_CACHE=false
(
  cd "$D/check" || exit
  git apply --check --index --whitespace=error "$R/interpreters.patch" &&
  git apply "$R/interpreters.patch" &&
  python -m pytest -q tests/test_interpreter_staging.py &&
  python "$R/../staging/regression.py"
)
(cd "$D/base" && python "$R/measure.py" base "$D/base.csv")
(cd "$D/check" && python "$R/measure.py" patched "$D/patched.csv")
(cd "$D/base" && python "$R/../staging/regression.py")
```
