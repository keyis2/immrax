# Installed feature checks

Use the fresh tree, variables and compiler settings in [cpu.md](cpu.md).
Run each mode in a separate environment. The script exits nonzero on
unexpected availability, import origin, versions, missing modules or
numerical discrepancies. No network access is needed at execution time.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_DISABLE_JIT=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout -k 10 180 "$P" -I "$R/smoke.py" "$B/tree"

uv venv --python "$(command -v python3.12)" "$B/extras"
E="$B/extras/bin/python"
uv pip install --python "$E" 'jax==0.8.3' 'numpy==2.3.5' "$B/tree[examples]"
uv pip check --python "$E"
timeout -k 10 180 "$E" -I "$R/smoke.py" "$B/tree" --examples
```

Both passed. Core and examples installations passed dependency checks.
The probe imports the core modules, checks inclusion exports and exercises
the three interval transforms, Taylor, paired evaluation and tied
selection. It runs the README's examples/compare.py unmodified. That
example uses x[2] with a two-element box, so its successful JAX execution
is useful for installation only. The extra mode imports ipykernel 6.29.5
and ipympl 0.9.8 and evaluates small CasADi 3.6.7 and control 0.10.2
examples. It does not run notebooks.

The probe compares non-vendor Python files byte for byte against the
requested checkout and checks module origins under the interpreter's
purelib. In negative controls it rejected the same-version e8b387f wheel
and a source directory prepended via PYTHONPATH (deliberately omit -I for
that control). Running inside the repository, editable installs, pytest's
default path handling and docs/source/conf.py (path insertion and vendor
mocks) can all conceal installation issues. No imports of deleted modules
were found in retained Python tests.

## Independent solver experiment

Neither clean environment loaded linrax. Constructing LinProgRefinement
worked, then get_refine_func raised ModuleNotFoundError for linrax as
expected. This also gates AuxVarEmbedding(mode="linprog") and the LP
path in examples/auxillary_vars/aux-var.py. Sample mode has no LP import.

Dry resolution of both legacy extras failed on JAX 0.8.3. Only to test
the runtime boundary, a disposable third environment received the real
solver ignoring its declared JAX constraint. Keep this out of core and CI.

```sh
uv venv --python "$(command -v python3.12)" "$B/lp"
L="$B/lp/bin/python"
uv pip install --python "$L" 'jax==0.8.3' 'numpy==2.3.5' "$B/tree"
uv pip install --python "$L" --no-deps linrax==0.1.0
timeout -k 10 180 "$L" -I "$R/smoke.py" "$B/tree" --linprog
```

The identity-box LP passed. Dependency checking still reports linrax
requires JAX ~=0.6.1. This experiment cannot certify the solver stack.

## Vendor boundary

The top-level initializer temporarily prepends
`immrax/_vendor/jax_verify` and tries an absolute `import jax_verify`.
It removes the path in finally. A compatible installed module could also
resolve there. The Python dependencies in pyproject do not include that
source. Both clean wheels printed the expected warning and retained core
functionality. No private repository, credentials or substitute vendor
were used.

The same try block exposes neural and then parametric exports. Direct
imports of both failed specifically on jax_verify. neural.py imports
the package attribute at line 192 and binds propagation and CROWN
internals at module scope. Even NeuralNetwork, vehicle/show.py and the
vehicle neural notebook therefore depend on it. parametric/__init__.py
loads sets/affine.py, which imports neural.fastlin. This gates public
Parametope, embeddings and sets even when individual definitions have
no neural operations. Failed imports can leave submodules cached, so
use a fresh process. The unexported sets/annulus.py also references
hParametope in parametope.py although it is defined in sets/affine.py,
an existing stale import shared with upstream.

With an independently provisioned compatible vendor, add `--vendor`
to the smoke command to require both public namespaces and conversion
to a vendor interval. That positive path was unavailable here. A generic
warning alone cannot distinguish a missing vendor from a later ImportError.

A second unmodified public example also completed headlessly without
extras, exercising the sample path through AuxVarEmbedding and plotting.

```sh
timeout -k 5 240 "$P" -I "$B/tree/examples/auxillary_vars/CVDP23.py"
```
