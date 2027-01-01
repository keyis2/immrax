# Matched CPU comparison

The two wheels come from separate clean git archives and separate virtual
environments. Both run **the exact same 7da1072 tests**. Comparing native
suites alone would mix removed experiments and changed assertions into
the delta. Native collection on each revision determines common IDs.
The only package difference beyond immrax is linrax 0.1.0 in the baseline
environment. The baseline's clean import failure and this deliberately
inconsistent workaround are detailed in [inventory.md](inventory.md).
There are no solver calls in this comparison.

## Reproduce

Use the setup in [cpu.md](cpu.md) through the core dependency check.
Save logs under the ignored cache. The baseline is expected to exit 1.
These commands use two distinct, non-editable environments. pytest
collects each native suite before the comparison.

```sh
mkdir "$B/baseline"
git archive e8b387f | tar -x -C "$B/baseline"
uv venv --python "$(command -v python3.12)" "$B/base"
Q="$B/base/bin/python"
uv pip install --python "$Q" 'jax==0.8.3' 'numpy==2.3.5' 'pytest==9.2.0' "$B/baseline"
uv pip install --python "$Q" --no-deps linrax==0.1.0
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 JAX_DISABLE_JIT=0
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH PYTEST_ADDOPTS
collect_native() (
    mkdir "$B/$1-suite"
    cd "$B/$1-suite"
    cp -R "$2/tests" .
    ln -s "$B/$1/lib/python3.12/site-packages/immrax" immrax
    timeout 120 "$B/$1/bin/python" -I -m pytest -c /dev/null --rootdir=. \
        --confcutdir=. -p no:cacheprovider --collect-only -q tests >"$B/$1.col"
)
collect_native base "$B/baseline"
collect_native core "$B/tree"
timeout -k 15 2400 "$P" -I "$R/run_cpu.py" "$B/tree" >"$B/core.log" 2>&1
timeout -k 15 2400 "$Q" -I "$R/run_cpu.py" "$B/tree" >"$B/base.log" 2>&1 || test "$?" = 1
"$P" -I "$R/compare.py" "$B/base.col" "$B/core.col" "$B/base.log" "$B/core.log"
```

## Triage of baseline-only failures

* **Two common IDs, pre-existing replacement scatter.** Both
  test_natif_argmin_live_gather_sign_and_replacement_scatter and
  test_natif_replacement_scatter_drops_unmatched_discrete_correlation
  failed again with the baseline's native tests. Both passed individually
  in the same fresh default-precision process. In x64, JAX emits an i64
  argmin followed by conversion to i32 for the scatter address. The old
  conversion copies predicate metadata but loses the finite choices and
  scatter falls back to endpoint writes. R preserves integer candidates
  and takes the hull over live addresses.
* **21 new domain cases, pre-existing natural behavior.** Two cond cases
  surface plain arrays without interval endpoints. Two while cases miss
  a feasible exit (1.5 above an upper bound of 1) or fail to widen mixed
  exits. Four sqrt/log cases and one log1p case give an upper bound of
  negative infinity across a partial domain. Two atan2 cases miss a
  branch-cut endpoint including negative zero. Three casts miss interior
  false or wrap a uint8 endpoint. Six unresolved reads/writes accept
  unsupported addresses and one offset choice misses the table's middle
  value. The in-range integer conversion passes both wheels.

### Small independent scatter witness

Run the following with each installed interpreter under the same CPU and
x64 settings. The feasible result at [1, 0] is [0, 1]. B returned
[1, 0] through [0, 1], an inverted first component. R returned [0, 0]
through [1, 1].

```python
import immrax as ir
import jax.numpy as jnp

def place(scores):
    return jnp.zeros(2).at[jnp.argmin(scores)].set(1.)

scores = ir.interval(jnp.zeros(2), jnp.ones(2))
print(ir.natif(place)(scores), place(jnp.array([1., 0.])))
```

## Observed results

compare.py verified 287 unique outcomes in each log against the native
collections (376 B, 287 R). Each column gives pass / fail / skip.

| Retained tests | e8b387f | 7da1072 |
|---|---:|---:|
| 262 common IDs | 259 / 2 / 1 | 261 / 0 / 1 |
| 3 moved or renamed IDs | 3 / 0 / 0 | 3 / 0 / 0 |
| 22 new natural domains | 1 / 21 / 0 | 22 / 0 / 0 |
| Total | 263 / 23 / 1 | 286 / 0 / 1 |
| Runner elapsed seconds | 764.54 | 783.01 |
| Paired file pytest seconds | 453.71 | 480.64 |

Both skipped only the external E1 archive case. No regression or timeout
was observed. The runs overlapped on the same CPU machine (four CPU quota,
16 GiB memory). Wall times include interpreter startup and process teardown,
exclude installation and inventory, and should not be used as a speed
comparison.
