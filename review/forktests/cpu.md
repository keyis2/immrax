# Running the installed fork on CPU

No patch is needed to run the retained suite. From the repository root,
use Python 3.12 and uv with GCC and GMP headers for pycddlib 2.1.8.post1.
The default Python compiler setting here pointed at missing clang.

```sh
set -eu
R="$PWD/review/forktests"
mkdir -p "$R/.cache"
B=$(mktemp -d "$R/.cache/cpu.XXXXXX")
mkdir "$B/tree" "$B/tmp"
export CC=gcc CXX=g++ TMPDIR="$B/tmp" UV_CACHE_DIR="$R/.cache/uv"
export MPLCONFIGDIR="$B/mpl" MPLBACKEND=Agg
git archive 7da1072 | tar -x -C "$B/tree"
uv venv --python "$(command -v python3.12)" "$B/core"
P="$B/core/bin/python"
uv pip install --python "$P" 'jax==0.8.3' 'numpy==2.3.5' 'pytest==9.2.0' "$B/tree"
uv pip check --python "$P"
timeout -k 15 2400 "$P" -I "$R/run_cpu.py" "$B/tree"
```

The runner copies the tests unchanged and links their sibling immrax to
the wheel's purelib directory for the paired subprocess. It preserves the
E1 archive lookup at the original checkout's parent. Each file runs in a
fresh process with a 900 s bound, JIT on, CPU, x64, Agg, BLAS/OMP threads
set to one, NumPy seed 0 and external pytest plugin autoload off. The
outer timeout caps total elapsed seconds. A failing file gives a nonzero
exit after the other files have run. No test selection, assertion changes,
solver installs or new skips.

## Independent controls

* No old conftest was available to restore. `git rev-list --objects
  7da1072 e8b387f af791914a69d` has no conftest path. Normal collection
  and `--noconftest` produced identical ordered IDs. The runner confines
  pytest to the staged suite to exclude ancestor configuration.
* With JAX_ENABLE_X64 unset, fresh processes for the seven files that
  leave precision alone passed 138/138 (5 selection, 9 spline, 19
  inclusion, 22 natural, 45 polynomial, 27 continuous and 11 discrete).
  The other four files force x64 and cannot demonstrate default
  precision without editing tests.
* Separately, collect all files with the variable unset and execute
  `-k 'argmin_selection or cubic_spline or test_inclusion or natural_domains'`.
  JAX starts in 32-bit mode and ends collection in 64-bit mode. CENTER
  in selection is float32, while polynomial coefficients are float64.
  Of 64 selected cases (including polynomial inclusion), 58 passed
  and six sin(x²) cases failed. In nif._inclusion_sin_p, lax.switch
  branches return float64 constants and float32 results. The same six
  failed on e8b387f with the same mixed collection and -k test_inclusion.py.
  Setting x64 **before** collection avoids the mismatch. The standalone
  test_inclusion.py run also passed all 19 at default precision.
