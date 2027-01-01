**Paired reciprocal of 1e200 still returns [2e−200, 0]. Tracing fell from 5.06 to 2.85 s. Before merge, resolve the [enclosure failures](mujodico-audit.md), establish FP64 rounding guarantees and rerun the private proofs.**

## Scope

Against public af791914a69d, added inclusion lines fell from **10,064 to 4,529**
and total added lines from 14,717 to 7,850 (`git diff --shortstat origin/main`).
The branch retains natural intervals, shared-source Taylor models, paired quadratic
endpoints, custom rules and all registered primitives. Affine experiments,
self-maps and standalone endpoint products are gone. The [map](mujodico-map.md)
lists each original file, tests, six public-file exceptions and reproduction commands.

## Five workloads

CPU FP64, one cold run per interpreter, summed below. Run
`python -m benchmarks.mujodico`. [Before](../benchmarks/before.csv) and
[after](../benchmarks/after.csv) give every trace, compile, equation count,
median synchronized warm time and maximum width. All 15 maximum widths matched at
12 significant digits. Timings vary, especially paired Cholesky.

| Workload | Trace s | Lower + compile s | Equations |
|---|---:|---:|---:|
| Seven-link chain | .799 → .652 | 2.57 → 2.31 | 6869 → 4874 |
| 12×12 Cholesky solve | 1.741 → .876 | 32.37 → 16.68 | 15890 → 11570 |
| Contact cone | .621 → .544 | 4.49 → 3.84 | 7355 → 6555 |
| Rotation product | 1.580 → .711 | 3.83 → 3.19 | 15645 → 12427 |
| 30-step scan | .323 → .063 | .45 → .30 | 2584 → 269 |
| **Sum** | **5.065 → 2.846** | **43.71 → 26.32** | **48343 → 35695** |

Only natural intervals have native factorization rules. Taylor and paired use the same
system's block Cholesky formulas and originally needed an expanded recurrence.
The [five changes](mujodico-map.md#measurement-notes) stage scans, scale Taylor
point factors directly, share range kernels, vectorize trig and reuse nested
jit traces. Warm cone calls slowed in all three interpreters.

## Mathematics changed

* Natural multiplication uses a square for the same jaxpr variable. A single
  source now uses quadratic extrema in both models. Cosine uses direct endpoints.
  [Width ratios](../benchmarks/widths.csv) from `python -m benchmarks.enclosures`
  compare three small boxes with analytic extrema, including an explicit 2×2
  inverse. General `inv` lacks LU support. Only Taylor and paired `abs`
  (up to 2×) and `clip` (up to 5×) exceeded 10% on this grid.
* Natural cond hulls feasible branches. Mixed while exits, untracked index
  choices, atan2 cuts and invalid sqrt/log/log1p domains widen conservatively.
  Boolean casts include interior zero. Index casts retain enumerated winners
  and scatter handles independent rows. Arcsine uses the JAX 0.8 API. No rounding flag changed.

**Checks** — [Two pytest processes](mujodico-map.md#test-timing) finished in
169.67 s with 288 passed and one skipped for missing E1 abs archives.
The private proof programs and uninitialized jax_verify submodule were unavailable.
