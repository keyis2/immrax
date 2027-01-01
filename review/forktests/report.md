# Retained public fork review

**Keep 7da1072 for the tested CPU path. No patch needed.** Use the
[installed-wheel invocation](cpu.md) with x64 enabled before Python
starts. No regression appeared in the retained suite. This evidence
does not cover robot contact runs, GPU execution or the absent vendor.

| Same 287 retained cases | e8b387f | 7da1072 |
|---|---:|---:|
| Common node IDs (262) | 259 pass, 2 fail, 1 skip | 261 pass, 1 skip |
| Moved or renamed (3) | 3 pass | 3 pass |
| New natural-domain cases (22) | 1 pass, 21 fail | 22 pass |
| Total | 263 pass, 23 fail, 1 skip | 286 pass, 1 skip |
| Elapsed | 764.54 s | 783.01 s |

Python 3.12.14, JAX/jaxlib 0.8.3, NumPy 2.3.5, Equinox 0.13.8,
Diffrax 0.7.2, pytest 9.2.0, CPU JIT, x64. Separate installations and
test trees ran concurrently. Both completed within 900 s per file and
2,400 s overall. The existing skip requires two external E1 NPZ files.
No assertions or skip conditions changed.

## First actionable findings

1. Clean e8b387f collection hit 11 errors from the eager linrax import.
   Only its comparison environment needed linrax 0.1.0 installed ignoring
   its incompatible JAX requirement. Retain the lazy import and keep LP
   out of the robot environment. Neither legacy extra resolves here.
2. The first common failure on e8b387f is a missed possible contact
   after argmin and replacement scatter. The second loses independent
   update choices. Both pass on 7da1072. The other 21 baseline failures
   cover control flow, partial domains, angular cuts, casts and indexing.
   See the [triage and independent witness](comparison.md).
3. Six sine cases fail on both revisions if collection changes precision
   after fixture creation. Default precision in isolated files passed
   138/138 where tests allow it. No historical conftest was present to
   run. Disabling conftest loading left collection unchanged.
4. [Smoke checks](smoke.md) passed with and without examples extras.
   The optional LP smoke passed only as an isolated unsupported setup.
   Neural and parametric imports require compatible jax_verify source.
   The missing-vendor path was verified. The vendor-positive path was
   unavailable. Restore the frozen data and verify those optional paths
   separately before relying on them.

## Clean verification

A fresh single-branch checkout at a7cb2e4 (same library and tests as
7da1072) produced a new non-editable installation. Dependency checking
and core smoke passed. Collection matched all 287 ordered IDs in 11.16 s.
All 48 focused checks passed in 53.17 s (selection, inclusion, natural
domains, paired subprocess and Taylor source audit). The checkout stayed
clean. The [inventory](inventory.md) also records native collection of
376 baseline and 105 upstream cases. No product, test or pin changes.
