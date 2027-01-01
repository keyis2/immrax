# Recurrence and inner-call review

**Accept independently** the natural nested-jit constant fix, the split of closed constants and scan operands, and shared live_equations. Keep the rolled path for stable, pytree-complete recurrences and reuse for pure calls under trusted built-ins.

**Hold both commits as a whole.** Fix the exhausted tail and mixed-output join before enabling general scan replacement. Gate repeated_calls on trusted rules or explicit staging compatibility. Custom rules otherwise need the direct recursive path. Neither change needs the other. This review excludes unrelated candidate arithmetic.

## End check

Candidate `b3df6cd736d74fdab583c87b74ebcc68369287f0` and bad2e4b each failed 11/35. With helper `22f3c211be89cd06622896623f6aa0710ffb8022` both passed 35/35. The candidate was read from an isolated Git archive. Only the fresh CLI process substitutes helpers.

Run `python -m review.staging.regression` from the root. Add `--fixed` for the correction or `--bench` for the 30-step measurement, or combine both. CPU, JAX/jaxlib 0.8.1, Equinox 0.13.8, FP64. Each cell gives one cold **trace in seconds / recursive equations** from `benchmarks.mujodico.measure`. Times exclude compilation and vary. The old benchmark expands the model loops explicitly.

| Revision | Natural | Taylor | Paired |
|---|---:|---:|---:|
| 402e6c9 | 0.01705 / 244 | 0.07742 / 1012 | 0.09805 / 1328 |
| 31c9d27 | 0.00636 / 11 | 0.02176 / 112 | 0.02399 / 167 |
| bad2e4b | 0.00556 / 11 | 0.02135 / 105 | 0.02302 / 153 |
| b3df6cd | 0.00554 / 11 | 0.02064 / 105 | 0.02206 / 153 |
| b3df6cd + helper | 0.00536 / 11 | 0.02066 / 105 | 0.02320 / 153 |

For every row the maximum widths at [1,0] ± 0.001 were **0.00109096863876** natural and **0.00109096863877** Taylor and paired at benchmark precision. Center and endpoint checks passed unchanged. This workload isolates scan size and does not establish a repeated-call speedup.

## Invariants

Scan change `31c9d2766f2bf97e1f8c7e0fa817aab853055686` against `402e6c934e83a57cd94d3f9242c55892403123c0`.
Call change `bad2e4b8dea80829f2a7540b314bf71d44407f2e` against `03646dda4a09d5bf9d8a7c0633e90ba4450efe88`.

| Boundary | Old behavior | Required behavior and implementation at bad2e4b |
|---|---|---|
| Natural | Python loop, first y chooses stack representation, no empty ys. Nested jit dropped closed constants. | Registry scan calls shared scan with natif_jaxpr. Nested jit recurses with closed constants. Still walks every equation, no repeated_calls. |
| Taylor | No built-in scan. Local backward slice, recursive jit. | Registry scan uses taylor_jaxpr. Shared live_equations. repeated_calls only for the canonical registry and dispatch only for the original _jit_rule. Registered replacements still win. |
| Paired | Scan required a rule. Local slice, recursive jit. | Shared scan unless locally overridden. Shared live_equations and repeated_calls. Recursive evaluator closes over registry and source size. jit itself still takes priority over a registry entry. |
| Dataflow | Natural scan conflated closed and operand constants. | Bind ClosedJaxpr.consts to constvars, read literals directly. Bind invars to scan operands in order (num_consts invariants, num_carry flat leaves, xs slices). Nested jit uses its own consts. All-point equations bind directly. |
| Liveness and reuse | Taylor and paired already retained effects and their dependencies. | Walk backward from nonliteral outputs, preserve effects, restore order. Count only live pure jit sites sharing a ClosedJaxpr. Fresh jit wrappers per interpretation, pass current values. JAX specializes on trees and array signatures including weak types. |
| Recurrence | Point carries can gain uncertainty over several steps. | Peel changing trees in execution order. Preserve carry and infer empty stacks at zero. Align reverse ys by input index. Check shapes, dtypes and weak scalar promotion separately from tree equality. |
| Representation | Python rules can inspect extra attributes. | Interval endpoints, Taylor coefficients/remainder and paired coefficients/validity are leaves. Natural discrete choices and predicate domains with source identity are outside the tree. Scan checks _discrete_enclosure and _true_domain on carries only. Neither generic tree operations nor jit promise to transport arbitrary attributes. |

## Failures and controls

The recurrence starts with a nested carry of weak scalars 0 and 1. Two inputs are scan constants. The leaves gain uncertainty on successive steps. Compare nonempty outputs leaf-for-leaf to explicit Python steps and check four concrete samples including a mixed corner, using exact dyadic arithmetic. Zero checks unchanged state and two empty stack shapes. A separate jit closes over two arrays.

* **Six mixed stacks.** Returning the old carry as y mixes a point with later models. Taylor and paired fail forward (stack), reverse (tree mismatch) and with a single peeled row (concatenate). The last case starts with weak `0.` and float32 xs under FP64. JAX resolves the carry to strong float32 before interpretation. With the fix both outputs retain that dtype. The original join lifts only Interval. Model scans were unsupported at 402e6c9. Natural then failed both lag directions, empty ys and closed jit constants. Those natural cases now pass, as do zero, one, no-xs and ordinary reverse across all three.
* **Three extra rule lookups.** One no-xs step from point zero returning `(c+x, erf(c))` worked in natural at 402e6c9. At 31c9d27 all three trace a fictitious empty tail after peeling the only step and reject abstract erf. Two steps really require it and still fail as expected.
* **Two lost certificates.** In `check_metadata`, let `inner = jax.jit(lax.neg)` and return `stop_gradient(inner(x))` and the same expression at x+2. A registered neg attaches a certificate to its fresh result. One call passes. Two lose it at the new jit boundary, triggering the Taylor consumer assertion and changing paired validity from true to false. Both pass at 03646dd. This regresses eager custom rules. No unsound default result was observed.
* **Controls.** At 03646dd and bad2e4b, alternating paired rules (accept, reject, accept) see fresh values. Repeated sqrt on mixed negative/positive inputs then a positive shift matches single calls for Taylor finite/top and paired valid, finite and ordered masks. Dead erf is skipped and live abstract erf rejected by name. Natural predicate multiplication retains [0,2] from [-1,2].

## Why the correction works

* Peel one real step per tree transition or recognized carry metadata. Slice off exactly those indices and stop after exhaustion. At genuine zero infer only the empty outputs. Reverse the peeled rows and prepend the index-aligned reverse tail. Stable carries use one scan without joining.
* Embed finite points with zero higher coefficients and zero remainder or equal endpoints over the same sources. This represents the point exactly for every source. Reject incompatible families. Leave signature checks to lax.scan.
* Snapshot trusted built-ins before user registration. Check registry keys and rule identities, including the captured paired registry. On any change supply an empty staging map so recursive dispatch preserves actual objects. Even unrelated overrides may cost trace time. Defaults still stage both negation sites (5 Taylor or 6 paired body equations each).
* Scope covers these pure recurrences and eager transforms. Arbitrary attributes inside staged scans, on stacks or through an outer jit remain outside the guarantee. Required dynamic state belongs in pytree leaves.
