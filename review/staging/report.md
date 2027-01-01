# Recurrence and inner-call review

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

## Scan probes

Run `python -m review.staging.regression` with FP64 (set in the entry point).
A nested two-leaf carry starts at weak scalars 0 and 1. Two captured inputs
are scan constants. The first leaf gains uncertainty immediately, the second
one step later. Compare all nonempty outputs leaf-for-leaf with Python steps
and check four concrete inputs, including a mixed corner, with exact dyadic
arithmetic. At zero check the unchanged state and both empty stack shapes.
A separate nested jit captures two arrays in its closed jaxpr.

* 402e6c9 failed 16/21. Natural failed closed constants and empty outputs
  (safe_map arity) and both mixed stacks. All twelve model scans were unsupported.
* bad2e4b passed 17/21 including all natural cases, both constants tests,
  zero, one, reverse and no-xs. Emitting the old first carry as a y mixes
  a point with later models. Both Taylor and paired fail forward (stack
  TypeError) and reverse (tree mismatch ValueError). The shared join promotes
  only Interval. This is incomplete new support, not a loss of old model support.

## Pure inner calls and guards

* At 03646dd and bad2e4b the same two live jit sites see fresh data and
  alternating local paired stop_gradient rules (accept, reject, accept).
  The validity leaf and both constants match. Repeated sqrt on a mixed
  positive/negative box then on a positive shift agrees with single calls
  for Taylor finite/top and paired valid, finite and ordered masks.
  Both transforms skip dead erf and reject live abstract erf by name.
  No evidence of a built-in guard bypass here.
* Regression at bad2e4b against 03646dd, reproduced via public transforms
  in `check_metadata`. Use `inner = jax.jit(lax.neg)`, return
  `stop_gradient(inner(x))` and the same expression at x+2. A registered
  neg attaches a certificate to its fresh result. The consuming rule
  requires it. One call passes. Two lose the attribute at the new jit
  boundary, triggering the Taylor assertion and changing paired validity
  from true to false. Both pass on the parent. This is a custom-rule
  compatibility failure, not a claim of an unsound default numeric result.
  A user-supplied outer jit already requires pytree-visible data.
* Separate regression at 31c9d27. One no-xs step from point zero returning
  `(c+x, erf(c))` worked in natural at 402e6c9. After peeling the only
  step, scan traces a fictitious zero-length tail with abstract c. All
  three now reject erf. At length two it really is needed and all must
  reject. This differs from a genuinely empty scan that must infer y shapes.
  The full probes at 31c9d27 failed this case three times and the four
  mixed model stacks, with both custom certificate probes passing.
