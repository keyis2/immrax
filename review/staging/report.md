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
