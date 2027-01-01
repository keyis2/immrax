# Interpreter integration on 73c604b

The deliverable is an adoption patch against the stripped tree. No runtime
import from review, no edits to evidence, primitive arithmetic, index or
rounding rules. Develop and evaluate outside this checkout.

## Independent changes

* From 31c9d27 take natural nested jit constants and the scan operand
  partition. Closed constants bind constvars even when invariant operands
  are present. Invars receive invariants, carry leaves, then xs slices.
  Preserve the open Jaxpr case, natural registry entry points, full traversal
  and point dispatch.
* From bad2e4b factor the existing Taylor and paired backward slice (including
  effects and their operands) into an ordered traversal. No staging needed.
* Rework the 31c9d27 recurrence as a shared interpreter driver. Use the
  existing interpreter for each body, including model ingress, registry and
  source dimension. Respect explicit scan rules. Only roll pure, stable
  pytree state through trusted rules. Interpret transitions and unsafe
  bodies in execution order. Do not probe after exhaustion. Infer empty
  outputs separately at zero. Lift point rows exactly into their column's
  representation and preserve reverse indexing.
* Evaluate bad2e4b's local reuse separately on repeated live model jit sites.
  Preserve Taylor lookup, callbacks and missing-rule errors, paired jit
  precedence and the actual captured registry. No global cache, numeric
  identity keys or speculative execution of extension rules. Restrict to
  audited bodies and unchanged built-ins, otherwise recurse. Keep only if
  measured useful. Natural receives no repeated-call optimization.

## Acceptance

The staging review records six mixed-stack errors, three nonexistent tail
lookups and two lost custom certificates. Run all 35 probes without helper
installation. Add independent adoption tests for boundaries the probes
miss. Compare cold trace, compilation, equation counts, synchronized runs
and widths on the 30-step recurrence and repeated calls. Use explicit model
steps where the stripped baseline lacks scan and label that distinction.
Check application on the bare base, without review files.
