# Conservative index rules for 73c604b

## Plan and boundary

1. Patch only natural inclusion rules in `immrax/inclusion/nif.py` and focused tests.
   In this base, raw Jaxpr operands are fixed per execution. Argmin/max
   produces point labels per live slot (first winner on ties), but each
   reduced row can have a different winner. Keep joint scenarios only for
   a single winner. Broadcast preserves points. Add with a box, undecided
   select, or reading an interval table can turn a slot into a range.
   Cast currently binds just the public endpoints and loses slots, as do
   reshape/concatenate and the two-leaf Interval pytree across transforms.
   Neither source identity nor absent metadata proves equality.
2. Bound integer casts and offset overflow before the consumer. At gather
   and dynamic slice, use actual JAX binds for fixed indices, check whole
   addresses before relying on points and use a data hull for uncertainty.
   Account for fill or decline. Never infer a row mask from output shape.
3. Deliver replacement scatter separately. Cover untouched cells and
   every collision winner, declining unproved arithmetic updates. Keep
   fixed operations precise. No loop, staging, or floating arithmetic changes.
4. Add standalone interpreted regressions, prove the rules and state
   assumptions. Invalid JAX promises, nonfinite fills for uncertain reads,
   unsupported update computations and upstream unsound arithmetic are
   outside the target.
5. Apply the patches in a clean private checkout, run CPU enumeration
   without the proposed overrides and time a fixed contact case.

## Why the rules enclose

Assume ordered, enclosing inputs at each rule, ordinary JAX shapes and
dtypes, finite ordered data, defined operations and valid promises (including
bounds, sorting and uniqueness where promised). The claims concern these
JAX primitives. They do not certify surrounding numerical methods.

* **Slots.** Each concrete coordinate has a live slot containing it.
  Argmin's true winner can beat all earlier competitors strictly and all
  later ones weakly, so the existing endpoint feasibility test retains it.
  Reverse the inequalities for argmax. A label is local to a reduction
  row. Aligned elementwise operations preserve the row witness. A plain
  operand supplies its whole box in every slot. An explicit broadcast
  of a multi-element result gets a fresh token, so two remappings cannot
  zip different rows. Implicit elementwise expansion only replicates
  singleton axes. Different tokens fall back to public boxes.
* **Conversion.** For integer to integer, bind the actual cast on points,
  including wrapped ones. If the source range fits, conversion is
  order preserving. Otherwise include the entire destination dtype.
  Thresholds are compared in the source range without narrowing or
  subtracting endpoints. Apply this per live slot before hulling.
  For integer to bool, false is possible at zero and true at any
  nonzero value. Other cast paths retain their existing behavior.
* **Offsets.** For same-dtype integer addition the mathematical extremes
  are the two endpoint sums. A wrapped sum moves opposite the sign of
  the addend relative to the first operand, since at most one modulus
  is crossed. If neither extreme wraps the intervening sums all fit.
  If either wraps use the whole dtype, except for two points whose
  machine sum is exact for JAX. This also covers the add in negative
  index normalization. Floating endpoint sums use the original formula.
* **Reads.** A raw address, or equality of all bounds in a start tuple
  or gather vector, fixes a projection for that execution. Apply the
  original primitive to both data endpoints with the same address.
  For a range, every returned element is bounded by the least lower
  and greatest upper over the data and any finite fill. Dummy addresses
  for discarded branches never determine a range bound. For one
  tracked start or a one-component gather, union the live choices.
  Gather batch axes correspond to the non-offset output axes in order,
  so insert singleton axes at the offset dimensions for the mask.
  Multiple starts or vector components use public boxes without pairing.
* **Replacement.** One window or promised disjoint writes at a fixed
  address permit endpoint replacement. Otherwise scatter identical hit
  bits, lower minima and upper maxima using the same window mapping
  and mode. The maximum lower seed cannot lower a hit minimum, and the
  minimum upper seed cannot raise a hit maximum. Thus any winning
  write is covered. A miss keeps the original cell. A varying address
  includes the original cell and every update everywhere. For one
  address element take the union over its live slots, using public
  update and base boxes. This covers clipping, drops and collisions
  without relying on execution order or intersecting writers' masks.
* **Reductions.** At raw fixed indices, min and max are monotone in
  every argument and order independent for ordered finite values.
  Floating add retains the endpoint path only for one window or
  promised disjoint updates, where each cell sees at most one monotone
  machine addition. Refuse other interpreted scatter-adds and all
  interval-index reductions. Custom update computations are refused.
  Unregistered scatter-multiply stays unregistered.
* **Erasure.** A coordinatewise union contains each live witness.
  Discarding its provenance permits the Cartesian product of the
  public bounds. No correlation is required for the rules above.
  In particular, a reshape, concatenation, returned Interval pytree,
  or read/write result can lose the labels. A later consumer still
  checks both bounds. Shape decisions are static and value decisions
  use JAX arrays under jit and vmap. The only scenario joins use
  aligned, nonempty masks produced by the interpreter.

The two production patches can be applied separately. Each assumes
its inputs are already sound. In particular scatter alone cannot recover
values excluded by an earlier cast, and reads alone leave the original
scatter risks. The combined tests require both.
