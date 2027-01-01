# Conservative index rules for 73c604b

**The CPU run missed 0 of 1,196 checked outcomes across 26 boxes.** Of 28 boxes,
26 were checked, one refused (uncertain scatter-add, 3 inputs) and one
unsupported (unregistered scatter-multiply, 4 inputs). The denominator
includes 1,195 executed outputs plus one extra legal winner for a repeated
write. No declined box counts as a success. This is finite regression
evidence only. It gives no real-arithmetic or whole-model guarantee.

## Apply and test

In a clean checkout at `73c604b`, set `P` to this branch's
`review/safeindex` directory, then run

```sh
git apply --check "$P/reads.patch" "$P/scatter.patch" "$P/tests.patch"
git apply "$P/reads.patch" "$P/scatter.patch" "$P/tests.patch"
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m pytest -q tests/test_safeindex.py tests/test_argmin_selection.py tests/test_inclusion.py
```

Each patch passed its own base check. The combined application in a
private checkout passed the staged whitespace check and matched the
tested tree. Only `immrax/inclusion/nif.py` (+119/−80 reads and casts,
+67/−85 scatter, net +21) and `tests/test_safeindex.py` (+99) change.
Total +285/−165. No loop, staging, dependency, API or evidence edits.

## CPU checks

* Python 3.12, JAX/jaxlib 0.8.1, Equinox 0.13.2, NumPy 2.3.2.
  The three modules above passed 34 tests in 33.62 s. The focused file
  also passed all 10 tests with x64 off in 6.77 s. The private test
  environment used the declared JAX version despite the legacy linrax
  pin. Optional neural components were unavailable.
* Independent enumeration took 15.72 process CPU seconds with x64 on.
  From a private commit of the applied tree, import the unchanged
  `review/indices/check.py` as `c` with its directory on the import path.
  Use the following calls. The function flag enables the refusal and
  precision assertions. The CLI's `--corrected` would install other rules
  and was **not** used. The i64 → i32 conversion before scatter was
  also checked in the traced place program.

```python
nif = c.load("HEAD")
cases = c.ex.cases + [(c.ex.multiply, c.ex.scores)]
counts = [c.check(nif, *case, corrected=True) for case in cases]
```

* Fixed-face contact, CPU x64. Use the raw-selected contact calculation
  in `tests/test_argmin_selection.py` with raw int32 axis 0 in place of
  face selection. Read the coordinate and sign, set the unit normal and
  project onto the signed half-size 0.5. On the box
  [(.39,.19,.045), (.41,.21,.055)] both versions gave exactly
  [(.39,1,1,0,0,.5,.19,.045), (.41,1,1,0,0,.5,.21,.055)].
  First synchronized natif call including compilation was 106.25 ms
  base and 168.01 ms patched. Warm median per call over seven blocks
  of 1,000 synchronized calls was 10.41 µs base and 12.28 µs patched.
  These are single-session timings including dispatch.

## Production boundary

In the base interpreter, raw Jaxpr addresses are fixed per execution.
Argmin/max labels start as points. An interval offset, undecided select
or interval-valued lookup can introduce width inside a slot. The old
read used only the lower address, scatter paired endpoints with different
addresses, and integer conversion could wrap and erase slots. Source
identity alone proves neither a point nor a joint row choice.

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

## Limits

Uncertain reads from empty data, nonfinite or missing fills and unknown
uncertain gather modes are refused. The point test is dynamic, so these
static refusals include singleton Interval indices. Fixed raw operations
still require defined finite results. Broad hulls can include unreachable
cells or values. Slot work grows with the candidate count. Invalid JAX
promises, malformed masks, earlier losses in other arithmetic (including
subtraction or multiplication overflow), general integer select, predicate
hints and control flow remain outside the proof. Equations without any
Interval input bypass this interpreter's rules, including all-raw duplicate
writes. Reject failures and validate upstream enclosures before certification.
