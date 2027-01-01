# Discrete index enclosure review

**Block.** On bad2e4b, run `python review/indices/check.py` with JAX 0.8.1,
Equinox 0.13.2 and jaxtyping. It uses the selected revision's real interval
and public jitted natif via git show, skipping unrelated package imports.
All inputs are in-box. For scores in {0,1}² and integer k in [127,129],
int8(argmin(scores)+k) misses 3/12 points ([-128,-126] vs [-128,127]).
For k in [0,2], writing 1 to that sum in four zeros misses 7/12
(upper [0,0,1,1] vs [1,1,1,1]). Both occurrences use x64.

## Required invariant

For each execution and output coordinate some active choice must bound its
value. Zipping several operands additionally requires a common witnessing
choice for every value used together. Replacing a range by a point requires
equality of its endpoints. A source token alone proves neither property.

All builders in immrax/inclusion/nif.py (bad2e4b lines) follow below.
The relevant cast change in ef0eb0b vs e8b387f is at ef0eb0b:900–915.
The previous rule cast public endpoints and dropped choices. The added test
uses samples from -eye outside [0,1]³ and exercises only point choices.

* 210–279 argmin/max emits point labels, ties favor earlier entries
  (strict against earlier, weak against later, NaN endpoint enables all).
  One object labels even a batch of independent reductions.
* 290–307 broadcast preserves whatever it gets. 198–207 lifts ordinary
  intervals unchanged across choices. 601–636 add intersects matching masks
  and sums endpoints, so even choice 0 can become [127,129]. This requires
  no arithmetic overflow. Different sources drop choices. Sub, neg, mul
  (644–699) generally lose choices. Integer endpoint arithmetic can itself
  wrap before conversion.
* 310–348 dynamic slice and 351–385 gather read only lower choice indices,
  both operand endpoints. Thus an interval table returns ranges, and a
  range address already loses reads. Other starts can be fixed at lower,
  or missing/multiple choices lead to endpoint passthrough. Gather reduces
  the vector mask then broadcasts, which need not track the output axes.
* 718–791 ordered comparisons can give [False,True] per choice. Equality,
  boolean ops and bool casts lose choices (794–848). True-domain/source
  attributes are separate predicate hints for multiplication, not choices.
  870–921 two-case boolean select keeps a common source, intersects masks
  and hulls branches when undecided. Different sources or general select
  lose choices. Even constant branches can give a range.
* 831–848 integer cast maps both choice endpoints, preserving mask and
  token but neither proving singleton nor handling wrap. 168–195 hulls
  lowers and uppers separately, skipping inactive slots and defaulting to
  slot zero if none active. Reversed bounds can survive or hide inside
  a plausible hull.
* 388–470 replacement scatter writes lower data at lower indices and upper
  data at upper indices. A location can be written in just one run or
  neither. Even fixed addresses leave ranges from operands or updates.
  Unrelated data are lifted from their public hulls. All components' masks
  are intersected, which wrongly assumes globally synchronized choices.
  Missing index metadata falls through to endpoint writes.

## Differential examples

`examples.py` supplies complete domains. With x64, the Jaxpr of place
contains i64 argmin → add → lt/add/select_n (negative normalization) →
i32 conversion → broadcast → scatter. The check asserts the implicit cast.
Both e8b387f and ef0eb0b's immediate parent c7e7cb6 give the same counts
on the first 13 boxes. ef0eb0b and bad2e4b agree.

* New misses: select_wrap, read and rows. In select_wrap the old public
  hull [-128,383] casts fortuitously to the full int8 range. Retained
  choice 0 casts [127,128] to [127,-128]. A second select on the same
  index takes that reversed pair or zero. Its hull [0,0] misses 10/16.
  In read, even a lossless cast lets dynamic slice read only 0 and 1,
  missing 2. In rows the two argmins are fixed to [0,1], yet the mask
  intersection is empty. The fallback writes scenario [0,0].
* Improvements: point_wrap crosses the signed boundary with exact choices
  and point_place needs the interior destination. Both now enclose 8/8.
  cast_collision also passes. Mutually exclusive indices 0 and 256
  become the same byte, but both correlated updates must survive.
* Inherited: wrap, place, table, bare, bool_cast and offset_overflow.
  The second place uses explicit drop semantics. The implicit conversion
  turns 2^32 into destination zero, missed even with ordered output.
  Gather of an interval table can hand [127,128] to cast. Plain [255,257]
  wraps to uint8 even without choices. Both ends of [-1,1] are true but
  zero is false. Adding one to int8 [126,127] overflows before any later cast.
* Unsupported is separate. A floating index is invalid JAX input.
  A valid scatter-multiply has no natif rule. Neither establishes a returned
  wrong bound. No claims here depend on an out-of-bounds promise.

## Integration proposal and proof

`python review/indices/check.py bad2e4b --corrected` injects only into
the isolated interpreter. `correction.rules(nif)` returns primitive
overrides. The conversion itself is `cast_bounds` plus its wrapper.
No data-dependent Python branch or host extraction occurs in the rules.

* For each active slot (or the public box), cast a singleton exactly,
  even outside destination range. Otherwise cast endpoints only as a
  bound when the entire input is representable. Else return the full
  destination range. Static dtype comparisons keep thresholds expressible.
  Hull after masking, retaining the source. Integer to bool checks zero.
  For equal-typed addition, a wrapped endpoint moves opposite the addend's
  sign. If neither extreme wraps the mathematical sum fits throughout.
  If one wraps, keep exact point sums, otherwise widen.
* A scalar source witnesses all uses of that label. Forget batched sources
  before independent positions can be zipped. For interval addresses read
  the hull of all table cells (and any finite fill), losing precision but
  covering every lookup. Keep fixed reads. No assumed index monotonicity.
* For each flat destination a real write must pass the masked membership
  test. A write whose every live alternative is exactly that destination
  guarantees overwrite. Otherwise include old data as well. Union all
  possible winning updates using public hulls regardless of token, so
  overlap, drop and arbitrary conflict order are safe. Other layouts/modes
  use old data and every update everywhere. No write result claims a new
  correlation. Reduction scatters explicitly decline.

These are local guarantees on valid input enclosures, not a general
soundness result for natif. Widening an address alone would still feed
endpoint-only consumers. That is why the proposal includes consumers.

## Write contract

* hidden makes each arm's [i,i+256] look like the single byte i.
  Yet address 2 is reachable on four inputs. Equality after conversion
  cannot certify an earlier cast. In scatter_index a first replacement
  writes [1,2] and creates the next uncertain addresses.
* inactive has only winners 0 and 2. Even after widening updates the
  middle cell must stay zero in the focused proposal. unrelated exercises
  independent operand/update data, where public-hull reuse works.
  two_sources loses address metadata at add, predicate at bool conversion,
  diagonal at concatenate. no_source starts without it.
* In rows, masks can overlap without being equal. One fixed 0 and one
  free row admit [0,1] even though only scenario 0 is jointly active.
  cross shows the same error before scatter via two broadcast directions.
  gather_rows broadcasts the mask onto columns instead of rows.
* repeated is one input with two legal final values at cell 0. CPU chose
  2. The additional -1 is a portability check, not an observed CPU miss.
  Point addresses do not imply unique writers. Addition accumulates,
  so the replacement proof cannot justify reduction.

Downstream on the unpatched path must establish valid ordered input and
intermediate bounds, one globally consistent scalar witness (including
any reused updates), nonempty aligned masks, point addresses per live
choice, fixed addresses if metadata is absent, and full coverage of
conversions, normalization and arithmetic with no unproved overflow.
Check index modes, in-bounds promises and sorted/unique promises.
Require disjoint replacement writes or a proven common winner/value.
Exclude unsupported reductions and unverified control flow, NaNs and
unsupported dtype conversions. The proposed scope assumes valid public
hulls and masks on entry, standard equal-dtype integer add, ordered real
or integer data, nonempty read tables and ordinary JAX index sizes. It
does not repair prior losses in other arithmetic, predicate hints,
general integer select or arbitrary transformations. Never accept refusal,
empty feasibility or invalid bounds as a certificate.
