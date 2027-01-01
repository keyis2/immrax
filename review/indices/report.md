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
