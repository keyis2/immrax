# Arithmetic review

Start and proposal `bad2e4b8dea80829f2a7540b314bf71d44407f2e`. Baseline before
the three changes `31c9d2766f2bf97e1f8c7e0fa817aab853055686`. Line references
below use the proposal, under `immrax/inclusion/`. Scope is the public
library, its docs and its history. No external contact caller is assumed.

## What must be preserved

* **Natural** — `interval.py:10–26,139–170`, `nif.py:35–115,601–700,1013–1086`.
  A box of real values, with a componentwise output hull enclosing the
  image on the supported domain. Tightness and dependency tracking are
  separate issues. The helper checks equal shape and dtype, the bare class
  just stores endpoints. The caller supplies ordered inputs. The lower
  trace checks primitive shapes. Actual interval operands trigger registry
  dispatch, point-only operations bind normally and missing rules raise.
  Endpoint operations and four-corner products use ordinary arithmetic.
  Trig's full hull for nonfinite width is local to that rule.
* **Taylor** — `taylor.py:1–36,107–144,242–313,333–359,1378–1476`. One
  normalized seed, shared by all nonconstant arguments. Only its dimension
  is checked. For **each** source z in the unit box the value must lie in
  P(z) + R, with P = c + a·z + zᵀQz/2 and one interval R independent of z.
  A global range check can miss a wrong fiber. Termwise polynomial bounds
  plus R give the global range. Invalid seed endpoints poison the seed.
  Top is a zero polynomial with unbounded R. Some domain rules fall back
  to intervals or top. There is no general NaN repair. Positional model
  inputs, flat result, a partial registry and live-equation dispatch.
* **Paired** — `paired_quadratic.py:1–53,156–228,263–313` and
  `paired_quadratic_transform.py:1–15,182–219,377–455`. Two ordered
  polynomials L(z) ≤ value ≤ U(z) on the same sources, with no R.
  Direct construction trusts caller order and validity. Floating intervals
  embed as constant endpoints with finite and ordered checks. Internal
  rules own order. Certificate callers require **all** valid. Also inspect
  finiteness separately, including outputs. The termwise lower margin of
  U−L is only a sufficient real order test. A negative margin can be
  inconclusive. Neither status proves containment of the target. Rules
  using `_finish` poison invalid elements and leave valid endpoints
  unshifted. Reductions combine contributing flags. Paired dot has its own
  mask relaxation and fused polynomial products. Unsupported live
  primitives raise, with per-transform extension and no Taylor fallback.

### Outward allowances

No active nextafter, epsilon, directed rounding mode or ULP budget in these
paths. See also `quadratic_polynomial.py:1–7,214–266` and
`taylor.py:58–79,393–451,494–529`. “Exact” scaling and polynomial algebra
describe the real formulas. R, omitted-degree constant shifts, curvature
bounds, hulls, invalid-domain guards and the finite crossing slope argument
in `taylor.py:1008–1050` do not pay for floating evaluation error. No
numerical slack is assumed here. In particular, an outside tolerance or
an unseen caller inflation cannot justify dropping a term.

History explains potential confusion. The explicit one-neighbor interval
helpers (including intermediate matrix products and sums) lost their
expansions in `fab977a`. Even their old docs distinguished ordinary
natural evaluation. The conditional two-step upper constant order repair
in `69a8f95` became opt-in in `f8e4086` and disappeared in `c8d06bb`.
The nonzero correction lift radius guard (default two upward steps) went
away with the self-map in `46a768f`. None was active at the baseline.

### Change map

| Commit | Effect and boundary |
|---|---|
| `0bd854fe11f67dde4e618aa3f1fbbd98fd475575` | Taylor only. Raw dot factors take signed scaling. Product and square reuse component ranges, sin/cos reuse derivatives with global third derivative bound [−1,1], atan2 reuses quotients through atan. See 408–481, 494–534, 705–717, 1233–1255. |
| `9c08b0fcddfedeef563f93b08f7705355a6f9238` | Taylor imports polynomial range, interval product and square. Shared staged components, static triangle, identity reuse and unused range elimination for full quartic reduction. See Taylor 55,352–359 and polynomial 145–155,214–256,293–311,435–475,503–581. Affects paired range consumers too. |
| `03646dda4a09d5bf9d8a7c0633e90ba4450efe88` | Natural sine and cosine only, `nif.py:1089–1121`. Replaces scalar switches and the rounded cosine phase shift. Taylor expands at c. Paired trig uses separate floor/ceil tests, midpoint direction, curvature and singleton logic in `paired_quadratic.py:518–587`. |

The tip also changes traversal and repeated jit calls. Formula equivalence
does not imply identical compiler reduction trees.

## Trig

**Real proof.** For finite l ≤ u, the derivative zeros of either function
are simple, alternate max/min and are π apart. With neither endpoint
critical, the number inside for width w < 2π is 0, 1 or 2. Different
signs mean one (+ to − gives a maximum). Equal signs mean zero for
w ≤ π and two for w > π. A critical endpoint is already evaluated.
Assigning its derivative zero to + counts that boundary crossing on
one side only. With one critical endpoint the next interior crossing
is possible only beyond π, where either a single sign change or both
flags include it. At exactly π with two critical endpoints both values
are supplied. Width zero needs only the endpoint. Width ≥ 2π covers
both. Thus the formulas enclose in reals, including ties. The docstring's
count need not literally hold at boundary zeros.

**Binary64 classification conditional on correct derivative signs.**
Treat ±0 equally. The rounded π is below π, as is its exact double
relative to 2π. Monotone correctly rounded subtraction can trigger
the full hull early, never late. For a missed pair of strict interior
extrema one would need w > π rounding down to the stored π. For
same-sign binary64 endpoints with |l|, |u| ≥ 2 the difference is a
multiple of 2⁻⁵¹, so this is impossible. If the smaller magnitude is
below 2 and w is that close to π, the only possible same-side pair
away from zero is π/2 and 3π/2 (or the reflection). The first double
above 3π/2 exceeds it by more than 7e−16, already too much. Across
zero the adjacent pairs involve ±π and zero or ±π/2. A double
beyond π already exceeds the width threshold. Going strictly beyond
both ±π/2 requires width at least the successor of stored π. If zero
itself is an endpoint, the first double reaching the next extremum
also exceeds stored π. The argument uses binary64 spacing and ordinary
subtraction, with no backend-wide sign guarantee. For ordered unbounded
inputs or a NaN width the negated comparison forces [−1,1]. NaN is
outside the real contract. Reversed endpoints are outside it too.

**Independent reference.** `oracle.py` converts each finite input by its
integer ratio. S = 2³⁴⁵⁶. Compute π/2 by 8 atan(1/5) − 2 atan(1/239)
with 1100 extra binary digits. Each of fewer than 2048 alternating terms
per series loses less than one unit by integer division (nested floors
for positive integer divisors are exact floors). The first omitted term
bounds the tail. Even multiplying the resulting error by a quadrant
index below 2¹⁰²⁴ costs less than one unit at scale S. The reduced
argument thus errs by <2 units after flooring. The asserted nonzero
separation certifies its sign and hence the critical grid index. The
reduced argument has magnitude below one. The sine/cosine term recurrence
loses <1 unit per step, accumulated term error <2 by division by i
after step one. Its first truncated zero leaves a tail of <4 units per
sum. Fewer than 1024 terms and derivative magnitude ≤1 leave ample room
in 2¹⁶/S. Reported positive discrepancies exceed this reference error.
It is a bound on the computation of the oracle, never a tested allowance.

**CPU observations.** `trig.py` uses the public transforms and probes
the actual classifier with zero endpoint payload to expose its flags.
For each function, 1,138 finite rows (including repeats) cover ±0,
subnormals, endpoints and their neighbors around multiples of π/2,
half and full periods, signed large offsets through exponent 1023 and
overflowing subtraction. Six nonfinite rows per function returned the
full hull. Sine preserved point zero signs and gave [−0,+0] for mixed
zeros. Cosine gave [1,1]. These are sampled results on `bad2e4b`.

| Cause isolated | Witness and observation |
|---|---|
| Endpoint function | At [1,1] sine gives both ends `0x1.aed548f090ceep-1`, error −1.7768450929e−18, cosine `0x1.14a280fb5068cp-1`, +4.7609546126e−17. Neither singleton encloses its real value. Worst absolute endpoint and natural inward error 5.5160749989e−17 at sine of `0x1.000000000000ap+54` returning −0.9273228319288392. |
| Phase shift removed | At 2⁵³ legacy cosine returns −0.1272965508935216 (error +0.4012152335195671). Direct cosine returns −0.5285117844130887 (error +3.5407039617e−17). The rounded shift was 2 radians. |
| Classification with ideal endpoints | Write d = 2⁻¹⁰⁷⁴. On [−d,d], cosine's −sin(d) compares nonnegative on this CPU. Neither flag fires, omitting 1 by 1−cos(d) ≈ 1.2205043120e−647. Rounded cosines already give 1. Seven inward cases, no resolved normal-input misses. Largest extra coverage 5.1721169128e−32 for cosine on [`0x1.921fb54442d19p+1`, `0x1.2d97c7f3321d2p+3`] where both flags fire. |
| Combining endpoints | At [d,d], raw sin and the previous rule return d. New min/max return [0,0], missing sin(d) ≈ 4.9406564584e−324. Twelve inward cases against min/max of raw results. This is a change even against floating endpoints. |
| Inherited paired decision | At [2⁵³,2⁵³+2] sine returns [−0.1272965508935216,−0.848925964814655], valid, while the true minimum is −1. Worst cosine on [9007199254741016,9007199254741018] gives [0.3054511828857493,−0.9929525887599969], valid, true minimum −1, miss 1.3054511829. Thirteen reversed pairs. Rounded sector quotients can agree across an extremum and the midpoint can round to a boundary. The width-overflow pair failed its finite margin check as expected. |

No backend trig accuracy bound follows from these observations. An
endpoint error counts even if another selected bound happens to hide it.
The old rules can be replayed with argument `31c9d27`.

## Taylor dot and shared kernels

**Derivation.** `taylor.py:1233–1255` is reached via 1357, 1378–1423.
Without a model it binds the primitive directly (even two control
intervals have no dedicated dot here). Otherwise each operand moves its
listed batch then contraction axes to the front, in paired order
(1194–1204). The untouched value axes keep their order. Singleton insertion
yields [batch, contract, left free, right free] by broadcasting. Trailing
source axes stay trailing. Form individual products first, then
`_reduce_sum` on just the contract block, vmapping primitive sums over
coefficient source axes and summing R endpoints separately
(1053–1080, 1183–1191). No contract axes gives the products directly.
This is neither a promise of sequential accumulation nor of the rounding
tree of a native dot. Actual model paths read only dimension numbers.
Even before these changes, preferred element type and dot precision were
not passed to the multiplies or reductions. FP32 operands requesting
FP64 gave FP64 points and FP32 models on both revisions.

For P = c + L + Q (Q here denotes the half-weighted form), the retained
coefficients are cd, da + cb, dA + cB + abᵀ + baᵀ for inputs (c,a,A)
and (d,b,B). Write J for the second polynomial. `_mul` at 408–451 takes
interval products of the component ranges. The omitted polynomial is
L₁Q₂ + (Q₁L₂ + Q₁Q₂). Add P R₂ + (J R₁ + R₁R₂) to this, with each P
range evaluated as c + (L + Q). Thus **both** crossed terms survive.
The repeated square (454–481) uses 2LQ + Q² and 2P R + R² with dependent
squares. These identities follow by expansion for each common z. They
prove inclusion for finite real operands under enclosing operations.

For a raw point s, J=s and its L,Q,R vanish. Only sP and sR survive.
Scaling by s ≥ 0 preserves the endpoint order, negative s reverses it
(70–75,393–405). For models with coefficients all of the same floating
dtype, ordinary strong point arrays and finite nonexceptional
intermediates, the old extra products were zeros. The new point cast
uses `result_type(value,float)`, matching the usual point lift (242–258).
An Interval is **abstract**, even if degenerate. With a model it is
promoted through midpoint and endpoint residuals (304–313), including
converted uncertain masks (1258–1274). No mask rounding to a point is
justified. Source mismatches still raise.

**Concrete checks** in `products.py` on baseline and proposal, exact
comparisons with no tolerance.

* For (c,a,A,R) = (2,1,−2,[−1,2]) and (−3,2,2,[−2,1]), the result is
  (−6,1,14,[−24,13]). For the two-row model with c=(2,−3), a=(1,−2),
  A=(−2,4), R=([−1,2],[3,5]), dot with (−2,3) on either side gives
  (−13,−8,16,[5,17]). A comparison mask on the box [−2,2] × [1,3]
  gives 2 + z₁ + z₂ + [−1,1]. Two permuted batch axes with two
  contractions and a separate outer product matched independent exact
  small integer contractions. Paired row validity reduced to [true,false].
* **New dtype discrepancy.** Public `TaylorModel` checks shapes only.
  Take FP64 c=(1,1), FP32 a=(1,2⁻²⁴)ᵀ, zero FP32 Q,R, raw FP32
  s=(1,1), one source. Use `tmif` on `lax.dot_general` contracting axis
  zero. Old `taylor.py:1285–1300` lifts s. Adding its zero linear term
  times c promotes the individual products to FP64 **before** summing,
  giving 1.0000000596046448. The shortcut sums in FP32 and returns 1.
  At z=1 the upper fiber is 3, short by 5.960464477539063e−8. Explicitly
  lifting the same point restores the old result. Ordinary homogeneous
  FP64 seeds do not exercise this promotion difference.
* **Inherited FP64 error.** Dot two length-one constants 1+2⁻⁵²,
  one lifted and one raw. The real product exceeds 1+2⁻⁵¹ by 2⁻¹⁰⁴
  (4.9303806576e−32), R stays zero. Duplicate a single normalized
  [−1,1] seed and dot with (1,2⁻⁵³). At z=1 the linear coefficient
  rounds to 1 with zero R, short by 1.1102230246251565e−16. A final
  global hull alone cannot repair a stored fiber.
* ±0 satisfy the nonnegative test. Multiplying a constant model by
  −0 retained a negative zero linear entry where the lifted path added
  +0. Top times ±2 now remains top. Previously the zero point remainder
  times the infinite R made NaNs. Top times either zero still produces
  NaNs. A NaN scale fails the comparison and propagates NaNs anyway.
  Infinite scale on top can give unbounded R but NaN coefficients from
  zero times infinity. Invalid seeds remain poisoned. None of these
  nonfinite products is a finite real-algebra equivalence proof.

**Shared range.** `quadratic_polynomial.py:214–256` still uses
±Σ|aᵢ|, signed sums of Aᵢᵢ/2 (zᵢ² in [0,1]) and one radius
Σᵢ<ⱼ |(Aᵢⱼ+Aⱼᵢ)/2|. The static strict triangle counts each pair once,
including asymmetric storage. Addition is c + (linear + quadratic)
then Taylor adds R. The four corners and dependent square are unchanged.
No omitted pad or term found. Identity reuse at 145–155,291–307 still
adds both cubic directions with diagonal weight 1/2. Skipping component
ranges only for Chebyshev4 is valid because canonical cubic and quartic
reductions supply both shifts and residual radii there (324–407,
453–475,520–552). Other modes retain the component quartic, or the
dependent square at 556–581. Collection intersects radii about the same
retained center. A dyadic grid of 81 source points exercised both product
forms, asymmetric matrices, all policies, square identity reuse and
rejections. Sampling supplements the algebra.

An ordered singleton pair with c=1, a=(2⁻⁵³,0), A=0 already has global
upper 1, short by 2⁻⁵³ at (1,0), on both revisions. This is inherited
addition error. Staging and common subexpressions give no guarantee of
bitwise equality under compiler fusion.

## Standalone corrections and proof limits

`correction.py` contains review-only alternatives with the same rule
signatures. No registry mutations or changes to input precision, reduction
policies, primitive rejection or validity conventions. The paired check
uses the transform's local extension point. The other alternatives are
called directly. Each addresses a particular failure.

* **Lines 9–37.** Use magnitude bits for subnormals. A float comparison
  alone proved unreliable in the compiled vector. For any such t,
  |sin(t)| ≤ |t| < smallest normal. Include that symmetric interval
  so endpoint flushing cannot remove the value. For cosine include 1
  even if the crossing at zero was missed. The neighbor below 1 also
  covers these cosines by 1−cos(t) ≤ t²/2. For other values allow one
  neighbor outward, clamped at ±1. If the endpoint functions return a
  bracketing neighbor of the exact value, no other nonzero results
  collapse to zero and the derivative signs are reliable, this covers
  their errors by monotonicity of min/max. Exact zeros survive. This is
  a conditional extra allowance, **no claim that JAX guarantees faithful
  trig on every backend**.
* **Lines 40–75.** Replace rounded sector quotients in both global and
  local decisions. Strict equal derivative signs and width below π
  establish a monotone sector by the zero spacing proof. Use the
  appropriate endpoint envelopes there. The Taylor integral remainder
  is bounded by −f(range) times the squared displacement divided by
  two, exchanging square endpoints for negative multipliers. A single
  polynomial can keep this envelope across a critical point. Otherwise
  use the global hull, also directly for constant pairs. Route through
  the existing input validity and poisoning logic. This assumes enclosing
  incoming ranges, correct singleton identification and enclosing
  polynomial operations. It does not account for roundoff in nonconstant
  curvature coefficients.
* **Lines 78–85.** If model leaf dtypes differ, restore the original
  point promotion and hence the original product and sum types, on
  either side. This is a static guard, with no forced precision. The
  original dispatch still handles masks, two models and point-only binds.
  Homogeneous products keep the proposal's top behavior. No new error
  budget is claimed for multiplication or summation.
* **Lines 88–100, comparison ref only.** Guard the new nonzero interior
  vertex. With a=|l| the magnitude is (a/|q|)·½·a. These operations are
  monotone on nonnegative operands. One upward neighbor after each
  operation bounds the magnitude under correctly rounded normal arithmetic.
  Round the final sum upward, or negate an upward difference for the lower
  bound. This last step alone would be inadequate after cancellation.
  Ties, linear cases and endpoint evaluations follow the source. This
  local argument excludes underflow, overflow and reassociation across
  the neighbor steps. Ordinary endpoint sums elsewhere remain unguarded.
