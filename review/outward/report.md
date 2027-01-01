# Arithmetic review

**Defer certification.** The three refactors remove no active ULP pad.
Two introduce observable regressions. The worst failure sampled, a
reversed paired cosine interval with `valid=True`, predates all three.

| Change | Decision |
|---|---|
| `0bd854fe11f67dde4e618aa3f1fbbd98fd475575` | **Defer** the unrestricted point shortcut. Accept homogeneous finite real scaling and reuse of ranges, sin/cos derivatives and atan quotients (`taylor.py:408–481,494–534,705–717,1233–1255`). |
| `9c08b0fcddfedeef563f93b08f7705355a6f9238` | **Accept** the shared staged ranges, interval product and square, static masks and factor reuse as real algebra (`taylor.py:55,352–359` and polynomial kernels below). No bitwise equivalence claim. |
| `03646dda4a09d5bf9d8a7c0633e90ba4450efe88` | **Accept** direct cosine and real classification. **Defer** the vectorized natural rule as shipped due to lost subnormals (`nif.py:1089–1121`). |
| Later single-source optimization `fc22c51` | **Accept** real extrema. **Defer** an outward claim. The new stationary value can round inward. |
| Inherited paired trig and general FP arithmetic | **Defer** for certificates. The local repairs below have explicit assumptions. |

## Reproduction and results

```sh
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -B review/outward/check.py 9401d31
```

From repository root with the declared inclusion dependencies. The script
reads only the chosen commit's inclusion package via a temporary archive
under the review directory. It skips the unrelated top-level imports.
Process CPU seconds include staging, execution and the integer oracle,
excluding initial imports and child Git time.

| Source | CPU seconds | Coverage |
|---|---:|---|
| Baseline `31c9d2766f2bf97e1f8c7e0fa817aab853055686` | 33.131 | Legacy trig points, dot and polynomial checks before adding guards |
| Start `bad2e4b8dea80829f2a7540b314bf71d44407f2e` | 54.712 | Default run including guards |
| Read-only `origin/codex/certexp-immraxclean` at `9401d31a5b8aec94e3bb9f15666ae90cc6b1b226` | 51.985 | Final run including guards and vertex, [raw output](results.txt) |

The final run on JAX/jaxlib 0.8.1 and NumPy 2.3.5 found 948 natural
and 940 paired rows with at least one inward endpoint across sine and
cosine. Guarded natural and constant-pair checks had **zero resolved
inward misses**. Sixteen nonconstant end fibers and invalid flags also
passed. Both guarded mixed dots matched the old lift. These are samples,
with no user tolerance applied. They do not prove backend soundness.

## Contract and allowances

Lines refer to `immrax/inclusion/` at the start unless marked otherwise.

* **Natural** (`interval.py:10–26,139–170`, `nif.py:35–115,601–700,1013–1086`).
  Enclose the image of an ordered real box componentwise. The helper checks
  shape and dtype, the caller owns order. Trace on lower endpoints. Actual
  intervals dispatch to rules, points bind normally, absent rules raise.
* **Taylor** (`taylor.py:1–36,107–144,242–313,333–359,1378–1476`).
  Each shared source z in the unit box needs its own enclosure
  P(z)+R, P=c+a·z+zᵀAz/2 with one source-independent interval R.
  A global test misses wrong fibers. Only seed dimension is checked.
  Invalid seeds poison. Some domains use interval fallbacks or top
  (zero polynomial, unbounded R). Partial registry, positional models,
  flat output. Trig expands at c with global third derivative range [−1,1].
* **Paired** (`paired_quadratic.py:1–53,156–228,263–313`,
  `paired_quadratic_transform.py:1–15,182–219,377–455`).
  L(z) ≤ value ≤ U(z) on common sources, no R. Callers own direct input
  order and require all valid. Floating intervals embed with finite/order
  checks. Internal rules own order. Check output finiteness separately.
  Nonnegative range margin for U−L suffices for real order, a negative
  margin can be inconclusive. Neither proves containment. `_finish`
  poisons failed premises and leaves valid endpoints unshifted. Dot has
  separate mask relaxation, fused products and contributor validity.
  Unsupported live operations raise, with local extensions and no Taylor fallback.

No active `nextafter`, epsilon budget or rounding switch appears in the reviewed paths. Analytic shifts, R,
domain guards and the slope observation at `taylor.py:1008–1050` cover
different concerns. The latest `docs/mujodico-audit.md:7–30,55–59,94–100`
assumes finite ordered inputs, supported domains and exact coefficients.
It excludes general top composition, rejects NaN, reversed or invalid
results and leaves custom rules to callers. Its 1e−13 sampling tolerance
gives no arithmetic allowance. Private caller inflation is unknown.

The explicit one-neighbor interval
helpers (including intermediate matrix products and sums) lost their
expansions in `fab977a`. Even their old docs distinguished ordinary
natural evaluation. The conditional two-step upper constant order repair
in `69a8f95` became opt-in in `f8e4086` and disappeared in `c8d06bb`.
The nonzero correction lift radius guard (default two upward steps) went
away with the self-map in `46a768f`. None was active at the baseline.

## Sine and cosine

The natural rules move to `nif.py:1107–1136` on the comparison ref.
Paired trig independently uses rounded floor/ceil quotients, midpoint
direction and curvature (`paired_quadratic.py:518–587`).

**Real proof.** For ordered inputs derivative zeros alternate max/min
every π. For noncritical endpoints with width w < 2π, unlike signs
give one extremum (+ to − is a maximum). Equal signs give zero for
w ≤ π and two beyond π. A critical endpoint already supplies its value.
Assigning derivative zero to + counts a boundary crossing only on one
side. The next interior extremum requires w > π, when either the sign
change or both flags cover it. At w=π two critical endpoints supply
both values. Width zero needs only its endpoint, w ≥ 2π the full hull.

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

**Oracle.** `oracle.py` converts exact integer ratios at scale S=2³⁴⁵⁶.
π/2 = 8 atan(1/5) − 2 atan(1/239), computed with 1100 extra bits.
Each series uses <2048 terms losing <1 unit each by flooring, plus
<1 for the alternating tail. Even a quadrant index up to 2¹⁰²⁴
leaves <2 units at scale S after reduction and flooring. The asserted
separation certifies the sign of the residual and the grid index.
On |r|<1 each trig recurrence term loses <2 units by induction
(previous error divided by i plus <1). With <1024 terms, tail <4,
and derivative bound 1, the reference uncertainty is below 2¹⁶/S.

**CPU observations.** `trig.py` uses the public transforms and probes
the actual classifier with zero endpoint payload to expose its flags.
For each function, 1,138 finite rows (including repeats) cover ±0,
subnormals, endpoints and their neighbors around multiples of π/2,
half and full periods, signed large offsets through exponent 1023 and
overflowing subtraction. Six nonfinite rows per function returned the
full hull. Sine preserved point zero signs and gave [−0,+0] for mixed
zeros. Cosine gave [1,1]. These are sampled results at the start and final comparison ref.

| Cause isolated | Witness and observation |
|---|---|
| Endpoint function | At [1,1] sine gives both ends `0x1.aed548f090ceep-1`, error −1.7768450929e−18, cosine `0x1.14a280fb5068cp-1`, +4.7609546126e−17. Neither singleton encloses its real value. Worst absolute endpoint and natural inward error 5.5160749989e−17 at sine of `0x1.000000000000ap+54` returning −0.9273228319288392. |
| Phase shift removed | At 2⁵³ legacy cosine returns −0.1272965508935216 (error +0.4012152335195671). Direct cosine returns −0.5285117844130887 (error +3.5407039617e−17). The rounded shift was 2 radians. |
| Classification with ideal endpoints | Write d = 2⁻¹⁰⁷⁴. On [−d,d], cosine's −sin(d) compares nonnegative on this CPU. Neither flag fires, omitting 1 by 1−cos(d) ≈ 1.2205043120e−647. Rounded cosines already give 1. Seven inward cases, no resolved normal-input misses. Largest extra coverage 5.1721169128e−32 for cosine on [`0x1.921fb54442d19p+1`, `0x1.2d97c7f3321d2p+3`] where both flags fire. |
| Combining endpoints | At [d,d], raw sin and the previous rule return d. New min/max return [0,0], missing sin(d) ≈ 4.9406564584e−324. Twelve inward cases against min/max of raw results. This is a change even against floating endpoints. |
| Inherited paired decision | At [2⁵³,2⁵³+2] sine returns [−0.1272965508935216,−0.848925964814655], valid, while the true minimum is −1. Worst cosine on [9007199254741016,9007199254741018] gives [0.3054511828857493,−0.9929525887599969], valid, true minimum −1, miss 1.3054511829. Thirteen reversed pairs. Rounded sector quotients can agree across an extremum and the midpoint can round to a boundary. The width-overflow pair failed its finite margin check as expected. |

## Taylor dot and shared kernels

**Derivation.** `taylor.py:1233–1255,1357,1378–1423`. Without a model
bind directly (no dedicated two-Interval dot). Move listed batch then
contraction axes to the front (1194–1204). Insert singleton free axes to
broadcast [batch, contract, left free, right free]. Source axes stay
trailing. Multiply first, then sum just the contraction block separately
for c, each vmapped coefficient and both R endpoints (1053–1080,
1183–1191). No contraction means no sum. No sequential order or native
dot reduction tree is guaranteed. Only dimension numbers are consumed.
Both revisions gave FP32 models and FP64 points when FP32 inputs
requested FP64 accumulation.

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
Scale R in order for s ≥ 0, reverse it otherwise (70–75,393–405).
The point cast uses `result_type(value,float)` like the usual lift
(242–258). An Interval, even degenerate or a converted uncertain mask,
is abstract. Promote it via midpoint and endpoint residuals
(304–313,1258–1274). Source mismatches still raise.

**Concrete checks** in `products.py` on baseline and proposal, exact
comparisons with no tolerance.

* For (c,a,A,R) = (2,1,−2,[−1,2]) and (−3,2,2,[−2,1]), the result is
  (−6,1,14,[−24,13]). For the two-row model with c=(2,−3), a=(1,−2),
  A=(−2,4), R=([−1,2],[3,5]), dot with (−2,3) on either side gives
  (−13,−8,16,[5,17]). A comparison mask on the box [−2,2] × [1,3]
  gives 2 + z₁ + z₂ + [−1,1]. Two permuted batch axes with two
  contractions and a separate outer product matched independent exact
  small integer contractions. Paired row validity reduced to [true,false].
* **New dtype discrepancy.** The constructor checks shapes only.
  Take FP64 c=(1,1), FP32 a=(1,2⁻²⁴)ᵀ, zero FP32 Q,R, raw FP32
  s=(1,1). Run `tmif` on `lax.dot_general` contracting axis zero.
  Old `taylor.py:1285–1300` lifts s. Adding its zero linear term times
  c promotes each product to FP64 **before** summing, giving
  1.0000000596046448. The shortcut sums in FP32 and returns 1.
  At z=1 the upper fiber is 3, short by 5.960464477539063e−8.
  Homogeneous FP64 seeds avoid this promotion difference.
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
  zero times infinity. Invalid seeds remain poisoned.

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

**Later change.** `9401d31`, `quadratic_polynomial.py:239–262`, adds
one-source extrema. For c+lt+qt²/2 the endpoints give c+q/2±|l|.
Only |q|>|l| needs the interior vertex t=−l/q. For c=0, l=1, q=3,
the old lower bound −1 becomes −0.16666666666666666, above −1/6
by 9.2518585385e−18. The guarded lower bound was −0.16666666666666677.
The original Taylor multiply and square reuse termwise components
even where `polynomial_range` now uses this tighter rule. That can
affect width without omitting a term.

## Standalone corrections and limits

`correction.py` matches the rule signatures. The check uses a local
paired registry extension and calls the other guards directly. No
global registration, precision, reduction policy or rejection change.

* **9–37.** Detect subnormals by magnitude bits. Include ±smallest
  normal for sine since |sin(t)| ≤ |t|. For cosine include 1, with
  its lower neighbor covering the endpoint by 1−cos(t) ≤ t²/2.
  Elsewhere allow one neighbor outward, clamped at ±1. This suffices
  by monotonicity of min/max **if** endpoints are faithfully evaluated,
  no further nonzero values flush to zero and derivative signs are
  reliable. JAX supplies no such guarantee here.
* **40–75.** Use the derivative test globally and for curvature.
  Strict equal signs below π establish direction. The integral remainder
  lies in −f(range) times half the squared displacement, swapping square
  bounds for negative factors. Single polynomials can keep that envelope
  across critical points. Other critical cases and constant pairs use
  the hull. Retain validity and poisoning. This assumes correct singleton
  detection and enclosing polynomial operations. Curvature coefficient
  roundoff remains open.
* **78–85.** Restore the original lift for heterogeneous leaves on
  either side, hence the original product and sum types. All other
  dispatch is unchanged. This adds no general dot error budget.
* **88–100.** For the new nonzero vertex, bound (|l|/|q|)·½·|l|
  upward after each monotone operation. Use an upward sum or a negated
  upward difference for the final bound. A final neighbor alone can fail
  after cancellation. Requires correctly rounded normal arithmetic with
  no overflow, underflow or reassociation across steps. Endpoint sums
  retain their existing limitations.
