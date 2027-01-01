# Enclosure audit

Run `python -m benchmarks.audit` for the registry inventory and failing examples,
`python -m benchmarks.enclosures` for the width study and
`python -m pytest tests/test_mujodico_bounds.py tests/test_argmin_selection.py`
for corrected cases. This is a source review with counterexamples and sampling.
The private proof programs and any rounding layer they install were unavailable.

## Contract used for the review

**No universal FP64 guarantee.** There is no directed rounding implementation or
rounding switch in the starting inclusion code. Even natural addition on
[1,1] + [2⁻⁵³,2⁻⁵³] returns [1,1] under round-to-nearest. For the real sum
the upper bound is short by 2⁻⁵³. Results below refer to real arithmetic,
ordered finite endpoints, valid shapes, supported real domains, no integer
overflow and exact coefficients. They include zero-width boxes. In FP64 every
arithmetic row needs additional error accounting, including dot/reduction
order, fused operations, approximation errors and decisions near zero.
Exact copies, permutations, comparisons of finite values and Boolean logic do
not themselves require floating arithmetic.

N = natural, T = Taylor, P = paired. T and P require one common source box.
P additionally assumes ordered input polynomials and valid flags. T keeps a
whole interval remainder per output. T/P have no general infinite-coefficient
semantics. A top interval may be useful as a final answer but need not
survive composition. Never certify a NaN, a reversed box or an invalid pair.
A finite `pair_status` alone does not prove order. Its range test is sufficient
in real arithmetic and can be inconclusive. Unlisted custom rules are caller
obligations. The tables cover the built-in registries at inclusion import
(N 68, T 46, P 40), plus P's interpreter-level jit and scan.

## Failures that remain

| Small case | Consequence |
|---|---|
| N 0 / [−1,1], [0,∞] × 0 | NaN endpoints from 0 × ∞, even though all defined finite products are zero. Same hazard in interval dots and polynomial remainders. |
| N tan([π,π]) | Reducing by the floating value of π gives [0,0]. The JAX point result is about −1.22e−16. Pole detection near a rounded multiple also needs review. |
| N [NaN,1] > 0 | A NaN is not an ordered endpoint. Comparisons can mask it instead of rejecting the input. NaN is not a supported empty-set convention. |
| N integer [2,2] & 2 | Logical AND gives True instead of integer 2. Boolean rules are for predicates only. Integer narrowing and overflow can wrap. |
| T seed [1e308,1e308] | The midpoint addition overflows to infinity despite finite inputs. NaN or infinite seed endpoints instead poison the seed. |
| P reciprocal of constant 1e200 | Squaring the denominator overflows. The tangent and chord give [2e−200,0] with valid still true. Check endpoint order and arithmetic scale before certification. |
| N/T/P narrowing polynomial or interval values | Casting coefficients separately need not enclose rounding of the represented value. An integer interval [127,128] cast to int8 can reverse endpoints. |

## Rules by argument

Each row gives the finite-domain argument or a restriction. Infinite and NaN
exceptions are in the row or the common contract above. No status here
covers arbitrary invalid JAX operands.

| Primitives | Review |
|---|---|
| copy, reshape, slice, squeeze, transpose, split, concatenate, broadcast_in_dim, stop_gradient, N iota and pad | Value-axis rearrangements, copies or point generation. Preserve ordered infinite endpoints when copied, propagate NaNs. Source axes must stay trailing. |
| gather, dynamic_slice, scatter, scatter-add, N scatter-min/max | Point in-bounds indexing selects entries. Add/min/max updates are monotone, with P validity reduced over contributors. Replacement requires unique destinations for a deterministic coefficient result. T/P require point indices where supported. N widens unknown indices and enumerates retained arg-extrema. Correlation is limited to one scenario source. General batched masks, fill modes, duplicate writes and multiple simultaneous choices are not certified. |
| N argmin, argmax, N/T argmin_select_p | Strict comparison against earlier best competitors and weak comparison against later ones includes all possible first winners, including point ties. NaN scores conservatively admit all candidates. T subtracts common feasible coefficients and hulls the residuals. |
| add, add_any, sub, neg, reduce_sum | Endpoint sums, reversed negation, coefficient linearity. Opposite infinities can produce NaN. No integer wrap protection. |
| mul, dot_general | N corner products and sums, with the same-variable square exception and predicate-domain intersection for masks. T retains all terms through degree two plus cubic, quartic and remainder interactions. P bounds center products and inherited half-widths, including width × width. Fused dot only cancels signed polynomial terms. Chebyshev shifts use bounded residual basis functions. Extreme products and nondefault accumulation dtypes need separate analysis. |
| square, integer_pow, pow | N parity and zero tests, reciprocal for negative powers. General positive-base extrema at corners via exponent × log(base). Unsupported negative bases may return top. T supports 0,1,2,−2 and scalar power on a positive expansion segment, with reflection for −2 and fallbacks. P supports integer 0,1,2. Zero touching a pole gives top or invalid where guarded. |
| div, reciprocal | Fixed-sign reciprocal is decreasing. N uses reversed endpoints, T bounds the third derivative over the entire expansion segment, P uses tangent/chord on opposite endpoints. N crossing gives top before multiplication, T model denominator crossing gives top before composition, P invalidates. Plain zero divisors are unsafe. |
| sin, cos | N endpoints plus extrema from derivative signs, broad boxes use [−1,1]. T second order with third derivative in [−1,1]. P monotone endpoints with signed curvature bounds or a critical-sector hull. Large phases and sector boundaries are precision-sensitive. |
| N exp, tanh, asin, log, log1p, tan, N/T atan | Increasing on their respective domains or a pole-free tangent segment. T atan uses a global third-derivative bound. N log and log1p widen below domain, asin can produce NaNs outside [−1,1]. atan and tanh extend to infinite ends by limits. |
| N/T atan2 | Corners in a quadrant or certified ratio identities. N widens across the branch cut, T uses a sector fallback and exact point special case. Signed zero on the negative axis needs care, since +0 and −0 compare equal. |
| sqrt | N monotone or top below domain. T positive-segment expansion or nonnegative interval fallback including zero. P concave chord below, tangent above, invalid if lower range is negative. |
| abs, max, min, N reduce_min/max | N endpoints with zero for abs crossings, monotone extrema otherwise. T secant and ReLU residuals, P ordered endpoint ReLU relaxations. Exact fixed signs. Infinite crossings can break polynomial operations even with special branches for some infinities. |
| lt, le, gt, ge, eq, ne, N lt_to | Disjointness and singleton equality or difference signs. P unknown on invalid comparisons. N lt_to uses ordinary less-than, which misses total ordering of signed zeros. Infinity subtraction and NaN comparisons can invalidate polynomial decisions. |
| and, or, not, reduce_and/or, convert_element_type, select_n | Boolean endpoint logic with negation reversal. A zero-containing non-singleton can convert to either Boolean. Fixed choices select directly, uncertain choices use hulls. Requires in-range integer selectors and order-preserving numeric casts. |
| jit, scan, N while and cond | Composition if each nested rule is sound. Scan preserves order and peels carry transitions. Mixed while exit widens all results. Cond hulls feasible branches. Termination, effects and arbitrary custom registry side effects are outside the argument. |
| N cholesky, triangular_solve | Column factorization and substitution for real unbatched SPD matrices and nonsingular triangular factors. Requires positive interval pivots and nonzero diagonal bounds. No verified general inverse. N inv on a 1×1 identity refuses lu. |
| N debug_callback | Effect only. Endpoint calls cannot certify arbitrary callback behavior. |

## Corrected counterexamples

For x in [−1,1], cond(x>0,1,0) returned only 0. For x in [0,1],
while x<1 increment x returned [0,1], missing 1.5. Atan2([−1,1],−1)
missed π. Sqrt and log on [−1,1] and log1p on [−2,0] used −∞ for
both bounds. Casting [−1,1] to bool missed False. Reading [0,1,0] at
index [0,2] missed 1. FP64 argmin scatter lost possible writes when JAX
narrowed indices to int32. With two score rows
[[0,1],[1,0]], replacement scatter wrote [1,0] instead of [1,1] because
the rows did not share a winner. The regression tests include these cases.

The registered asin rule called a nonexistent lax.arcsin on JAX 0.8.3
even for [0,0]. The replacement uses lax.asin on both endpoints.

### Optional public registrations

These two rules only register on importing the polynomial module or
constructing a spline. They are outside the robot import set. Both public
files are unchanged. Polynomial extremization assumes constant coefficients
and uses numerical roots. With coefficients ([1,2],0) and x=[1,1] it uses
the lower coefficients and returns [1,1], missing 2. Spline partitioning
tests lower ≥ upper for emptiness. Even the linear spline on [0,1] evaluated
at [.5,.5] returns [∞,−∞]. Neither is safe for arbitrary inputs.

## Tightness study

[Width ratios](../benchmarks/widths.csv) divide the component width by the
exact real range width and take the worst component. Run
`python -m benchmarks.enclosures`. For the starting revision copy the same
script alongside the original benchmark as described in the [map](mujodico-map.md).
Each case also checks 201 points with absolute tolerance 1e−13.

For t on each box, sin(π/2 + t) and cos(t) decrease with |t|, and
abs(t), t² and t × t increase with |t|. Clip crosses both stops separated
by .004. The reciprocal 1/(2+t) decreases. The inverse of [[1,t],[t,1]]
has diagonals 1/(1−t²) increasing with |t| and off-diagonals −t/(1−t²)
decreasing in t. The nearest and farthest points from zero and both
endpoints therefore suffice for all reference widths.

Before cleanup the >10% cases included natural repeated product (up to 2×),
Taylor and paired sin, cos and repeated product, and Taylor square and inverse.
The remaining >10% cases are abs (Taylor 1.167×, paired 2×) and clip
(Taylor 3.248×, paired 5×). These relaxations retain source dependence.
Replacing a polynomial by a constant global hull could lose cancellation
in later operations. Division stayed within 1% throughout this grid.
