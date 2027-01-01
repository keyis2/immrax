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
