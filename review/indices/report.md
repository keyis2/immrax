# Are all destinations enclosed?

**No. Block verification use.** Even ordered, finite output can exclude a
concrete execution. The fork missed 84 of 1,198 concrete CPU outputs. The latest candidate
missed 43. Both also exclude a legal repeated-write outcome. The proposal
covered 1,195 CPU outputs and both winners, declining scatter-add and
leaving scatter-multiply unsupported. See [per-box results and domains](results.md).

| Run | Git commit | Missed / checked | Failing boxes | Refusals | CPU s |
|---|---|---:|---:|---:|---:|
| Reference | `e8b387f00811f559c276129784816af7800526f4` | 1150/1199 | 20 | 1 | 14.322 |
| Immediate parent | `c7e7cb631050bda1edcb06b47d7b7f4e455ca6f2` | 1150/1199 | 20 | 1 | 11.901 |
| Cast commit | `ef0eb0bb6faf16946722dc80e025ab5b61bc9ee9` | 85/1199 | 22 | 1 | 15.008 |
| Fork | `bad2e4b8dea80829f2a7540b314bf71d44407f2e` | 85/1199 | 22 | 1 | 15.790 |
| Latest | `b3df6cd736d74fdab583c87b74ebcc68369287f0` | 44/1199 | 13 | 1 | 12.401 |
| Fork + rules | `bad2e4b8dea80829f2a7540b314bf71d44407f2e` | 0/1196 | 0 | 2 | 14.493 |

CPU seconds include tracing and enumeration. Counts include the extra
legal winner and exclude refusals.

For the fork, run `python review/indices/check.py bad2e4b` and repeat with
`--corrected`. Supply any listed SHA for a standalone comparison.

## Three witnesses

* For binary scores s and k in {0,1,2}, write 1 to argmin(s)+k in four
  zeros. X64 traces i64 argmin → add → lt/add/select_n for negatives →
  i32 cast → broadcast → scatter. The check asserts the implicit cast.
  Choice 0 has address [0,2], choice 1 has [1,3]. Lower writes at 0,1
  and upper at 2,3 yield upper [0,0,1,1]. Seven of twelve outputs escape.
  Near 2³², drop mode still writes cell zero after the actual i32 cast.
* With k in [0,256], an explicit uint8 cast maps **both** ends of
  [i,i+256] to i. Cell 2 looks unreachable but four inputs write it.
  Distinct point choices that collide are safe if both updates survive
  (`cast_collision`). Repeated simultaneous writes are different. Either
  writer can win, even at a fixed address. CPU chose 2 in `repeated`.
* In `select_wrap` the original hull [-128,383] happened to cast to the
  full int8 range. With ef0eb0b choice 0 casts [127,128] to [127,-128].
  Selecting that choice or zero using the same argmin now yields [0,0],
  missing 10/16. No invalid indices or overflow in addition
  are needed. See also `wrap` with k in [127,129], an inherited miss.

## What a scenario guarantees

Every concrete value needs a live enclosing slot. Zipping operands needs
one common witness for all coordinates consumed together. Neither a point
nor that common witness follows from source identity. Lines below are in
`immrax/inclusion/nif.py` on bad2e4b, covering all builders.

* 168–207 hull lower and upper separately, skip masked slots and fall back
  to slot zero on an empty mask. Plain intervals lift unchanged.
  210–279 extrema start as points (strict against earlier competitors,
  weak against later, all live on NaN endpoints). A batch shares one token
  despite independent winners. 290–307 broadcast preserves slots.
* 601–641 add sums endpoints and intersects matching masks. A plain
  offset introduces width. Different sources drop choices (`two_sources`).
  Two broadcasts of the same vector can mix rows (`cross`). Sub, neg and
  mul generally lose choices (644–699). Arithmetic can itself wrap.
* 310–385 slice/gather use lower choice addresses for both data endpoints.
  A range loses reads (`read`, `gathered_index`), an interval table creates
  ranges (`table`). Other starts may be fixed at lower or use endpoint
  fallback. Gather can broadcast row masks onto columns (`gather_rows`).
* 718–829 ordered comparisons may yield [False,True]. Equality, logical
  ops and bool casts drop choices. True-domain and source IDs separately
  inform multiplication. 870–921 boolean select intersects matching masks,
  hulls undecided branches and drops mixed sources. General select loses
  choices. 831–848 casts integer slot endpoints without proving order.
* 388–470 scatter pairs each bound with its own address. Even fixed
  destinations can produce ranges from updates or base (`scatter_index`).
  Unrelated data reuse public hulls (`unrelated`). Intersecting every
  position’s mask loses independent writes even with partial overlap
  (`rows`). Fixed winners [0,1] leave no common slot, so slot zero writes
  [0,0]. Without metadata, endpoint fallback misses choices after
  predicate casts, concatenation or independent add. Reduction scatter
  uses separate passthrough rules (481–483).

## Proposed correction and proof

`correction.rules(nif)` returns isolated overrides. For each active integer
slot, or a plain interval, cast singletons exactly. A wholly representable
range preserves order. Otherwise use the full destination dtype (20–61).
Integer to bool checks zero. For same-dtype add, endpoint wrap moves
opposite the addend's sign. If both extremes fit so do all intermediate
sums. Otherwise widen except for exact point sums (33–40, 63–75).

Forget batched tokens before rows can be zipped. Bound uncertain reads by
all data and any finite fill (77–94). For flat replacement, include every
update whose live ranges contain the cell. Keep old data unless some write
always targets it. This covers every possible winner, including drops and
conflicts. Other layouts/modes include old data and every update everywhere
(96–129). No correlation is claimed on return. Reduction scatter declines.
This trades precision and space for containment. A cast fix alone leaves
the consumers unsound.

**Downstream contract.** Require sound ordered input and intermediate bounds,
nonempty aligned masks, valid shapes/dtypes and index promises, defined
finite values and proved arithmetic. On the unpatched path also require a
single joint witness, point addresses in every live slot (fixed if metadata
is lost), safe conversions and normalization, correct mask layout and
disjoint writes or identical winning values. Reject refusals. The proposed
rules assume ordinary JAX index sizes, nonempty read tables and valid
incoming hulls. They cannot recover earlier losses in other arithmetic,
predicate hints, general integer select or control flow.
