# Focused CPU check

| Run | Git commit | Missed / checked | Failing boxes | Refusals | CPU s |
|---|---|---:|---:|---:|---:|
| Reference | `e8b387f00811f559c276129784816af7800526f4` | 1150/1199 | 20 | 1 | 14.322 |
| Immediate parent | `c7e7cb631050bda1edcb06b47d7b7f4e455ca6f2` | 1150/1199 | 20 | 1 | 11.901 |
| Cast commit | `ef0eb0bb6faf16946722dc80e025ab5b61bc9ee9` | 85/1199 | 22 | 1 | 15.008 |
| Fork | `bad2e4b8dea80829f2a7540b314bf71d44407f2e` | 85/1199 | 22 | 1 | 15.790 |
| Latest | `b3df6cd736d74fdab583c87b74ebcc68369287f0` | 44/1199 | 13 | 1 | 12.401 |
| Fork + rules | `bad2e4b8dea80829f2a7540b314bf71d44407f2e` | 0/1196 | 0 | 2 | 14.493 |

Each row ran in a fresh Python 3.12 process on CPU with JAX/jaxlib 0.8.1,
Equinox 0.13.2, jaxtyping 0.2.38 and NumPy 2.3.5. X64 enabled. Process
CPU time includes imports, enumeration, tracing, compilation and materializing
arrays, excluding child git processes. This is a correctness run. No broad suite.
The harness loads the revision's interval, nif and (when imported) _jaxpr
via git show to skip unrelated package dependencies. It invokes public
jitted natif on boxes and the concrete functions on every input.

Run `python -B review/indices/check.py SHA` from the root, adding
`--corrected` only for the proposal on bad2e4b. Runner, examples and
proposal are respectively 112, 156 and 145 lines at
`0f47e12f38cb54234f5bca9eb0236eeb2e05b1be`.

## Misses by box

B = {0,1}, S = [B,B], T = [B,B,B], F = [[0,1],[1,0]]. All entries vary
independently. Ranges are inclusive, inputs i64 unless marked. Exact boxes
are in examples.py lines 57–74 and 141–156, plus multiply(S). Count an
outcome once if any coordinate escapes. R means refusal, excluded from
the denominator. #22 counts both allowed winners on one input. Excluding
that extra portability outcome, the fork missed 84/1198 CPU outputs and
latest missed 43/1198. The proposal missed 0/1195 CPU outputs and covered
both winners. Pre groups reference and parent, Fork groups cast commit
and fork. All printed bounds agreed within each pair.

| # | Function | Inputs | Outcomes | Pre | Fork | Latest | Proposed |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `wrap` | S, 127..129 | 12 | 12 | 3 | 3 | 0 |
| 2 | `place` | S, 0..2 | 12 | 12 | 7 | 7 | 0 |
| 3 | `place` | S, 2³²−1..2³²+1 | 12 | 8 | 4 | 4 | 0 |
| 4 | `point_wrap` | T | 8 | 8 | 0 | 0 | 0 |
| 5 | `point_place` | T | 8 | 8 | 0 | 0 | 0 |
| 6 | `cast_collision` | S | 4 | 0 | 0 | 0 | 0 |
| 7 | `select_wrap` | T, 127..128 | 16 | 0 | 10 | 10 | 0 |
| 8 | `read` | S, 0..1 | 8 | 0 | 1 | 1 | 0 |
| 9 | `table` | [S], [127..128,0] | 8 | 8 | 6 | 6 | 0 |
| 10 | `rows` | F | 1 | 0 | 1 | 0 | 0 |
| 11 | `bare` | 255..257 | 3 | 3 | 3 | 3 | 0 |
| 12 | `bool_cast` | −1..1 | 3 | 1 | 1 | 0 | 0 |
| 13 | `offset_overflow` | [1,0], i8 126..127 | 2 | 2 | 2 | 2 | 0 |
| 14 | `hidden` | S, 0..256 | 1028 | 1028 | 4 | 4 | 0 |
| 15 | `inactive` | [B,2,B] | 4 | 4 | 0 | 0 | 0 |
| 16 | `no_source` | 0..2 | 3 | 3 | 3 | 0 | 0 |
| 17 | `two_sources` | S, S | 16 | 16 | 16 | 0 | 0 |
| 18 | `unrelated` | S, S | 16 | 16 | 0 | 0 | 0 |
| 19 | `predicate` | S | 4 | 4 | 4 | 0 | 0 |
| 20 | `diagonal` | S | 4 | 4 | 4 | 0 | 0 |
| 21 | `rows` | [[0,1],S] | 4 | 0 | 1 | 0 | 0 |
| 22 | `repeated` | [0,0] | 2 | 1 | 1 | 1 | 0 |
| 23 | `gather_rows` | F | 1 | 0 | 1 | 1 | 0 |
| 24 | `cross` | F | 1 | 1 | 1 | 1 | 0 |
| 25 | `gathered_index` | [S], 0..1 | 8 | 0 | 1 | 1 | 0 |
| 26 | `scatter_index` | S, 1..2 | 8 | 8 | 8 | 0 | 0 |
| 27 | `reduction` | 0..2 | 3 | 3 | 3 | 0 | R |
| 28 | `multiply` | S | 4 | R | R | R | R |

## Attribution

* e8b387f nif.py 981–985 cast public endpoints and dropped choices.
  ef0eb0b 900–917 retains integer slots. The immediate parent comparison
  isolates this change. The new test at test_argmin_selection.py 162–171
  uses -eye outside its [0,1]³ box and only point choices.
* New failures #7,8,10,21,23,25 arise from retained reversed ranges,
  lower-only reads and incompatible masks. #4,5,15,18 improve.
  Nonzero in both Pre and Fork means an inherited failure on that box,
  even where the missed inputs or mechanism changed. #11 wraps without
  metadata, #12 misses interior zero, #13 wraps before a later cast.
* Latest nif.py 137–140,321–325,418–421 guards missing or multi-index
  metadata. It returns an exact fixed result on #10 and unbounded hulls
  on #16,17,19–21,26,27. Lines 845–848 fix #12. The single enumerated
  path and integer endpoint cast (849–856) still fail. #22 is a portable
  ordering risk. #28 has no registered rule. Floating indices would be
  invalid JAX inputs and were excluded.
