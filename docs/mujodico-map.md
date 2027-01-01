# Reachability from the robot programs

`git diff --numstat origin/main e8b387f00811` gives +14717 / −167.
Library rows below are relative to `immrax/inclusion` with .py omitted.
Tests use the stem after `tests/test_`. Coverage here means relevant test
files from source inspection, not measured branch coverage. Roots include
methods on the requested types, all registry assignments (including decorators),
nested jaxprs, optional reductions and public imports inherited from main.

| File | + / − | Reached and relevant tests |
|---|---:|---|
| .gitignore |1/0| no |
| .gitmodules |2/1| no |
| immrax/_vendor/jax_verify |1/1| no, optional neural features |
| docs/source/modules/inclusion.rst |28/0| no, affine only |
| pyproject.toml |9/3| JAX jit primitive and compatible Equinox, import prerequisite |
| __init__ |190/38| subset of exports, all import tests |
| affine |1617/0| no, affine_bound_operations, affine_inclusion |
| affine_source_plane_experimental |30/0| no, affine_source_plane_experimental |
| aif |2575/0| no, affine_inclusion, affine_composition_custom_if, aif_multiplication_experimental |
| custom_if |101/37| interval dispatch, parameters and JVP, affine_composition_custom_if, polynomial, argmin_selection |
| interval |46/0| base class yes, extra convenience methods unused, affine_bound_operations |
| interval_arithmetic |199/0| no, no dedicated tests |
| nif |1018/87| all final registrations, inclusion, argmin_selection, polynomial, cubic_spline. No targeted loop or solve tests |
| paired_quadratic |627/0| endpoints, validity and arithmetic, paired_quadratic. Normalized seed only a fixture |
| paired_quadratic_selfmap |143/0| no, paired_quadratic_selfmap |
| paired_quadratic_transform |459/0| pqif and local extensions, paired_quadratic |
| quadratic_polynomial |590/0| ranges, products and reductions, paired_quadratic. Seed only a fixture |
| selection |316/0| argmin_select registers both natural and Taylor rules, argmin_selection |
| taylor |2153/0| seed, rules, composition and range, taylor_model_experimental, taylor_abs, taylor_integer_pow_negative_two, argmin_selection. Source manipulation, affine export and endpoint products unused |

| Test stem | + | Disposition |
|---|---:|---|
| affine_bound_operations |425| remove |
| affine_composition_custom_if |261| keep natural case |
| affine_inclusion |483| remove |
| affine_source_plane_experimental |46| remove |
| aif_multiplication_experimental |152| remove |
| argmin_selection |166| keep non-affine |
| inclusion |60| keep argmin/max |
| paired_quadratic |1076| keep core |
| paired_quadratic_selfmap |153| remove |
| taylor_abs |217| keep |
| taylor_endpoint_product |468| remove |
| taylor_integer_pow_negative_two |272| keep |
| taylor_model_experimental |833| keep core |
