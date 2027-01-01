# Conservative index rules for 73c604b

## Plan and boundary

1. Patch only natural inclusion rules in `immrax/inclusion/nif.py` and focused tests.
   In this base, raw Jaxpr operands are fixed per execution. Argmin/max
   produces point labels per live slot (first winner on ties), but each
   reduced row can have a different winner. Keep joint scenarios only for
   a single winner. Broadcast preserves points. Add with a box, undecided
   select, or reading an interval table can turn a slot into a range.
   Cast currently binds just the public endpoints and loses slots, as do
   reshape/concatenate and the two-leaf Interval pytree across transforms.
   Neither source identity nor absent metadata proves equality.
2. Bound integer casts and offset overflow before the consumer. At gather
   and dynamic slice, use actual JAX binds for fixed indices, check whole
   addresses before relying on points and use a data hull for uncertainty.
   Account for fill or decline. Never infer a row mask from output shape.
3. Deliver replacement scatter separately. Cover untouched cells and
   every collision winner, declining unproved arithmetic updates. Keep
   fixed operations precise. No loop, staging, or floating arithmetic changes.
4. Add standalone interpreted regressions, prove the rules and state
   assumptions. Invalid JAX promises, nonfinite fills for uncertain reads,
   unsupported update computations and upstream unsound arithmetic are
   outside the target.
5. Apply the patches in a clean private checkout, run CPU enumeration
   without the proposed overrides and time a fixed contact case.
