import jax
import jax.numpy as jnp

from immrax.inclusion.taylor import TaylorModel


def evaluate_polynomial(x: TaylorModel, sources) -> jax.Array:
    """Evaluate the retained polynomial (without the interval remainder)."""

    sources = jnp.asarray(sources)
    return (
        x.constant
        + jnp.einsum("...i,i->...", x.linear, sources)
        + 0.5 * jnp.einsum("...ij,i,j->...", x.quadratic, sources, sources)
    )
