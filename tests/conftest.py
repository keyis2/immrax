"""Construct all fixtures in the same precision as the polynomial tests."""

import jax

jax.config.update("jax_enable_x64", True)
