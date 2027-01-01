#!/usr/bin/env python3
"""From the repository root run JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -B review/outward/check.py."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
from time import process_time
from types import ModuleType

import jax
import jaxlib
import numpy as np


def git(*args):
    return subprocess.check_output(("git", *args))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ref", nargs="?", default="bad2e4b")
    args = parser.parse_args()
    sha = git("rev-parse", "--verify", "--end-of-options", args.ref + "^{commit}").decode().strip()
    if not jax.config.x64_enabled or jax.default_backend() != "cpu":
        parser.error(__doc__)
    print(sha, "JAX", jax.__version__, "jaxlib", jaxlib.__version__, "CPU x64",
          "numpy", np.__version__, flush=True)
    # Read just this revision's inclusion package via zipimport. Skip unrelated
    # system, control and optional neural imports in the top-level initializer.
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        archive = Path(tmp) / "source.zip"
        archive.write_bytes(git("archive", "--format=zip", sha, "immrax/inclusion"))
        package = ModuleType("immrax")
        package.__path__ = [str(archive / "immrax")]
        sys.modules["immrax"] = package
        import trig
        import products
        trig.check()
        products.taylor()
        products.quadratic()


if __name__ == "__main__":
    start = process_time()
    main()
    print(f"process CPU seconds {process_time() - start:.3f}")
