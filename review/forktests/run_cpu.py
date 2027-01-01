#!/usr/bin/env python3
"""Run the unmodified retained tests against this interpreter's installed wheel."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python -I run_cpu.py RETAINED_CHECKOUT")
    root = Path(sys.argv[1]).resolve(strict=True)
    package = Path(sysconfig.get_path("purelib")) / "immrax"
    if not (package / "__init__.py").is_file() or package.resolve() != package:
        sys.exit(f"Expected non-editable installation at {package}")
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               JAX_DISABLE_JIT="0", MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTEST_ADDOPTS", None)
    cache = Path(__file__).resolve().parent / ".cache"
    cache.mkdir(exist_ok=True)
    start = time.monotonic()
    failed = False
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp) / "suite"
        shutil.copytree(root / "tests", stage / "tests",
                        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        # The paired import audit opens ../immrax relative to tests.
        (stage / "immrax").symlink_to(package, target_is_directory=True)
        # Preserve the existing relative lookup for optional offline E1 data.
        (stage.parent / "tmp").symlink_to(root.parent / "tmp", target_is_directory=True)
        files = sorted((stage / "tests").glob("test_*.py"))
        if not files:
            sys.exit("No tests found")
        print(package, flush=True)
        for path in files:
            # Separate processes release XLA compilation caches between modules.
            cmd = [sys.executable, "-I", "-c",
                   "import numpy, pytest, sys; numpy.random.seed(0); "
                   "sys.exit(pytest.main(sys.argv[1:]))",
                   "-c", os.devnull, "--rootdir=.", "--confcutdir=.",
                   "-p", "no:cacheprovider", "-vv", "--tb=short", "-rsf",
                   str(path.relative_to(stage))]
            try:
                result = subprocess.run(cmd, cwd=stage, env=env, timeout=900)
                failed |= result.returncode != 0
            except subprocess.TimeoutExpired:
                print(f"TIMEOUT {path.name} after 900 s", flush=True)
                failed = True
    print(f"Wall time {time.monotonic() - start:.2f} s", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
