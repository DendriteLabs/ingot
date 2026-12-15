"""The services that dequantize weights keep numpy from asking for huge pages
(eval_service/__init__.py)."""

import os
import subprocess
import sys


def test_service_packages_turn_numpy_hugepages_off_before_numpy_loads():
    for pkg in ("eval_service", "model_validation", "model_dedup"):
        code = (
            f"import {pkg}, os, sys; assert 'numpy' not in sys.modules; "
            "print(os.environ['NUMPY_MADVISE_HUGEPAGE'])"
        )
        env = {k: v for k, v in os.environ.items() if k != "NUMPY_MADVISE_HUGEPAGE"}
        run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        assert run.returncode == 0 and run.stdout.strip() == "0", (pkg, run.stderr[-300:])
