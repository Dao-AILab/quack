# Copyright (c) 2026, Tri Dao.
"""The package's lazy exports (quack/__init__.py)."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _run_fresh(code, *args):
    """Run ``code`` in a fresh interpreter that imports this checkout's quack
    (``-c`` puts the cwd first on sys.path) with its asserts enabled."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONOPTIMIZE"}
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), *map(str, args)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stdout + result.stderr


def test_import_defers_kernels_and_keeps_exports():
    """Importing the pytest plugin or ``quack.cache`` (what every nested pytest
    session and every compile-pool sidecar imports) must not import the public
    kernels, nor through them the autotuner and torch._dynamo (~1 s per
    process). ``from quack import rmsnorm`` must still give the function, also
    after ``import quack.rmsnorm`` bound the same-named submodule on the
    package. ``dir(quack)`` lists the exports before they load. A fresh
    interpreter: this process imported everything already."""
    _run_fresh(
        """
        import sys

        import quack.cache
        import quack.testing.pytest_plugin

        kernels = {
            "quack.rmsnorm", "quack.softmax", "quack.cross_entropy", "quack.rounding",
            "quack.autotuner", "torch._dynamo",
        }
        assert not kernels & set(sys.modules), sorted(kernels & set(sys.modules))
        assert set(quack.__all__) <= set(dir(quack)), dir(quack)

        import quack.rmsnorm
        from quack import RoundingMode, cross_entropy, rmsnorm, softmax

        assert rmsnorm is sys.modules["quack.rmsnorm"].rmsnorm, rmsnorm
        assert softmax is sys.modules["quack.softmax"].softmax, softmax
        assert cross_entropy is sys.modules["quack.cross_entropy"].cross_entropy, cross_entropy
        assert RoundingMode is sys.modules["quack.rounding"].RoundingMode
        assert quack.rmsnorm is rmsnorm and quack.softmax is softmax
        print("ok")
        """
    )


def test_by_value_function_using_package_pickles(tmp_path):
    """The async-compile pool ships a custom epilogue's functions to its workers
    by value (cloudpickle). One that spells ``quack.rmsnorm`` captures the package
    module, whose class is a ModuleType subclass that cloudpickle can't pickle on
    its own. Pickled in one fresh interpreter (a ``__main__`` lambda goes by
    value) and unpickled in another, as a worker would, it must give the function."""
    blob = tmp_path / "fn.pkl"
    _run_fresh(
        """
        import sys

        import cloudpickle
        import quack

        with open(sys.argv[1], "wb") as f:
            cloudpickle.dump(lambda: quack.rmsnorm, f)
        print("ok")
        """,
        blob,
    )
    _run_fresh(
        """
        import pickle, sys

        with open(sys.argv[1], "rb") as f:
            fn = pickle.load(f)
        assert fn() is sys.modules["quack.rmsnorm"].rmsnorm, fn()
        print("ok")
        """,
        blob,
    )
