"""Import hygiene.

The labeled_auc migration missed two imports (pipeline_hist.py,
train_1h_final.py): py_compile passed, the failure only surfaced when
the pipeline actually ran. These tests pin the lesson — every module
must import the names it uses, and importing must have no side effects
(module-level mkdir calls created directories on bare import and made
imports depend on the working directory).
"""
import ast
import importlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

MODULES_USING_LABELED_AUC = [
    "pipeline", "breakout_sweep", "pipeline_hist", "train_1h_final",
    "pipeline_1h_old", "pipeline_4h", "pipeline_4h_old",
]


def test_labeled_auc_is_imported_where_used():
    for name in MODULES_USING_LABELED_AUC:
        mod = importlib.import_module(name)
        assert hasattr(mod, "labeled_auc"), (
            f"{name} calls labeled_auc but does not import it"
        )


# Modules safe to import (side-effect free after Phase 1) that must
# resolve the shared primary_breakout / MTF builders.
SHARED_NAME_USERS = {
    "pipeline_hist": ["primary_breakout"],
    "train_1h_final": ["primary_breakout", "add_mtf_1h_features"],
    "holdout_1h_test": ["primary_breakout", "add_mtf_1h_features"],
    "holdout_4h_test": ["primary_breakout", "add_mtf_4h_features"],
    "meta_value_test": ["primary_breakout", "add_mtf_4h_features"],
    "pipeline_4h": ["primary_breakout", "add_mtf_4h_features"],
    "pipeline_4h_old": ["primary_breakout", "add_mtf_4h_features"],
    "save_model": ["primary_breakout"],
    "save_model_4h": ["primary_breakout", "add_mtf_4h_features"],
    "breakout_sweep": ["primary_breakout"],
}


def test_shared_helpers_resolve_where_used():
    for name, attrs in SHARED_NAME_USERS.items():
        mod = importlib.import_module(name)
        for attr in attrs:
            assert hasattr(mod, attr), (
                f"{name} uses {attr} but does not import it"
            )


def _is_main_guard(node):
    """`if __name__ == "__main__":` — never executes on import."""
    return (isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__")


def test_no_module_level_mkdir_side_effects():
    offenders = []
    for pkg in ("src", "server"):
        for p in sorted((REPO / pkg).glob("*.py")):
            tree = ast.parse(p.read_text())
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)):
                    continue  # side effects INSIDE functions are fine
                if _is_main_guard(node):
                    continue  # and inside the __main__ guard
                for sub in ast.walk(node):
                    if (isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr == "mkdir"):
                        offenders.append(f"{pkg}/{p.name}:{sub.lineno}")
    assert offenders == [], f"module-level mkdir side effects: {offenders}"


def test_app_imports_from_server_cwd_like_uvicorn():
    """The documented run command is `cd server && uvicorn app:app`:
    a fresh interpreter with ONLY the server directory importable must
    be able to import app (predictor bootstraps the src path itself).
    This exact scenario broke after the risk unification and was masked
    by the test suite's sys.path setup."""
    import os
    import subprocess
    import sys

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    r = subprocess.run(
        [sys.executable, "-c", "import app; print('UVICORN_IMPORT_OK')"],
        cwd=str(REPO / "server"), capture_output=True, text=True, env=env,
    )
    assert r.returncode == 0, f"stderr: {r.stderr[-500:]}"
    assert "UVICORN_IMPORT_OK" in r.stdout
