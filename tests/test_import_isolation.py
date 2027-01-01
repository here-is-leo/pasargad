"""Regression tests for module-name collisions between server/ and src/.

Phase 0 found that predictor.py inserted src/ at sys.path position 0,
so any later ``import config`` resolved to src/config.py instead of the
server settings — it only worked by import-order accident. After the
unification (server/config.py -> settings.py, server/risk.py removed,
src appended instead of inserted) resolution must be deterministic.
"""
from pathlib import Path


def test_config_resolves_to_src_config():
    import config
    assert config.__file__.endswith("src/config.py")
    assert hasattr(config, "LABEL_HORIZON")


def test_settings_resolves_to_server_settings():
    import settings
    assert settings.__file__.endswith("server/settings.py")
    assert hasattr(settings, "ACCOUNT_BALANCE_USD")


def test_risk_resolves_to_single_src_implementation():
    import risk
    assert Path(risk.__file__).parent.name == "src"


def test_predictor_import_does_not_shadow_server_modules():
    import predictor  # noqa: F401
    import config
    import settings
    import risk
    assert config.__file__.endswith("src/config.py")
    assert settings.__file__.endswith("server/settings.py")
    assert Path(risk.__file__).parent.name == "src"
