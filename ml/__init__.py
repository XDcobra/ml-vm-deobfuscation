"""ML attack pipeline."""
# macOS: XGBoost and PyTorch each bundle an OpenMP runtime. Loading torch first makes
# XGBoost segfault during fit; loading XGBoost first is stable. Fix the order here once,
# so every entry point (training scripts, eval, tests) gets it.
try:  # noqa: SIM105
    import xgboost as _xgboost  # noqa: F401
except ImportError:  # classical-only or torch-only environments
    pass
