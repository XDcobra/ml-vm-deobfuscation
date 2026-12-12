"""T3 (dummy detection) task constants. Hyperparameter values live in
``ml/configs/defaults.yaml``."""
TASK = "t3_dummy"
REQUIRED_PASS = "J"            # T3 only exists on configs with the junk pass
HEADLINE = "f1"                # dummy-class F1 at the threshold maximizing F1 on val
LABELS = ("is_dummy", "is_noise")   # primary, secondary (trace denoising)
CLASSICAL_MODELS = ("logistic_regression", "random_forest", "xgboost")
NEURAL_ARCHS = ("lstm", "transformer")
DATAFLOW_GROUP = "D3"          # hand-written analysis: results reported with and without
FEATURE_GROUPS = ("D1", "D2", "D3", "D4")
# Pre-registered targets (docs/06, ADR-018)
TARGETS = {"J": 0.85, "full": 0.70, "margin_over_dataflow_rule": 0.10}
