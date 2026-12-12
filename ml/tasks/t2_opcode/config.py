"""T2 (opcode meaning) task constants. Hyperparameter *values* live in
``ml/configs/defaults.yaml``; this module names what the task uses."""
TASK = "t2_opcode"
REQUIRED_PASS = "P"            # T2 only exists on configs with the permutation pass
HEADLINE = "macro_f1"          # per-(build, byte) macro-F1 on test programs
CLASSICAL_MODELS = ("logistic_regression", "random_forest", "xgboost")
NEURAL_ARCHS = ("lstm", "transformer", "cnn")
PROBE_GROUP = "G5"             # arithmetic probes: every result is reported with and without
FEATURE_GROUPS = ("G1", "G2", "G3", "G4", "G5")
# Pre-registered targets (docs/06, ADR-018)
TARGETS = {"P": 0.90, "full": 0.75, "margin_over_frequency_rank": 0.15}
