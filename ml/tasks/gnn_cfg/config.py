"""GNN-on-CFG task constants. Hyperparameter values live in ``ml/configs/defaults.yaml``."""
TASK = "gnn_cfg"
# Role macro-F1 over executed instructions, each taking its block's prediction (task G1,
# ADR-029): the two CFG sources cut code into blocks differently, so node-level scores of the
# two are not comparable. Node-level metrics are kept in the run files.
HEADLINE = "instruction_macro_f1"
ARCHS = ("graphsage", "gcn", "gat")
# Pre-registered targets for G1 on `full` (docs/06, ADR-018)
TARGETS = {"labels": 0.85, "trace": 0.75}
