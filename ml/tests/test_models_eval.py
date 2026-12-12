"""Metrics, model APIs / shapes, seeds, and the evaluation entry point."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from ml.eval import metrics as M
from ml.models.classical import MODEL_TYPES, ClassicalModel, MajorityBaseline, RandomBaseline
from ml.utils.config import config_passes, load_hparams
from ml.utils.seeds import parse_seeds, set_seed


def test_classification_metrics():
    m = M.classification_metrics([0, 0, 1, 1, 2], [0, 1, 1, 1, 0])
    assert m["accuracy"] == pytest.approx(0.6)
    assert np.array(m["confusion_matrix"]).sum() == 5 and m["labels"] == [0, 1, 2]
    b = M.classification_metrics([0, 1, 1, 0], [0, 1, 0, 0], [0.1, 0.9, 0.4, 0.2], labels=[0, 1])
    assert b["precision"] == 1.0 and b["recall"] == 0.5 and b["pr_auc"] == pytest.approx(1.0)
    assert M.best_f1_threshold([0, 1, 1, 0], [0.1, 0.9, 0.4, 0.2]) == pytest.approx(0.4)
    assert np.isnan(M.pr_auc([0, 0], [0.1, 0.2]))


def test_t2_extra_metrics():
    m = M.t2_extra_metrics([1, 2, 1, 2], [1, 2, 1, 0], [0.9, 0.1, 0.5, 0.5], ["a", "a", "b", "b"])
    assert m["build_exact_recovery"] == 0.5
    assert m["exec_weighted_accuracy"] == pytest.approx((1.0 + 0.5) / 2)


def test_sequence_metrics():
    ref = [["VM_LDL", "L0", "VM_IMM", "2", "VM_SUMI"]]
    assert M.sequence_metrics(ref, ref)["exact_match"] == 1.0
    assert M.sequence_metrics(ref, ref)["bleu"] == pytest.approx(1.0)
    m = M.sequence_metrics([["VM_LDL", "L1", "VM_IMM", "2", "VM_SUMI"]], ref)
    assert m["exact_match"] == 0.0 and m["edit_distance"] == 1.0
    assert m["edit_similarity"] == pytest.approx(0.8)
    assert m["sequence_accuracy"] == pytest.approx(2 / 3)
    assert M.edit_distance("kitten", "sitting") == 3
    assert M.sequence_metrics([[]], [[]])["edit_similarity"] == 1.0


def test_graph_metrics():
    m = M.graph_metrics([[0, 1], [0, 0, 1]], [[0, 1], [0, 1, 1]])
    assert m["node_accuracy"] == pytest.approx(0.8) and m["graph_accuracy"] == 0.5
    e = M.edge_metrics({(0, 1), (1, 2)}, {(0, 1), (2, 0)}, n_blocks=3)
    assert e["edge_f1"] == pytest.approx(0.5) and e["graph_edit_similarity"] == pytest.approx(0.6)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_classical_api(model_type):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6)).astype(np.float32)
    y = np.where(X[:, 0] > 0, 5, np.where(X[:, 1] > 0, 9, 20))   # non-contiguous labels
    kw = {"n_estimators": 20} if model_type != "logistic_regression" else {"max_iter": 500}
    a = ClassicalModel(model_type, seed=1, **kw).fit(X[:150], y[:150], X[150:], y[150:])
    b = ClassicalModel(model_type, seed=1, **kw).fit(X[:150], y[:150], X[150:], y[150:])
    p = a.predict_proba(X[150:])
    assert p.shape == (50, 3) and np.allclose(p.sum(axis=1), 1, atol=1e-4)
    assert set(a.predict(X[150:])) <= {5, 9, 20}
    assert (a.predict(X[150:]) == y[150:]).mean() > 0.7
    np.testing.assert_array_equal(a.predict(X), b.predict(X))     # same seed, same model


def test_baselines():
    y = np.array([0, 0, 0, 1])
    assert (MajorityBaseline().fit(None, y).predict(np.zeros(5)) == 0).all()
    r = RandomBaseline("uniform", seed=3).fit(None, y)
    np.testing.assert_array_equal(r.predict(np.zeros(20)), r.predict(np.zeros(20)))
    with pytest.raises(ValueError):
        ClassicalModel("svm")


def test_sequence_models_shapes():
    from ml.models.sequence import ContextAveraging, make_sequence_model
    hp = load_hparams()["sequence"]
    x, rel = torch.randn(3, 20, 11), torch.randint(1, 9, (3, 20))
    mask = torch.ones(3, 20, dtype=torch.bool)
    mask[2, 12:] = False
    for arch in ("lstm", "transformer", "cnn"):
        assert make_sequence_model(arch, 11, 5, hp)(x, rel, mask).shape == (3, 5)
        out = make_sequence_model(arch, 11, 2, hp, per_step=True)(x, rel, mask)
        assert out.shape == (3, 20, 2) and torch.isfinite(out).all()
    wrap = ContextAveraging(make_sequence_model("lstm", 11, 5, hp))
    xc, relc = torch.randn(2, 4, 9, 11), torch.randint(1, 9, (2, 4, 9))
    ctx_mask = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]], dtype=torch.bool)
    relc[1, 1:] = 0
    out = wrap(xc, relc, torch.zeros(2, 4, 9), ctx_mask)
    assert out.shape == (2, 5) and torch.isfinite(out).all()


def test_seq2seq_models():
    from ml.models.seq2seq import make_seq2seq
    hp = load_hparams()["seq2seq"]
    x, rel = torch.randn(2, 16, 11), torch.randint(1, 9, (2, 16))
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[1, 10:] = False
    tgt = torch.randint(5, 30, (2, 7))
    for arch in ("transformer", "lstm"):
        model = make_seq2seq(arch, 11, 40, hp, pad_id=0)
        assert model(x, rel, mask, tgt).shape == (2, 7, 40)
        ids = model.greedy_decode(x, rel, mask, bos_id=2, eos_id=3, max_len=6)
        assert ids.shape[0] == 2 and ids.shape[1] <= 6


def test_graph_models():
    from ml.models.graph import make_gnn
    hp = load_hparams()["gnn"]
    x = torch.randn(6, 13)
    ei = torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]])
    for arch in ("gcn", "graphsage", "gat"):
        assert make_gnn(arch, 13, 3, hp)(x, ei).shape == (6, 3)


def test_seeds_and_config():
    set_seed(7)
    a = (np.random.rand(), torch.rand(1).item())
    set_seed(7)
    assert a == (np.random.rand(), torch.rand(1).item())
    assert parse_seeds("1,2,3") == [1, 2, 3]
    assert config_passes("full") == set("JOFEP") and config_passes("plain") == set()
    assert config_passes("J+O") == {"J", "O"}
    hp = load_hparams()
    assert hp["classical"]["random_forest"]["n_estimators"] == 300
    assert hp["sequence"]["d_model"] == 128 and hp["seq2seq"]["transformer"]["d_model"] == 256
    assert hp["gnn"]["hidden"] == 64 and hp["gnn"]["num_layers"] == 3


def test_end_to_end_classical_and_eval(mock_root, tmp_path):
    """T2 + T3 classical on the mock dataset, then the evaluation entry point, twice."""
    from ml.eval.run_eval import run
    from ml.tasks.common import Context, base_parser
    from ml.tasks.t2_opcode import train_classical as t2
    from ml.tasks.t3_dummy import train_classical as t3
    res = tmp_path / "results"
    args = base_parser("t").parse_args(["--dataset", str(mock_root), "--results-dir", str(res),
                                        "--seeds", "1,2", "--smoke", "--no-cache"])
    ctx = Context(args)
    t2.run_config(ctx, "P")
    t3.run_config(ctx, "J", "class_weight")
    m = json.loads((res / "t2_opcode" / "random_forest" / "P" / "seed=1" / "metrics.json").read_text())
    base = json.loads((res / "t2_opcode" / "baseline_majority" / "P" / "seed=0" / "metrics.json").read_text())
    assert m["headline"] > base["headline"] and set(m["feature_group_ablation"]) == set("G1 G2 G3 G4 G5".split())
    assert set(m["per_program"]) == {"bit_reverse8", "fib_rec"}       # test programs only
    cfg = json.loads((res / "t2_opcode" / "random_forest" / "P" / "seed=1" / "config.json").read_text())
    assert cfg["seed"] == 1 and cfg["dataset_manifest_sha256"].startswith("mock-")
    out1, out2 = tmp_path / "fig1", tmp_path / "fig2"
    s1 = run(res, out1, mock_root)
    run(res, out2, mock_root)
    assert "fig_ladder_t2.pdf" in s1["figures_written"] and "fig_t3_pr.pdf" in s1["figures_written"]
    assert (out1 / "results.json").read_text() == (out2 / "results.json").read_text()
    assert (out1 / "tab_summary.tex").read_text() == (out2 / "tab_summary.tex").read_text()
