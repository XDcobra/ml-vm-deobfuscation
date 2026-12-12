"""Graph models for node classification on the CFG (PyTorch Geometric): GCN, GraphSAGE, GAT.

Common signature: ``logits = model(x, edge_index)`` -> ``[num_nodes, n_classes]``.
Default per docs/05: GraphSAGE (mean), 3 layers, hidden 64, ReLU, dropout 0.3, residuals.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class _NodeClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int, num_layers: int, dropout: float):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([self._conv(hidden) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])
        self.head = nn.Linear(hidden, n_classes)
        self.dropout = dropout

    def _conv(self, hidden: int) -> nn.Module:
        raise NotImplementedError

    def forward(self, x, edge_index):
        h = F.relu(self.inp(x))
        for conv, norm in zip(self.convs, self.norms):
            z = F.relu(norm(conv(h, edge_index)))
            h = h + F.dropout(z, self.dropout, self.training)   # residual connection
        return self.head(h)


class GCNClassifier(_NodeClassifier):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, num_layers: int = 3,
                 dropout: float = 0.3):
        super().__init__(in_dim, n_classes, hidden, num_layers, dropout)

    def _conv(self, hidden):
        return GCNConv(hidden, hidden)


class GraphSAGEClassifier(_NodeClassifier):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, num_layers: int = 3,
                 dropout: float = 0.3):
        super().__init__(in_dim, n_classes, hidden, num_layers, dropout)

    def _conv(self, hidden):
        return SAGEConv(hidden, hidden, aggr="mean")


class GATClassifier(_NodeClassifier):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, num_layers: int = 3,
                 dropout: float = 0.3, heads: int = 4):
        self.heads = heads
        super().__init__(in_dim, n_classes, hidden, num_layers, dropout)

    def _conv(self, hidden):
        return GATConv(hidden, hidden // self.heads, heads=self.heads)


def make_gnn(arch: str, in_dim: int, n_classes: int, hp: dict) -> nn.Module:
    """Factory from the ``gnn`` section of ``configs/defaults.yaml``."""
    kw = dict(hidden=hp["hidden"], num_layers=hp["num_layers"], dropout=hp["dropout"])
    if arch == "graphsage":
        return GraphSAGEClassifier(in_dim, n_classes, **kw)
    if arch == "gcn":
        return GCNClassifier(in_dim, n_classes, **kw)
    if arch == "gat":
        return GATClassifier(in_dim, n_classes, heads=hp.get("gat_heads", 4), **kw)
    raise ValueError(f"unknown GNN architecture '{arch}'")
