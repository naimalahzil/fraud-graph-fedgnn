"""Modeles GNN du projet (GCN et GAT) : meme interface, hyperparametres communs."""
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv


class Net(torch.nn.Module):
    """GNN de classification de noeuds : L couches de message passing + tete lineaire.

    kind : 'gcn' ou 'gat'. Pour GAT, chaque tete produit h // heads canaux
    (concatenes), ce qui garde une taille cachee h identique a GCN.
    """

    def __init__(self, d_in, h=128, L=2, kind="gcn", p=0.3, heads=4):
        super().__init__()
        assert kind in ("gcn", "gat") and L >= 1
        if kind == "gcn":
            mk = lambda i, o: GCNConv(i, o)
        else:
            assert h % heads == 0
            mk = lambda i, o: GATConv(i, o // heads, heads=heads)
        dims = [d_in] + [h] * L
        self.convs = torch.nn.ModuleList([mk(dims[i], dims[i + 1]) for i in range(L)])
        self.out = torch.nn.Linear(h, 2)
        self.p = p
        self.cfg = dict(d_in=d_in, h=h, L=L, kind=kind, p=p, heads=heads)

    def forward(self, x, edge_index):
        for conv in self.convs:
            x = F.dropout(F.relu(conv(x, edge_index)), self.p, self.training)
        return self.out(x)
