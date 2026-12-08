"""Etape 5b : explications locales et globales du GNN (T9).

Attributions du noeud cible :
  - gradient x entree sur l'ecart de logits (rapide, specifique au modele)
  - GNNExplainer (masque de features et masque d'aretes appris)
Les explications se calculent sur le sous-graphe a (L+1) sauts du noeud : (L+1) garantit que la
normalisation GCN des noeuds a distance <= L est identique a celle du graphe complet.
"""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.utils import k_hop_subgraph


def khop(g, node, hops):
    """Sous-graphe autour de `node`. Renvoie (x_sub, ei_sub, index_local, indices_globaux)."""
    subset, ei_sub, mapping, _ = k_hop_subgraph(int(node), hops, g["ei"], relabel_nodes=True,
                                                num_nodes=g["x"].shape[0])
    return g["x"][subset], ei_sub, int(mapping), subset


def grad_x_input(model, x_sub, ei_sub, idx):
    """Attribution (n_sub, d) = entree x gradient de (logit illicite - logit licite) au noeud cible."""
    model.eval()
    x = x_sub.clone().requires_grad_(True)
    with torch.enable_grad():
        out = model(x, ei_sub)[idx]
        grad, = torch.autograd.grad(out[1] - out[0], x)
    return (grad * x_sub).detach()


def gnn_explainer(model, x_sub, ei_sub, idx, epochs=100):
    """Renvoie (node_mask (n_sub, d), edge_mask (E_sub,)) appris par GNNExplainer pour le noeud idx."""
    from torch_geometric.explain import Explainer, GNNExplainer
    explainer = Explainer(model=model, algorithm=GNNExplainer(epochs=epochs), explanation_type="model",
                          node_mask_type="attributes", edge_mask_type="object",
                          model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"))
    with torch.enable_grad():
        expl = explainer(x_sub, ei_sub, index=idx)
    return expl.node_mask.detach(), expl.edge_mask.detach(), explainer, expl


def p_illicit(model, x_sub, ei_sub, idx):
    model.eval()
    with torch.no_grad():
        return float(torch.softmax(model(x_sub, ei_sub)[idx], 0)[1])


def deletion_curve(model, x_sub, ei_sub, idx, ranking, ks):
    """p(illicite) du noeud cible quand on remet a 0 (= moyenne, features standardisees)
    ses k features les mieux classees. Plus la chute est rapide, meilleur est le classement."""
    out = []
    for k in ks:
        xs = x_sub.clone()
        if k > 0:
            xs[idx, torch.as_tensor(ranking[:k], device=xs.device)] = 0.0
        out.append(p_illicit(model, xs, ei_sub, idx))
    return np.array(out)


def top_features(importance, k=10):
    return np.argsort(-np.asarray(importance))[:k]


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)
