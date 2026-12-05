"""Entrainement, evaluation et selection de seuil (etapes 1 et suivantes)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score)

from .models import Net
from .utils import set_seed


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def upto(p, t_max, cols=slice(None)):
    """Sous-graphe des noeuds de pas de temps <= t_max (numpy).
    Le graphe etant une union de composantes par pas de temps, les sorties du GNN
    sur ce sous-graphe sont identiques a celles du graphe complet."""
    keep = p.t <= t_max
    new = -np.ones(len(p.t), dtype=np.int64)
    new[keep] = np.arange(int(keep.sum()))
    e = p.edge_index
    m = keep[e[0]] & keep[e[1]]
    return dict(x=np.ascontiguousarray(p.x[keep][:, cols]), ei=new[e[:, m]], y=p.y[keep],
                train=p.train[keep], val=p.val[keep], test=p.test[keep])


def to_t(g, dev):
    """Dictionnaire numpy -> dictionnaire de tenseurs sur `dev`."""
    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev) for k, v in g.items()}


@torch.no_grad()
def proba(model, g):
    model.eval()
    return F.softmax(model(g["x"], g["ei"]), 1)[:, 1].cpu().numpy()


def val_prauc(model, g):
    m = g["val"].cpu().numpy()
    return average_precision_score(g["y"].cpu().numpy()[m], proba(model, g)[m])


def fit(model, g_tr, g_va, w_pos, epochs=150, lr=1e-3, wd=5e-4, eval_every=5, patience=8):
    """Entrainement plein-batch ; arret anticipe sur la PR-AUC de validation."""
    dev = g_tr["x"].device
    model.to(dev)
    W = torch.tensor([1.0, float(w_pos)], device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, hist, ep = -1.0, None, 0, [], 0
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(g_tr["x"], g_tr["ei"])
        loss = F.cross_entropy(out[g_tr["train"]], g_tr["y"][g_tr["train"]], weight=W)
        loss.backward()
        opt.step()
        if ep % eval_every == 0:
            pr = val_prauc(model, g_va)
            hist.append((ep, float(loss), pr))
            if pr > best:
                best, best_state, bad = pr, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is None:   # moins d'epochs que eval_every
        best, best_state = val_prauc(model, g_va), copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, dict(best_val_prauc=best, hist=hist, epochs=ep)


def best_threshold(y, p):
    """Seuil maximisant le F1, a choisir sur la validation uniquement."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f1[:-1])]) if len(th) else 0.5


def scores(y, p, thr):
    pred = p >= thr
    return dict(f1=f1_score(y, pred, zero_division=0),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                prauc=average_precision_score(y, p), thr=thr)


def class_weight(p):
    """Poids de la classe illicite = licites / illicites sur le train."""
    ytr = p.y[p.train]
    return float((ytr == 0).sum() / max((ytr == 1).sum(), 1))


def run_gnn(p, graphs, kind, L, feats, seed, dev, epochs=150, h=128, lr=1e-3,
            dropout=0.3, residual=False):
    """Entraine un GNN et evalue : seuil choisi sur la val, metriques sur le test.
    graphs[feats] = (g_train, g_val, g_full) deja sur `dev`."""
    g_tr, g_va, g_full = graphs[feats]
    set_seed(seed)
    model = Net(g_tr["x"].shape[1], h=h, L=L, kind=kind, p=dropout, residual=residual)
    t0 = time.time()
    model, info = fit(model, g_tr, g_va, class_weight(p), epochs=epochs, lr=lr)
    secs = time.time() - t0
    prob = proba(model, g_full)
    y = g_full["y"].cpu().numpy()
    mv, mt = g_full["val"].cpu().numpy(), g_full["test"].cpu().numpy()
    thr = best_threshold(y[mv], prob[mv])
    res = dict(kind=kind, L=L, feats=feats, dropout=dropout, residual=residual, seed=seed,
               val_prauc=info["best_val_prauc"],
               epochs=info["epochs"], time_s=round(secs, 1),
               n_params=sum(q.numel() for q in model.parameters()),
               **{f"test_{k}": v for k, v in scores(y[mt], prob[mt], thr).items()})
    return res, model
