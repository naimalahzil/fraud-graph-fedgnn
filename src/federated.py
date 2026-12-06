"""Etape 2 : apprentissage federe (FedAvg) simule sur le graphe Elliptic.

Chaque "banque" (client) detient un sous-ensemble des noeuds d'entrainement et ne voit que
le sous-graphe induit : les aretes entre noeuds de clients differents sont perdues.
Le serveur n'echange que des poids de modele, jamais des donnees.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from . import train as T
from .attacks import fgsm
from .models import Net
from .utils import set_seed


def partition(p, K, mode, train_end, seed, alpha=0.5):
    """Repartit les noeuds des pas de temps <= train_end entre K clients.

    iid       : affectation aleatoire (beaucoup d'aretes coupees)
    dirichlet : desequilibre de classes entre clients, Dirichlet(alpha) par classe
                (alpha petit = tres desequilibre) ; les noeuds inconnus sont repartis au hasard
    temporal  : chaque client recoit des pas de temps entiers (aucune arete coupee)
    """
    rng = np.random.default_rng(seed)
    nodes = np.where(p.t <= train_end)[0]
    if mode == "iid":
        return [np.sort(a) for a in np.array_split(rng.permutation(nodes), K)]
    if mode == "temporal":
        groups = np.array_split(np.arange(1, train_end + 1), K)
        return [nodes[np.isin(p.t[nodes], g)] for g in groups]
    if mode == "dirichlet":
        parts = [[] for _ in range(K)]
        for j, sel in enumerate((p.y[nodes] == 0, p.y[nodes] == 1, p.y[nodes] == -1)):
            ids = rng.permutation(nodes[sel])
            props = np.ones(K) / K if j == 2 else rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(props) * len(ids)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(ids, cuts)):
                parts[k].append(chunk)
        return [np.sort(np.concatenate(c)) for c in parts]
    raise ValueError(f"mode inconnu : {mode}")


def make_clients(p, parts, cols, dev, train_end):
    """Construit le sous-graphe induit de chaque client. Renvoie (clients, infos)."""
    e, N = p.edge_index, len(p.t)
    total = int((p.t[e[0]] <= train_end).sum())
    clients, kept, stats = [], 0, []
    for idx in parts:
        new = -np.ones(N, dtype=np.int64)
        new[idx] = np.arange(len(idx))
        m = (new[e[0]] >= 0) & (new[e[1]] >= 0)
        ei = new[e[:, m]]
        kept += ei.shape[1]
        g = dict(x=np.ascontiguousarray(p.x[idx][:, cols]), ei=ei, y=p.y[idx], train=p.train[idx])
        clients.append(T.to_t(g, dev))
        stats.append(dict(noeuds=len(idx), etiquetes=int((p.y[idx] >= 0).sum()),
                          illicites=int((p.y[idx] == 1).sum()), aretes=int(ei.shape[1])))
    return clients, dict(cut_edge_ratio=1.0 - kept / max(total, 1), clients=stats)


def fedavg(model, clients, g_va, w_pos, rounds=100, local_epochs=3, lr=1e-3, wd=5e-4, patience=10,
           adv=None):
    """FedAvg : a chaque tour, chaque client entraine une copie du modele global pendant
    `local_epochs` pas (optimiseur Adam reinitialise), puis le serveur moyenne les poids
    ponderes par le nombre de noeuds etiquetes. Le meilleur tour est choisi sur la PR-AUC
    de validation (serveur).

    adv : None, ou dict(eps, fmask, lo, hi) pour un entrainement adversarial LOCAL : chaque
    client genere ses propres exemples FGSM sur ses illicites et ajoute leur perte."""
    dev = g_va["x"].device
    model.to(dev)
    W = torch.tensor([1.0, float(w_pos)], device=dev)
    active = [c for c in clients if int(c["train"].sum()) > 0]
    sizes = [int(c["train"].sum()) for c in active]
    tot = float(sum(sizes))
    best, best_state, bad, hist, r = -1.0, None, 0, [], 0
    for r in range(1, rounds + 1):
        states = []
        for c in active:
            m = copy.deepcopy(model)
            m.train()
            opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
            idx = ((c["y"] == 1) & c["train"]).nonzero().squeeze(1) if adv is not None else None
            for _ in range(local_epochs):
                opt.zero_grad()
                loss = F.cross_entropy(m(c["x"], c["ei"])[c["train"]], c["y"][c["train"]], weight=W)
                if adv is not None and len(idx) > 0:
                    xa = fgsm(m, c, idx, adv["eps"], adv["fmask"], adv["lo"], adv["hi"], W)
                    loss = loss + F.cross_entropy(m(xa, c["ei"])[c["train"]], c["y"][c["train"]], weight=W)
                loss.backward()
                opt.step()
            states.append(m.state_dict())
        with torch.no_grad():
            agg = {k: sum(s[k] * (n / tot) for s, n in zip(states, sizes)) for k in states[0]}
        model.load_state_dict(agg)
        pr = T.val_prauc(model, g_va)
        hist.append(pr)
        if pr > best:
            best, best_state, bad = pr, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, dict(best_val_prauc=best, hist=hist, rounds=r)


def evaluate(model, g_full):
    """Seuil choisi sur la validation, metriques sur le test (meme protocole qu'a l'etape 1)."""
    prob = T.proba(model, g_full)
    y = g_full["y"].cpu().numpy()
    mv, mt = g_full["val"].cpu().numpy(), g_full["test"].cpu().numpy()
    thr = T.best_threshold(y[mv], prob[mv])
    return dict(val_prauc=float(average_precision_score(y[mv], prob[mv])),
                **{f"test_{k}": v for k, v in T.scores(y[mt], prob[mt], thr).items()})


def _new_model(cfg, d_in):
    return Net(d_in, h=cfg["h"], L=cfg["L"], kind=cfg["kind"], p=cfg["p"], residual=cfg["residual"])


def run_fed(p, graphs, cfg, mode, K, seed, dev, alpha=0.5, rounds=100, local_epochs=3,
            lr=1e-3, patience=10, train_end=29, adv=None):
    """Un entrainement federe complet. graphs[feats] = (g_train, g_val, g_full) sur `dev`."""
    from .data import N_LOCAL
    cols = slice(0, N_LOCAL) if cfg["feats"] == "local" else slice(None)
    _, g_va, g_full = graphs[cfg["feats"]]
    set_seed(seed)
    parts = partition(p, K, mode, train_end, seed, alpha)
    clients, info = make_clients(p, parts, cols, dev, train_end)
    model = _new_model(cfg, g_va["x"].shape[1])
    t0 = time.time()
    model, fi = fedavg(model, clients, g_va, T.class_weight(p), rounds, local_epochs, lr,
                       patience=patience, adv=adv)
    secs = time.time() - t0
    res = dict(method="fedavg", mode=mode, K=K, alpha=alpha if mode == "dirichlet" else np.nan, seed=seed,
               cut_edge_ratio=round(info["cut_edge_ratio"], 4), rounds=fi["rounds"], time_s=round(secs, 1),
               **evaluate(model, g_full))
    del clients
    return res, model, fi["hist"], info


def run_local_only(p, graphs, cfg, mode, K, seed, dev, alpha=0.5, epochs=150, train_end=29):
    """Reference sans federation : chaque client entraine seul son modele sur ses donnees."""
    from .data import N_LOCAL
    cols = slice(0, N_LOCAL) if cfg["feats"] == "local" else slice(None)
    _, g_va, g_full = graphs[cfg["feats"]]
    parts = partition(p, K, mode, train_end, seed, alpha)
    clients, _ = make_clients(p, parts, cols, dev, train_end)
    rows = []
    for k, c in enumerate(clients):
        if int(c["train"].sum()) == 0:
            continue
        set_seed(seed * 100 + k)
        model, _ = T.fit(_new_model(cfg, g_va["x"].shape[1]), c, g_va, T.class_weight(p), epochs=epochs)
        rows.append(dict(method="local", mode=mode, K=K, alpha=alpha if mode == "dirichlet" else np.nan,
                         seed=seed, client=k, **evaluate(model, g_full)))
    del clients
    return rows


def union_graph(clients):
    """Reunit les sous-graphes des clients en un seul graphe (union disjointe).
    Entrainer un modele CENTRALISE dessus isole l'effet de la perte d'aretes
    de celui de la federation (diagnostic)."""
    xs, eis, ys, trs, off = [], [], [], [], 0
    for c in clients:
        xs.append(c["x"]); eis.append(c["ei"] + off); ys.append(c["y"]); trs.append(c["train"])
        off += c["x"].shape[0]
    return dict(x=torch.cat(xs), ei=torch.cat(eis, 1), y=torch.cat(ys), train=torch.cat(trs))
