"""Etape 3 : attaques adversariales sur les features (FGSM, PGD) et entrainement adversarial.

Modele de menace
----------------
Un fraudeur controle les features LOCALES (colonnes 0..92) de ses propres transactions
illicites et veut qu'elles soient classees licites. Il ne controle ni les features agregees
(calculees a partir des voisins) ni la structure du graphe. Attaque "boite blanche"
(il connait le modele). Les features sont standardisees : eps est exprime en ecarts-types.
Realisme : les valeurs perturbees restent dans l'intervalle observe a l'entrainement
(sauf si la valeur d'origine etait deja en dehors, auquel cas elle ne peut qu'y rester).
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import train as T
from .data import N_LOCAL


def feature_mask(d, dev, n_controlled=N_LOCAL):
    """1 pour les features que le fraudeur peut modifier (les n premieres), 0 sinon."""
    m = torch.zeros(d, device=dev)
    m[: min(n_controlled, d)] = 1.0
    return m


def feature_bounds(g_tr):
    """Min et max de chaque feature sur les noeuds etiquetes du train."""
    xt = g_tr["x"][g_tr["train"]]
    return xt.min(0).values, xt.max(0).values


def _clip(x0, x, lo, hi):
    return torch.max(torch.min(x, torch.maximum(hi, x0)), torch.minimum(lo, x0))


def fgsm(model, g, idx, eps, fmask, lo, hi, w):
    """FGSM : un pas de eps dans la direction du signe du gradient de la perte (vraie classe)."""
    x0 = g["x"]
    if eps == 0 or len(idx) == 0:
        return x0
    was = model.training
    model.eval()
    with torch.enable_grad():
        xg = x0.clone().requires_grad_(True)
        loss = F.cross_entropy(model(xg, g["ei"])[idx], g["y"][idx], weight=w)
        grad, = torch.autograd.grad(loss, xg)
    model.train(was)
    delta = torch.zeros_like(x0)
    delta[idx] = eps * grad[idx].sign() * fmask
    return _clip(x0, x0 + delta, lo, hi).detach()


def pgd(model, g, idx, eps, fmask, lo, hi, w, steps=10):
    """PGD : plusieurs petits pas, projetes sur la boule |delta| <= eps (verifie que FGSM
    ne sous-estime pas l'attaque, par ex. a cause d'un masquage de gradient)."""
    x0 = g["x"]
    if eps == 0 or len(idx) == 0:
        return x0
    alpha = 2.5 * eps / steps
    was = model.training
    model.eval()
    rows = torch.zeros(x0.shape[0], 1, device=x0.device)
    rows[idx] = 1.0
    x = x0.clone()
    for _ in range(steps):
        with torch.enable_grad():
            xg = x.clone().requires_grad_(True)
            loss = F.cross_entropy(model(xg, g["ei"])[idx], g["y"][idx], weight=w)
            grad, = torch.autograd.grad(loss, xg)
        x = x + alpha * grad.sign() * rows * fmask
        x = x0 + (x - x0).clamp(-eps, eps)
        x = _clip(x0, x, lo, hi).detach()
    model.train(was)
    return x


def fit_adv(model, g_tr, g_va, w_pos, eps, fmask, lo, hi, epochs=150, lr=1e-3, wd=5e-4,
            eval_every=5, patience=8):
    """Entrainement adversarial centralise : perte = CE(propre) + CE(FGSM sur les illicites du train).
    Arret anticipe sur la PR-AUC de validation PROPRE (comparable aux modeles standard)."""
    dev = g_tr["x"].device
    model.to(dev)
    W = torch.tensor([1.0, float(w_pos)], device=dev)
    idx = ((g_tr["y"] == 1) & g_tr["train"]).nonzero().squeeze(1)
    tr = g_tr["train"]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, hist, ep = -1.0, None, 0, [], 0
    for ep in range(1, epochs + 1):
        xa = fgsm(model, g_tr, idx, eps, fmask, lo, hi, W)
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(g_tr["x"], g_tr["ei"])[tr], g_tr["y"][tr], weight=W)
        loss = loss + F.cross_entropy(model(xa, g_tr["ei"])[tr], g_tr["y"][tr], weight=W)
        loss.backward()
        opt.step()
        if ep % eval_every == 0:
            pr = T.val_prauc(model, g_va)
            hist.append(pr)
            if pr > best:
                best, best_state, bad = pr, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is None:
        best, best_state = T.val_prauc(model, g_va), copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, dict(best_val_prauc=best, hist=hist, epochs=ep)


def clean_threshold(model, g_full):
    """Seuil du defenseur : choisi sur la validation, sans attaque."""
    prob = T.proba(model, g_full)
    y = g_full["y"].cpu().numpy()
    mv = g_full["val"].cpu().numpy()
    return T.best_threshold(y[mv], prob[mv])


def robustness(model, g_full, eps_list, method, fmask, lo, hi, w_pos, thr=None, steps=10):
    """Courbe de robustesse : le fraudeur attaque TOUTES les transactions illicites du test.
    recall = part d'illicites encore detectees ; evasion = 1 - recall."""
    dev = g_full["x"].device
    W = torch.tensor([1.0, float(w_pos)], device=dev)
    if thr is None:
        thr = clean_threshold(model, g_full)
    mt = g_full["test"]
    mt_np = mt.cpu().numpy()
    idx = (mt & (g_full["y"] == 1)).nonzero().squeeze(1)
    yt = g_full["y"].cpu().numpy()[mt_np]
    rows = []
    for eps in eps_list:
        xa = fgsm(model, g_full, idx, eps, fmask, lo, hi, W) if method == "fgsm" \
            else pgd(model, g_full, idx, eps, fmask, lo, hi, W, steps)
        prob = T.proba(model, dict(g_full, x=xa))
        s = T.scores(yt, prob[mt_np], thr)
        rows.append(dict(method=method, eps=eps, recall=s["recall"], evasion=1 - s["recall"],
                         precision=s["precision"], f1=s["f1"], prauc=s["prauc"], thr=thr))
    return pd.DataFrame(rows)
