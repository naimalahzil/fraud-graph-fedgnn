"""Etape 4 : apprentissage continu sur des periodes successives (T13).

Methodes comparees
------------------
naive  : fine-tuning sequentiel (borne basse, subit l'oubli catastrophique)
ewc    : Elastic Weight Consolidation (penalite sur les poids importants pour les periodes passees)
replay : on rejoue une fraction des pas de temps des periodes precedentes
joint  : reentrainement sur toutes les periodes vues (borne haute, necessite de garder toutes les donnees)

Matrice R[i, j] = PR-AUC sur le TEST de la periode j apres avoir appris jusqu'a la periode i.
Rv[i, j] = idem sur la VALIDATION (sert a choisir lambda sans toucher au test).
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

from . import attacks as A
from . import train as T
from .models import Net
from .utils import set_seed


def steps_of(rng_tuple):
    """(debut, fin) inclus -> liste de pas de temps."""
    return list(range(rng_tuple[0], rng_tuple[1] + 1))


def subset_steps(p, steps, cols=slice(None)):
    """Sous-graphe des noeuds appartenant aux pas de temps `steps`. Les masques train/val/test
    valent tous 'noeuds etiquetes' : le role est donne par l'usage (entrainement ou evaluation)."""
    keep = np.isin(p.t, list(steps))
    new = -np.ones(len(p.t), dtype=np.int64)
    new[keep] = np.arange(int(keep.sum()))
    e = p.edge_index
    m = keep[e[0]] & keep[e[1]]
    lab = p.y[keep] >= 0
    return dict(x=np.ascontiguousarray(p.x[keep][:, cols]), ei=new[e[:, m]], y=p.y[keep],
                train=lab, val=lab, test=lab)


def make_period_data(p, periods, cols, dev):
    """periods : liste de dict(name, train=(a,b), val=(a,b), test=(a,b))."""
    out = []
    for per in periods:
        out.append(dict(name=per["name"], train_steps=steps_of(per["train"]), val_steps=steps_of(per["val"]),
                        g_train=T.to_t(subset_steps(p, steps_of(per["train"]), cols), dev),
                        g_val=T.to_t(subset_steps(p, steps_of(per["val"]), cols), dev),
                        g_test=T.to_t(subset_steps(p, steps_of(per["test"]), cols), dev)))
    return out


def prauc(model, g):
    """PR-AUC sur les noeuds etiquetes de g ; NaN s'il n'y a aucun illicite."""
    m = g["val"].cpu().numpy()
    y = g["y"].cpu().numpy()[m]
    if (y == 1).sum() == 0:
        return float("nan")
    return float(average_precision_score(y, T.proba(model, g)[m]))


def fisher_diag(model, g, n=300, seed=0):
    """Fisher empirique diagonale, estimee sur n noeuds etiquetes (moitie illicites, moitie licites)."""
    rng = np.random.default_rng(seed)
    y = g["y"].cpu().numpy()
    lab = g["train"].cpu().numpy()
    pos, neg = np.where(lab & (y == 1))[0], np.where(lab & (y == 0))[0]
    k = n // 2
    pick = lambda ids: rng.choice(ids, min(k, len(ids)), replace=False) if len(ids) else np.array([], dtype=int)
    sel = np.concatenate([pick(pos), pick(neg)])
    model.eval()
    params = dict(model.named_parameters())
    fis = {name: torch.zeros_like(v) for name, v in params.items()}
    out = F.log_softmax(model(g["x"], g["ei"]), 1)
    for i in sel:
        model.zero_grad()
        out[int(i), int(y[i])].backward(retain_graph=True)
        for name, v in params.items():
            if v.grad is not None:
                fis[name] += v.grad.detach() ** 2 / max(len(sel), 1)
    model.zero_grad()
    return fis


def ewc_penalty(model, ewc):
    return ewc["lam"] / 2 * sum((ewc["fisher"][k] * (p - ewc["star"][k]) ** 2).sum()
                                for k, p in model.named_parameters())


def fit_period(model, g_tr, g_va, epochs=100, lr=1e-3, wd=5e-4, eval_every=5, patience=6,
               ewc=None, adv=None):
    """Entraine `model` sur une periode. Perte = CE ponderee [+ CE adversariale] [+ penalite EWC].
    Arret anticipe sur la PR-AUC de la validation de la periode (si elle contient des illicites)."""
    dev = g_tr["x"].device
    model.to(dev)
    ytr = g_tr["y"][g_tr["train"]]
    w_pos = float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0)
    W = torch.tensor([1.0, w_pos], device=dev)
    tr = g_tr["train"]
    idx = ((g_tr["y"] == 1) & tr).nonzero().squeeze(1)
    lo, hi = A.feature_bounds(g_tr) if adv is not None else (None, None)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    use_val = not np.isnan(prauc(model, g_va))
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, epochs + 1):
        xa = A.fgsm(model, g_tr, idx, adv["eps"], adv["fmask"], lo, hi, W) if adv is not None else None
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(g_tr["x"], g_tr["ei"])[tr], g_tr["y"][tr], weight=W)
        if xa is not None:
            loss = loss + F.cross_entropy(model(xa, g_tr["ei"])[tr], g_tr["y"][tr], weight=W)
        if ewc is not None:
            loss = loss + ewc_penalty(model, ewc)
        loss.backward()
        opt.step()
        if use_val and ep % eval_every == 0:
            pr = prauc(model, g_va)
            if pr > best:
                best, best_state, bad = pr, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def new_model(cfg, d):
    return Net(d, h=cfg["h"], L=cfg["L"], kind=cfg["kind"], p=cfg["p"], residual=cfg["residual"])


def run_sequence(p, PD, cfg, cols, method, seed, dev, lam=0.0, replay_frac=0.2, at=True, eps=0.1,
                 epochs=100, lr=1e-3, patience=6, fisher_n=300):
    """Apprend les periodes dans l'ordre avec la methode choisie.
    Renvoie R (test), Rv (validation) et le modele final."""
    P = len(PD)
    d = PD[0]["g_train"]["x"].shape[1]
    fmask = A.feature_mask(d, dev)
    adv = dict(eps=eps, fmask=fmask) if at else None
    R, Rv = np.full((P, P), np.nan), np.full((P, P), np.nan)
    set_seed(seed)
    model = new_model(cfg, d)
    fisher, star = None, None
    t0 = time.time()
    for i, per in enumerate(PD):
        ewc = None
        g_va = per["g_val"]
        if method == "joint":
            set_seed(seed * 1000 + i)
            model = new_model(cfg, d)
            steps = sorted(set(s for q in PD[: i + 1] for s in q["train_steps"]))
            g_tr = T.to_t(subset_steps(p, steps, cols), dev)
            vsteps = sorted(set(s for q in PD[: i + 1] for s in q["val_steps"]))
            g_va = T.to_t(subset_steps(p, vsteps, cols), dev)     # validation sur TOUTES les periodes vues
        elif method == "replay" and i > 0:
            rng = np.random.default_rng(seed * 100 + i)
            pool = sorted(set(s for q in PD[:i] for s in q["train_steps"]))
            k = max(1, int(round(replay_frac * len(pool))))
            steps = sorted(set(per["train_steps"]) | set(rng.choice(pool, k, replace=False).tolist()))
            g_tr = T.to_t(subset_steps(p, steps, cols), dev)
        else:
            g_tr = per["g_train"]
        if method == "ewc" and fisher is not None:
            ewc = dict(lam=lam, fisher=fisher, star=star)
        model = fit_period(model, g_tr, g_va, epochs=epochs, lr=lr, patience=patience, ewc=ewc, adv=adv)
        if method == "ewc":
            fnew = fisher_diag(model, per["g_train"], n=fisher_n, seed=seed)
            fisher = fnew if fisher is None else {k: fisher[k] + fnew[k] for k in fnew}   # Fisher cumulee
            star = {k: v.detach().clone() for k, v in model.named_parameters()}
        for j in range(P):
            R[i, j] = prauc(model, PD[j]["g_test"])
            Rv[i, j] = prauc(model, PD[j]["g_val"])
    return dict(R=R, Rv=Rv, model=model, secs=time.time() - t0)


def cl_metrics(R):
    """Metriques standard d'apprentissage continu a partir de la matrice R."""
    P = R.shape[0]
    last = R[P - 1]
    fg = [np.nanmax(R[j:P - 1, j]) - R[P - 1, j] for j in range(P - 1)]
    bwt = [R[P - 1, j] - R[j, j] for j in range(P - 1)]
    return dict(avg_final=float(np.nanmean(last)),          # PR-AUC moyenne sur toutes les periodes a la fin
                forgetting=float(np.nanmean(fg)),           # perte moyenne par rapport au meilleur moment
                bwt=float(np.nanmean(bwt)),                 # backward transfer (negatif = oubli)
                plasticity=float(np.nanmean(np.diag(R))))   # PR-AUC sur la periode qu'on vient d'apprendre