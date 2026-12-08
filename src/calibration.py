"""Etape 5a : calibration des scores et decision par cout (T9).

Le modele est entraine avec une perte ponderee (poids w_pos sur la classe illicite) : ses
probabilites sont donc deformees (illicites surestimes). On compare plusieurs recalibrations
ajustees sur la VALIDATION, puis evaluees sur le TEST.
Travail sur l'ecart de logits z = logit(illicite) - logit(licite) : p = sigmoid(z).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


@torch.no_grad()
def logit_gap(model, g):
    """z = logit(illicite) - logit(licite) pour tous les noeuds du graphe g."""
    model.eval()
    out = model(g["x"], g["ei"])
    return (out[:, 1] - out[:, 0]).cpu().numpy()


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def nll(p, y, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece_pos(p, y, n_bins=15):
    """ECE sur la probabilite d'illicite, bins d'EFFECTIF egal (adapte aux classes desequilibrees)."""
    order = np.argsort(p)
    e = 0.0
    for idx in np.array_split(order, n_bins):
        if len(idx):
            e += len(idx) / len(p) * abs(p[idx].mean() - y[idx].mean())
    return float(e)


def ece_top(p, y, n_bins=15):
    """ECE classique : confiance = max(p, 1-p), exactitude = classe predite correcte."""
    conf, acc = np.maximum(p, 1 - p), ((p >= 0.5).astype(int) == y)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(z, y):
    """T > 0 minimisant la NLL de sigmoid(z / T) (parametrage par log T)."""
    zt, yt = torch.tensor(z, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.5, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(zt / logT.exp(), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp())


def fit_platt(z, y):
    """(a, b) minimisant la NLL de sigmoid(a z + b) : corrige echelle ET decalage de prior."""
    zt, yt = torch.tensor(z, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    ab = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([ab], lr=0.5, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(ab[0] * zt + ab[1], yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(ab[0]), float(ab[1])


def calibrators(z_val, y_val, z_test, y_test, w_pos):
    """Renvoie {nom: (p_val, p_test, params)} pour chaque methode.
    'oracle' est ajustee sur le test : DIAGNOSTIC uniquement (limite atteignable avec ce score)."""
    shift = np.log(w_pos)
    out = {"brut": (sigmoid(z_val), sigmoid(z_test), {})}
    out["prior"] = (sigmoid(z_val - shift), sigmoid(z_test - shift), dict(shift=float(shift)))
    T = fit_temperature(z_val, y_val)
    out["température"] = (sigmoid(z_val / T), sigmoid(z_test / T), dict(T=T))
    T2 = fit_temperature(z_val - shift, y_val)
    out["prior + température"] = (sigmoid((z_val - shift) / T2), sigmoid((z_test - shift) / T2), dict(T=T2, shift=float(shift)))
    a, b = fit_platt(z_val, y_val)
    out["Platt"] = (sigmoid(a * z_val + b), sigmoid(a * z_test + b), dict(a=a, b=b))
    ao, bo = fit_platt(z_test, y_test)
    out["oracle (test)"] = (sigmoid(ao * z_val + bo), sigmoid(ao * z_test + bo), dict(a=ao, b=bo))
    return out


def calib_metrics(p, y):
    return dict(ECE_illicite=ece_pos(p, y), ECE_classique=ece_top(p, y), Brier=brier(p, y), NLL=nll(p, y),
                p_moyen=float(p.mean()), prevalence=float(y.mean()))


def reliability_bins(p, y, n_bins=10):
    """Points du diagramme de fiabilite (bins d'effectif egal)."""
    order = np.argsort(p)
    rows = [dict(p_moyen=float(p[i].mean()), freq_illicite=float(y[i].mean()), n=len(i))
            for i in np.array_split(order, n_bins) if len(i)]
    return pd.DataFrame(rows)


def cost_at(p, y, thr, c_fn, c_fp):
    """Cout moyen par noeud : c_fn * faux negatifs + c_fp * faux positifs."""
    pred = p >= thr
    fn = np.sum((~pred) & (y == 1))
    fp = np.sum(pred & (y == 0))
    return float((c_fn * fn + c_fp * fp) / len(y)), int(fn), int(fp)


def bayes_threshold(c_fn, c_fp):
    """Seuil optimal sur une probabilite CALIBREE : alerter si p >= c_fp / (c_fp + c_fn)."""
    return c_fp / (c_fp + c_fn)


def oracle_threshold(p, y, c_fn, c_fp, n=400):
    """Seuil de cout minimal sur ces donnees (diagnostic : utilise les etiquettes du test)."""
    ths = np.unique(np.quantile(p, np.linspace(0, 1, n)))
    costs = [cost_at(p, y, t, c_fn, c_fp)[0] for t in ths]
    return float(ths[int(np.argmin(costs))])
