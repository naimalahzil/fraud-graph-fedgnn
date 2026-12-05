"""Etape 0 : chargement, verification et splits du dataset Elliptic.

Ce module ne depend que de numpy et pandas : la conversion en tenseurs
PyTorch se fait dans les notebooks suivants.

Conventions
-----------
- y : 1 = illicite, 0 = licite, -1 = inconnu (non etiquete)
- t : pas de temps (1..49)
- x : 165 features standardisees ; colonnes 0..92 = features locales,
      colonnes 93..164 = features agregees (voisinage a un saut)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_FEAT = 165
N_LOCAL = 93
FILES = {
    "features": "elliptic_txs_features.csv",
    "classes": "elliptic_txs_classes.csv",
    "edges": "elliptic_txs_edgelist.csv",
}
# Valeurs annoncees pour le dataset original : un ecart declenche un avertissement
EXPECTED = dict(n_nodes=203_769, n_edges=234_355, n_steps=49,
                illicit=4_545, licit=42_019, unknown=157_205)


@dataclass
class Prepared:
    x: np.ndarray            # (N, 165) float32, standardise sur le train
    edge_index: np.ndarray   # (2, E) int64, graphe non oriente (aretes dans les 2 sens)
    y: np.ndarray            # (N,) int64 : 1 illicite, 0 licite, -1 inconnu
    t: np.ndarray            # (N,) int64 : pas de temps
    train: np.ndarray        # masques booleens (N,), noeuds etiquetes uniquement
    val: np.ndarray
    test: np.ndarray
    mu: np.ndarray           # moyennes du scaler (ajuste sur le train)
    sd: np.ndarray           # ecarts-types du scaler
    n_edges_raw: int = 0     # nombre d'aretes orientees du fichier d'origine


def to_undirected(edge_index: np.ndarray, n_nodes: int) -> np.ndarray:
    """Symetrise le graphe et supprime les doublons."""
    both = np.hstack([edge_index, edge_index[::-1]]).astype(np.int64)
    key = np.unique(both[0] * n_nodes + both[1])
    return np.vstack([key // n_nodes, key % n_nodes])


def load_raw(data_dir: str | Path):
    """Lit les 3 CSV et renvoie (tx_id, t, y, X, edge_index_oriente)."""
    d = Path(data_dir)
    paths = {k: d / v for k, v in FILES.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Fichiers Elliptic introuvables :\n  " + "\n  ".join(missing)
            + "\nTelecharge-les depuis Kaggle (ellipticco/elliptic-data-set) "
              "et depose-les dans ce dossier."
        )

    feat = pd.read_csv(paths["features"], header=None)
    if feat.shape[1] != 2 + N_FEAT:
        raise ValueError(f"Features : {feat.shape[1]} colonnes, {2 + N_FEAT} attendues "
                         "(txId, pas de temps, 165 features).")
    tx_id = feat.iloc[:, 0].to_numpy()
    if pd.Series(tx_id).duplicated().any():
        raise ValueError("txId dupliques dans le fichier de features.")
    t = feat.iloc[:, 1].to_numpy().astype(np.int64)
    X = feat.iloc[:, 2:].to_numpy(dtype=np.float32)

    cls = pd.read_csv(paths["classes"])
    cls.columns = ["txId", "class"]
    lab = pd.Series(cls["class"].astype(str).str.strip().values, index=cls["txId"].values)
    y = pd.Series(tx_id).map(lab).map({"1": 1, "2": 0, "unknown": -1})
    if y.isna().any():
        raise ValueError(f"{int(y.isna().sum())} transactions sans classe ou classe inattendue.")
    y = y.to_numpy().astype(np.int64)

    edges = pd.read_csv(paths["edges"])
    id2idx = pd.Series(np.arange(len(tx_id)), index=tx_id)
    src = edges.iloc[:, 0].map(id2idx)
    dst = edges.iloc[:, 1].map(id2idx)
    if src.isna().any() or dst.isna().any():
        raise ValueError("Aretes referencant des txId absents du fichier de features.")
    edge_index = np.vstack([src.to_numpy(), dst.to_numpy()]).astype(np.int64)
    return tx_id, t, y, X, edge_index


def make_masks(t: np.ndarray, y: np.ndarray, train_end: int = 29, val_end: int = 34):
    """Splits temporels : train t<=train_end, val jusqu'a val_end, test apres.
    Seuls les noeuds etiquetes sont dans les masques."""
    lab = y >= 0
    return dict(
        train=lab & (t <= train_end),
        val=lab & (t > train_end) & (t <= val_end),
        test=lab & (t > val_end),
    )


def standardize(X: np.ndarray, fit_mask: np.ndarray):
    """Standardise avec les statistiques du seul ensemble `fit_mask` (pas de fuite)."""
    mu = X[fit_mask].mean(0)
    sd = X[fit_mask].std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def prepare(data_dir: str | Path, train_end: int = 29, val_end: int = 34) -> Prepared:
    """Pipeline complet : lecture, graphe non oriente, splits, standardisation."""
    tx_id, t, y, X, ei_raw = load_raw(data_dir)
    masks = make_masks(t, y, train_end, val_end)
    # le scaler est ajuste sur tous les noeuds des pas de temps d'entrainement
    # (etiquetes ou non) : aucune statistique du val/test n'est utilisee
    xs, mu, sd = standardize(X, t <= train_end)
    ei = to_undirected(ei_raw, len(tx_id))
    return Prepared(x=xs, edge_index=ei, y=y, t=t, mu=mu, sd=sd,
                    n_edges_raw=ei_raw.shape[1], **masks)


def sanity_report(p: Prepared, verbose: bool = True) -> dict:
    """Verifications obligatoires. Renvoie un dict et affiche des avertissements."""
    n = len(p.y)
    report = dict(
        n_nodes=n,
        n_edges=p.n_edges_raw,
        n_steps=int(p.t.max()),
        illicit=int((p.y == 1).sum()),
        licit=int((p.y == 0).sum()),
        unknown=int((p.y == -1).sum()),
        cross_time_edges=int((p.t[p.edge_index[0]] != p.t[p.edge_index[1]]).sum()),
        self_loops=int((p.edge_index[0] == p.edge_index[1]).sum()),
        masks_overlap=int((p.train & p.val).sum() + (p.train & p.test).sum() + (p.val & p.test).sum()),
        unlabeled_in_masks=int(((p.train | p.val | p.test) & (p.y < 0)).sum()),
    )
    warnings = []
    for k, v in EXPECTED.items():
        if report[k] != v:
            warnings.append(f"{k} = {report[k]} (attendu {v})")
    if report["cross_time_edges"]:
        warnings.append("des aretes relient des pas de temps differents")
    if report["masks_overlap"] or report["unlabeled_in_masks"]:
        warnings.append("masques incoherents (chevauchement ou noeuds non etiquetes)")
    report["warnings"] = warnings
    if verbose:
        for k, v in report.items():
            if k != "warnings":
                print(f"{k:>20} : {v}")
        print("OK : tout est conforme." if not warnings else "AVERTISSEMENTS :")
        for w in warnings:
            print("  -", w)
    return report


def split_table(p: Prepared) -> pd.DataFrame:
    rows = []
    for name in ("train", "val", "test"):
        m = getattr(p, name)
        rows.append(dict(
            split=name,
            pas_de_temps=f"{p.t[m].min()}-{p.t[m].max()}" if m.any() else "-",
            noeuds_etiquetes=int(m.sum()),
            illicites=int((p.y[m] == 1).sum()),
            taux_illicite=round(float((p.y[m] == 1).mean()), 4) if m.any() else np.nan,
        ))
    return pd.DataFrame(rows)


def per_step_table(p: Prepared) -> pd.DataFrame:
    df = pd.DataFrame({"t": p.t, "y": p.y})
    out = pd.DataFrame({
        "illicit": df[df.y == 1].groupby("t").size(),
        "licit": df[df.y == 0].groupby("t").size(),
        "unknown": df[df.y == -1].groupby("t").size(),
    }).reindex(range(int(p.t.min()), int(p.t.max()) + 1)).fillna(0).astype(int)
    lab = (out["illicit"] + out["licit"]).replace(0, np.nan)
    out["illicit_rate_labeled"] = out["illicit"] / lab
    out.index.name = "t"
    return out.reset_index()


def save_prepared(path: str | Path, p: Prepared) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=p.x, edge_index=p.edge_index, y=p.y, t=p.t,
                        train=p.train, val=p.val, test=p.test, mu=p.mu, sd=p.sd,
                        n_edges_raw=p.n_edges_raw)


def load_prepared(path: str | Path) -> Prepared:
    z = np.load(path)
    return Prepared(x=z["x"], edge_index=z["edge_index"], y=z["y"], t=z["t"],
                    train=z["train"], val=z["val"], test=z["test"],
                    mu=z["mu"], sd=z["sd"], n_edges_raw=int(z["n_edges_raw"]))
