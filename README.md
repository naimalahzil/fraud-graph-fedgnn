# FedShield-GNN

### Détection de fraude financière robuste, fédérée, adaptative et explicable par réseaux de neurones sur graphes

*Projet – Intelligence Artificielle Avancée*
*École Nationale des Sciences Appliquées de Fès (ENSA Fès)*
*Année universitaire 2026–2027*

---

## 1. Présentation du projet

La fraude financière, notamment le blanchiment d'argent et les transactions illicites, constitue un enjeu majeur pour les institutions financières. Face à l'augmentation du volume des transactions et à la sophistication des comportements frauduleux, les méthodes classiques de détection atteignent certaines limites, en particulier lorsqu'elles analysent chaque transaction indépendamment de ses relations avec les autres.

Les transactions financières peuvent naturellement être représentées sous forme de graphes, dans lesquels les nœuds correspondent aux transactions et les arêtes représentent leurs relations. Cette représentation permet d'exploiter les dépendances structurelles et les comportements collectifs susceptibles de révéler des activités frauduleuses.

**FedShield-GNN** vise à concevoir un système intelligent de détection de fraude financière fondé sur les réseaux de neurones sur graphes (*Graph Neural Networks – GNN*). Le projet propose une approche intégrée combinant apprentissage fédéré, robustesse adversariale, apprentissage continu, explicabilité, calibration des prédictions et optimisation du modèle.

L'objectif est d'étudier la faisabilité d'un système de détection performant, respectueux de la confidentialité des données, résilient face aux comportements frauduleux adaptatifs et suffisamment léger pour envisager un déploiement dans un environnement opérationnel.

## 2. Objectifs scientifiques et techniques

Le projet s'articule autour de six axes complémentaires :

- **Détection sur graphes (T6)** : exploiter les relations entre transactions à travers des architectures GCN et GAT, et mesurer leur apport par rapport aux modèles classiques.
- **Explicabilité et fiabilité (T9)** : interpréter les prédictions à l'aide de GNNExplainer et SHAP, puis améliorer la calibration des probabilités.
- **Apprentissage fédéré (T10)** : simuler plusieurs institutions financières collaborant à l'entraînement d'un modèle commun sans centralisation de leurs données.
- **Robustesse adversariale (T11)** : évaluer la résistance du détecteur aux perturbations intentionnelles des caractéristiques contrôlables par un fraudeur et étudier l'adversarial training.
- **Intelligence artificielle efficace (T12)** : étudier la quantification INT8 afin de réduire la taille du modèle et d'évaluer son coût d'inférence.
- **Apprentissage continu (T13)** : adapter progressivement le modèle à l'évolution temporelle des comportements frauduleux tout en limitant l'oubli catastrophique grâce à l'EWC (*Elastic Weight Consolidation*).


## 3. Architecture méthodologique

FedShield-GNN suit un pipeline expérimental progressif dans lequel chaque étape exploite les résultats de la précédente.

| Étape | Thématique              | Approche                                              | Livrable expérimental                |
| ----- | ----------------------- | ----------------------------------------------------- | ------------------------------------ |
| 00    | Préparation des données | Chargement, prétraitement et partitionnement temporel | Graphe et ensembles d'évaluation     |
| 01    | GNN                     | Random Forest, GCN et GAT                             | Modèles de référence                 |
| 02    | Federated Learning      | FedAvg, partitions IID et non-IID                     | GCN fédéré                           |
| 03    | Adversarial ML          | FGSM et adversarial training                          | Modèle renforcé                      |
| 04    | Continual Learning      | Fine-tuning séquentiel et EWC                         | Modèle adaptatif                     |
| 05    | XAI & Calibration       | GNNExplainer, SHAP et temperature scaling             | Prédictions explicables et calibrées |
| 06    | Efficient AI            | Quantification dynamique INT8                         | Modèle optimisé                      |
| 07    | Synthèse                | Comparaison et étude d'ablation                       | Bilan expérimental global            |

Cette organisation permet d'évaluer individuellement la contribution de chaque mécanisme, ainsi que son impact sur les performances globales du système.

## 4. Jeu de données

### Elliptic Bitcoin Transaction Dataset

Le jeu de données principal utilisé est l'**Elliptic Data Set**, un benchmark de référence pour l'étude de la détection d'activités illicites sur les transactions Bitcoin.

Il présente les caractéristiques suivantes :

| Caractéristique                |                     Valeur |
| ------------------------------ | -------------------------: |
| Nombre de transactions         |                    203 769 |
| Nombre de relations            |                    234 355 |
| Nombre de caractéristiques     |                        166 |
| Nombre de périodes temporelles |                         49 |
| Classes                        | Licite, illicite, inconnue |

Les trois fichiers CSV nécessaires sont :

- `elliptic_txs_features.csv` : caractéristiques des transactions.
- `elliptic_txs_classes.csv` : étiquettes des transactions.
- `elliptic_txs_edgelist.csv` : relations entre transactions.

**Source du dataset :**

[Elliptic Bitcoin Dataset – Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

**Article scientifique de référence :**

Weber et al. (2019), *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.*

[Consulter l'article scientifique](https://arxiv.org/abs/1908.02591)

### Dataset secondaire

Une extension expérimentale pourra être envisagée avec le jeu de données **IEEE-CIS Fraud Detection**, afin d'étudier la transférabilité des approches développées vers un contexte de fraude lié aux paiements électroniques.

[IEEE-CIS Fraud Detection – Kaggle](https://www.kaggle.com/c/ieee-fraud-detection)

### Organisation des données

Les fichiers du dataset doivent être téléchargés depuis Kaggle et placés dans Google Drive. Ils seront ensuite accessibles depuis les notebooks exécutés sur Google Colab.

Les données brutes ne sont pas incluses dans le dépôt GitHub.

## 5. Protocole expérimental et métriques

Compte tenu du fort déséquilibre entre les classes et de la présence de transactions non étiquetées, l'évaluation repose principalement sur les performances de détection de la classe illicite.

Le protocole temporel principal recommandé est :

| Ensemble     | Périodes  |
| ------------ | --------- |
| Entraînement | t1 – t29  |
| Validation   | t30 – t34 |
| Test         | t35 – t49 |

Le seuil de décision est sélectionné sur l'ensemble de validation, puis conservé pour l'évaluation finale sur le test.

Les métriques étudiées comprennent :

- **F1-score** : équilibre entre précision et rappel.
- **Precision** : proportion des alertes positives effectivement illicites.
- **Recall** : proportion des transactions illicites correctement détectées.
- **PR-AUC** : capacité de discrimination sur la classe minoritaire.
- **ECE** : erreur de calibration attendue.
- **Brier Score** : mesure de la qualité probabiliste des prédictions.
- **Latence d'inférence et taille du modèle** : évaluation de l'efficacité du déploiement.

La reproductibilité sera étudiée à travers plusieurs graines aléatoires (*random seeds*), avec présentation des moyennes et écarts-types.

## 6. Organisation du dépôt

```text
FedShield-GNN/
│
├── README.md
├── requirements.txt
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── federated.py
│   ├── attacks.py
│   ├── continual.py
│   ├── calibration.py
│   └── quant.py
│
├── notebooks/
│   ├── 00_data.ipynb
│   ├── 01_gnn.ipynb
│   ├── 02_federated.ipynb
│   ├── 03_adversarial.ipynb
│   ├── 04_continual.ipynb
│   ├── 05_xai_calibration.ipynb
│   ├── 06_quantization.ipynb
│   └── 07_synthese.ipynb
│
├── data/
│   └── .gitkeep
│
└── results/
    └── .gitkeep
```

**Organisation du développement :**

- `src/` centralise les modules Python réutilisables par les différents notebooks.
- `notebooks/` contient les expériences et les analyses exécutées sur Google Colab.
- `data/` est réservé aux données nécessaires au projet.
- `results/` accueille les métriques, les visualisations et les résultats expérimentaux.

Les notebooks importent les modules de `src/` et enregistrent les résultats dans `results/`. Les checkpoints sont sauvegardés sur Google Drive afin de préserver les modèles entraînés entre les sessions Colab.

## 7. Environnement technique

Le projet repose principalement sur l'écosystème Python et les bibliothèques dédiées à l'apprentissage profond, aux graphes et à l'analyse des données.

| Technologie       | Utilisation                          |
| ----------------- | ------------------------------------ |
| Python            | Langage principal                    |
| PyTorch           | Apprentissage profond                |
| PyTorch Geometric | Construction et entraînement des GNN |
| Scikit-learn      | Baselines et métriques               |
| SHAP              | Explicabilité                        |
| NumPy & Pandas    | Manipulation des données             |
| Matplotlib        | Visualisation des résultats          |
| Google Colab      | Environnement d'expérimentation      |
| Google Drive      | Stockage des données et checkpoints  |

Les versions exactes des bibliothèques seront renseignées dans `requirements.txt` et documentées après validation de l'environnement d'exécution.

## 8. Installation et exécution

### Prérequis

- Un compte Google pour accéder à Google Colab et Google Drive.
- Le jeu de données Elliptic téléchargé depuis Kaggle.
- Un navigateur web et une connexion Internet.

### Exécution sur Google Colab

Les expériences sont organisées en notebooks indépendants et exécutables dans Google Colab.

Ordre recommandé :

1. Ouvrir `00_data.ipynb` et préparer le graphe.
2. Exécuter `01_gnn.ipynb` pour établir les modèles de référence.
3. Exécuter successivement les notebooks fédéré, adversarial et continual.
4. Réaliser les analyses d'explicabilité et de calibration.
5. Quantifier le modèle final.
6. Exécuter le notebook de synthèse pour comparer les résultats.

Chaque notebook contient les étapes nécessaires à son exécution, notamment l'installation des dépendances et le chargement des données.

### Matériel requis

L'environnement Google Colab avec CPU constitue la configuration de référence du projet. L'utilisation d'un GPU reste facultative et dépend des besoins réels des expériences.

Les temps d'exécution seront documentés après les premières expérimentations.


## 9. Limites et considérations scientifiques

L'interprétation des résultats tiendra compte de plusieurs limites méthodologiques :

- **Déséquilibre des classes** : la faible proportion de transactions illicites nécessite une évaluation adaptée.
- **Partitionnement fédéré** : la séparation des nœuds peut entraîner une perte de relations entre clients et appauvrir le graphe local.
- **Hypothèses adversariales** : les perturbations sont limitées aux caractéristiques considérées comme contrôlables par l'attaquant.
- **Anonymisation des variables** : les explications produites ne correspondent pas nécessairement à des indicateurs métier directement interprétables.
- **Dérive temporelle** : les changements de distribution peuvent affecter les performances des modèles.
- **Reproductibilité** : les risques potentiels de fuite d'information associés aux protocoles de partitionnement d'Elliptic seront pris en compte dans l'analyse.

Ces limites seront discutées afin de distinguer les performances expérimentales des garanties réellement démontrées.

## 10. Références scientifiques

1. Weber et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics.*
2. Kipf & Welling (2017). *Semi-Supervised Classification with Graph Convolutional Networks.*
3. Veličković et al. (2018). *Graph Attention Networks.*
4. McMahan et al. (2017). *Communication-Efficient Learning of Deep Networks from Decentralized Data.*
5. Goodfellow et al. (2015). *Explaining and Harnessing Adversarial Examples.*
6. Kirkpatrick et al. (2017). *Overcoming Catastrophic Forgetting in Neural Networks.*
7. Guo et al. (2017). *On Calibration of Modern Neural Networks.*
8. Ying et al. (2019). *GNNExplainer: Generating Explanations for Graph Neural Networks.*

---

# FedShield-GNN
### Vers une détection de fraude financière plus robuste, collaborative et fiable.###
*ENSA Fès · Projet intégrateur IA avancée · 2026–2027*
