# Benchmark GP avec matrices hiérarchiques : HiGP sur *Precipitation*, *Natural sound* et *Chicago assault*

Ce dépôt teste [HiGP](https://github.com/huanghua1994/HiGP), une bibliothèque de processus gaussiens qui s'appuie sur des matrices hiérarchiques $\mathcal H^2$ (via H2Pack), sur un vrai jeu de données spatio-temporel. L'idée est de voir ce que les $\mathcal H^2$ apportent par rapport à un GP exact ou dense, en temps de calcul et en qualité de prédiction.

## Le jeu de données

*Precipitation* : 628 474 relevés journaliers de pluie en 2010, sur 2 271 stations des États-Unis continentaux (NOAA DSI-3240). La version utilisée est celle de Dong et al., *Scalable Log Determinants for Gaussian Process Kernel Learning* (NeurIPS 2017), publiée dans le dépôt `kd383/GPML_SLD`.

Les entrées sont (longitude, latitude, temps), donc $d = 3$. C'est important : HiGP 2025.11.3 n'utilise les $\mathcal H^2$ que si $d \le 3$ et $n \ge 20\,000$, sinon il reste en dense. Ce jeu est donc un bon terrain pour tester vraiment les matrices hiérarchiques. Il est aussi difficile pour un GP gaussien : 76 % des jours sont secs, et la pluie est très bruitée à courte distance.

Le CSV (~39 Mo) est téléchargé automatiquement dans `data/` au premier lancement du notebook, à un commit figé et avec vérification SHA-256. `data/` n'est pas versionné.

## Contenu

| Fichier | Rôle |
|---|---|
| `01_higp_precipitation.ipynb` | le notebook : exploration, prétraitement, GP exact contre HiGP, passage à l'échelle en $\mathcal H^2$, bilan chiffré à la fin |
| `Dockerfile`, `docker-compose.yml`, `requirements.txt` | l'environnement |

## Les autres jeux de Dong et al. (2017)

Pour chacun des quatre jeux de l'article, on s'est d'abord demandé si un GP, puis les matrices $\mathcal H^2$ de HiGP, avaient un sens :

| Jeu | $n$ | $d$ | Décision |
|---|---|---|---|
| Precipitation 2010 | 528 474 / 100 000 | 3 | `01_higp_precipitation.ipynb` |
| Natural sound | 59 309 / 691 | 1 | `02_higp_son.ipynb`, rapport `rapports/son/` |
| Hickory (Cox log-gaussien) | 3 600 cellules | 2 | **écarté** : $n < 20\,000$, HiGP ne passe jamais en $\mathcal H^2$ ; et il faudrait une vraisemblance de Poisson, absente de HiGP |
| Chicago assault | 126 236 / 31 408 | 3 | `03_higp_chicago.ipynb`, rapport `rapports/chicago/` (comptages approchés par la transformation d'Anscombe) |

Les notebooks sont exécutés, sorties incluses. Les rapports LaTeX (en français) reprennent tous les résultats, les bilans de chaque partie, les hyperparamètres et la comparaison GP exact / HiGP.

**Natural sound** ($d = 1$). En 1D, un GP Matérn est exactement un filtre de Kalman : `kalman_matern.py` donne le GP **exact** sur les 59 309 points en une fraction de seconde, ce qui sert de vérité pour juger HiGP à pleine taille.
- Le GP exact (Matérn 5/2) reconstruit les trous avec une SMAE de 0,234 (interpolation linéaire : 0,373 ; Dong et al. : 0,20–0,23).
- Les $\mathcal H^2$ sont ≈ 50 fois plus rapides que le dense (20,7 s par évaluation à 59 309 points), mais le filtre de Kalman est encore 75 fois plus rapide, et exact.
- **HiGP échoue avec ses réglages par défaut** sur ce signal très peu bruité : l'estimation de $\log|\hat K|$ par quadrature de Lanczos (`niter = 10`) est biaisée quand la matrice est mal conditionnée, l'optimiseur part vers un bruit 30 fois trop petit, et la prédiction (CG à 50 itérations) ne converge plus. Avec `niter = 50` et 500 itérations de CG, c'est correct près de l'optimum, pas loin de lui. Avec le noyau RBF, HiGP trouve des hyperparamètres sensés (SMAE 0,216).

**Chicago assault** ($d = 3$). Agressions par cellule (17 × 26) et par semaine, 2004–2013, prévision des 2 dernières années.
- HiGP reproduit le GP exact sur 3 000 points ($2\times10^{-6}$), même avec ses réglages par défaut (bruit ≈ 40 % : matrice bien conditionnée).
- Les $\mathcal H^2$ coûtent 114 s par évaluation sur 113 613 points, contre ≈ 2 700 s estimées en dense ; la prédiction tient en 7,9 Go.
- Le GP apprend surtout une carte spatiale lissée, persistante dans le temps ; il bat une référence additive forte (cellule + tendance + saisons) d'environ 5 % en RMSE de prévision.

`numba` a été ajouté à `requirements.txt` pour le filtre de Kalman (reconstruire l'image Docker).

## Installation

HiGP ne publie des paquets que pour Linux x86_64 avec AVX-2. Tout tourne donc dans un conteneur Docker (natif sur un Mac Intel, sans émulation) :

```bash
docker compose up --build
```

puis ouvrir http://127.0.0.1:8888. Le dossier du projet est monté dans le conteneur sous `/work`.

Versions figées : HiGP 2025.11.3, NumPy 2.5.5, SciPy 1.18.1, PyTorch CPU ≥ 2.5.1, Python 3.12.

Deux réglages Docker Desktop comptent (*Settings → Resources*) : le nombre de cœurs, car HiGP est multithreadé, et la mémoire, car la prédiction est gourmande (voir plus bas).

## Lancer

**Le notebook.** L'exécuter dans l'ordre. Comptez environ 17 minutes sur 4 cœurs, dont 14 pour la section 6. Si des lignes `[FATAL]` apparaissent, redémarrez le kernel, relancez les sections 1 à 4, puis passez directement à la section 6 : le résultat de la section 5 est relu depuis `data/params_section5.json`.

**Le script de comparaison**, dans le conteneur, depuis `/work`, une fois le CSV téléchargé par le notebook :

```bash
python compare_h2_dense.py 50000 30 1
```

Les arguments sont `N`, le nombre d'itérations en dense, et `1` ou `0` pour activer ou non la prédiction en $\mathcal H^2$ (à désactiver à 100 000 points, faute de mémoire). Les résultats sont écrits au fur et à mesure dans `cmp<N>.json`.

## Choix de modélisation

- Positions projetées en km (projection équirectangulaire) pour garder $d = 3$.
- Temps multiplié par 475 km/jour, l'équivalence mesurée sur les données, puisque HiGP n'a qu'une seule longueur de corrélation.
- Split par stations : 20 % des stations, jamais vues à l'entraînement, servent de test.
- Cible $\log(1+y)$ standardisée, noyau Matérn 3/2, optimisation par Adam.
- Tout en **float64** : en float32, le préconditionneur de Nyström de HiGP échoue sur ces données (2 exécutions sur 3).

## Résultats principaux

Exécution complète sur une machine Linux à 4 cœurs, en float64. Le détail est dans la dernière cellule du notebook.

**HiGP reproduit le GP exact** (3 000 points, Matérn 3/2) :

| | Temps | $\ell$ (km) | bruit $s$ | RMSE | NLPD |
|---|---|---|---|---|---|
| GP exact (Cholesky) | 61,3 s | 426 | 0,412 | 0,914 | 1,318 |
| HiGP dense | 6,2 s | 417 | 0,411 | 0,915 | 1,318 |

À hyperparamètres identiques, les prédictions diffèrent d'au plus $1{,}4\times10^{-6}$.

**Les $\mathcal H^2$ passent à l'échelle** (une évaluation perte + gradient) :

| $n$ | $\mathcal H^2$ | dense | gain |
|---|---|---|---|
| 20 000 | 10,2 s | 21,5 s | ×2,1 |
| 50 000 | 29,3 s | 131,1 s | ×4,5 |
| 100 000 | 74,0 s | non mesuré | |

La pente log-log est d'environ 1,2 en $\mathcal H^2$ contre 2,0 en dense. Le script `compare_h2_dense.py`, lancé à part, donne 193 s en $\mathcal H^2$ contre 8 888 s en dense à 100 000 points. Ce temps dense paraît anormalement élevé : c'est 29 fois celui à 50 000 points au lieu des 4 fois attendues.

**Plus de données, meilleures prédictions** (hyperparamètres fixés, 300 points de test) : la RMSE passe de 0,821 à 3 000 points à 0,641 à 50 000 points (−22 %), et la NLPD de 1,223 à 0,979. Ça plafonne vers 35 000 points. À titre de comparaison, prédire la moyenne donne une RMSE de 1,011 et une NLPD de 1,430.

## Limites connues

- La documentation de HiGP décrit mal le bruit : le vrai modèle est $f^2\kappa + s\mathbf I$, et l'écart-type prédit inclut le bruit.
- La prédiction résout un système par point de test, et sa mémoire explose : 3,2 Go à 50 000 points, plus de 14 Go à 100 000. La prédiction est donc limitée à 50 000 points d'entraînement.
- Une seule graine, un seul split, et 300 points de test : les petits écarts ne sont pas significatifs.

## Références

- K. Dong, D. Eriksson, H. Nickisch, D. Bindel, A. G. Wilson, *Scalable Log Determinants for Gaussian Process Kernel Learning*, NeurIPS 2017.
- H. Huang, T. Xu, Y. Xi, E. Chow, *HiGP: A high-performance Python package for Gaussian Process*, arXiv:2503.02259, 2025.
- H. Huang, X. Xing, E. Chow, *H2Pack: High-performance H2 matrix package for kernel matrices using the proxy point method*, ACM TOMS, 2020.
