# Rapport de finition du pretraitement Tayara

- Dataset d'entree : `dernierversion_features.csv` (1299 lignes, 44 colonnes)
- Doublons d'ID supprimes : 3
- Dataset propre : `dernierversion_features_clean.csv` (1296 lignes, 70 colonnes)
- Dataset ML : `dernierversion_ml.csv` (775 lignes avec prix cible)
- Prix cible : min=80, mediane=1200, max=15550 DT
- Prix suspects signales : 26 (conserveles, indicateur `prix_suspect`)
- Valeurs manquantes dans la matrice de modelisation : 0
- Split : 620 train / 155 test
- Features encodees : 169
- Baseline HistGradientBoosting : MAE=556.7 DT, RMSE=1174.3 DT, R2=0.590
- Baseline moyenne : MAE=1024.0 DT

## Repartition du type de PC

type_pc
fixe          719
portable      513
tout_en_un     37
inconnu        27

## Repartition des marques

marque
hp           394
dell         240
lenovo       155
assemble     125
apple         92
asus          78
inconnu       50
discovery     39
msi           33
acer          28
autre         21
samsung       11
microsoft      9
gigabyte       7
toshiba        7
nec            7

## Repartition de l'etat

etat
inconnu       714
tres_bon      297
bon           107
comme_neuf     90
neuf           88

## Repartition du type de stockage

type_stockage
inconnu    721
ssd        394
hdd        147
ssd_hdd     33
emmc         1

## Correlations avec le prix (top 12)

ram_go                  0.593
gpu_numero              0.496
ssd_go                  0.427
ecran_hz                0.364
cpu_generation          0.265
stockage_go_log         0.262
etat_ordre              0.262
stockage_total_go       0.245
nb_annonces_vendeur    -0.219
nb_mots_description     0.202
ratio_stockage_ram     -0.198
longueur_description    0.188

## Fichiers produits

- `dernierversion_features_clean.csv` / `.xlsx` : dataset complet nettoye (NaN conserves)
- `dernierversion_ml.csv` : lignes avec prix + features imputees, pretes pour un pipeline
- `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` : matrices encodees
- `preprocessor.pkl` : imputation + one-hot + standardisation
- `feature_names.json` : noms des colonnes encodees
- `model_columns.json` : listes des colonnes cat/num/bool

## Notes

- `price`, `source_prix`, `prix_corrige_main` et `prix_suspect` sont conserves dans le dataset propre pour l'audit, mais exclus des features.
- `prix_log` est la cible transformee (log1p), pas une feature.
- `dernierversion_ml.csv` ne contient aucune colonne de construction du prix.