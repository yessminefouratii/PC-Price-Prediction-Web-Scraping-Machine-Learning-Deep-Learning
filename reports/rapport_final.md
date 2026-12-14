# Rapport final — PC Price AI

**Prédiction du prix des PC d'occasion sur Tayara.tn**  
Projet Data Science · Décembre 2026

---

## 1. Contexte et objectif

Le marché tunisien des PC d'occasion est actif sur Tayara.tn, mais les prix affichés sont très hétérogènes : un même modèle peut varier du simple au double selon l'état, la configuration, la localisation ou le vendeur. L'objectif du projet est de construire un modèle capable d'estimer le **juste prix** d'un PC à partir de ses caractéristiques, puis de l'exposer dans une application web utilisable par un acheteur ou un vendeur.

La cible est `prix_final`, exprimée en dinars tunisiens. Les variables de prix (`price`, `source_prix`, `prix_corrige_main`, `prix_suspect`) et les identifiants sont strictement exclus des features.

## 2. Données

- **2 039 annonces** brutes collectées sur Tayara.tn.
- **775 annonces avec un prix valide** après nettoyage et dédoublonnage.
- **54 features brutes** : 11 catégorielles, 20 numériques, 12 booléennes et 11 indicateurs de valeurs manquantes.
- **169 features encodées** après imputation, standardisation et one-hot encoding.
- **Split stratifié 80/20** sur cinq tranches de prix : **620 annonces d'entraînement**, **155 de test** (`random_state=42`).

Le préprocesseur est ajusté **uniquement sur le train**, puis appliqué au test. Cette séparation évite toute fuite d'information.

## 3. Préparation et analyse exploratoire

Le nettoyage a porté sur :

- la normalisation des marques, gammes, processeurs, GPU, stockages et systèmes d'exploitation ;
- l'extraction de la RAM, des capacités SSD/HDD, de la taille et de la fréquence d'écran ;
- la construction de variables métier : `est_gaming`, `est_pro`, `est_apple`, `a_gpu_dedie`, `ratio_stockage_ram`, `etat_ordinal`, `age_jours` ;
- le contrôle des valeurs extrêmes, conservées lorsqu'elles correspondent à de vraies annonces (stations de travail, PC gaming haut de gamme).

L'analyse exploratoire met en évidence :

- une distribution **très asymétrique** : médiane 1 200 DT, moyenne 1 502 DT, maximum 15 550 DT ;
- 10 % des annonces sous 299 DT et 10 % au-dessus de 2 990 DT ;
- des prix médians plus élevés pour les marques gaming/assemblées et les configurations récentes ;
- un effet net du GPU, de la famille CPU et de la génération CPU ;
- un effet plus modéré de la RAM et du stockage, souvent corrélé à la gamme.

## 4. Modélisation

### 4.1 Modèles comparés

Six modèles ont été évalués sur le même jeu de test : trois modèles classiques, un boosting, et deux réseaux de neurones denses (MLP), soit la composante Deep Learning demandée.

| Modèle | MSE (DT²) | MAE (DT) | RMSE (DT) | R² |
|---|---:|---:|---:|---:|
| **XGBoost** | **1 071 832** | **480,0** | **1 035,3** | **0,681** |
| Random Forest | 1 306 230 | 487,2 | 1 142,9 | 0,611 |
| MLP (prix brut) | 1 265 976 | 554,9 | 1 125,2 | 0,623 |
| HistGradientBoosting | 1 378 991 | 556,7 | 1 174,3 | 0,590 |
| MLP (prix log) | 1 085 045 | 571,8 | 1 041,7 | 0,677 |
| Régression linéaire | 1 403 164 | 572,7 | 1 184,6 | 0,582 |

### 4.2 Validation croisée 5-fold sur le train

| Modèle | MAE CV (DT) | Écart-type (DT) |
|---|---:|---:|
| **XGBoost** | **428,2** | **28,1** |
| Random Forest | 440,3 | 44,0 |
| HistGradientBoosting | 472,0 | 24,6 |
| MLP (prix brut) | 514,2 | 84,3 |
| Régression linéaire | 537,7 | 39,7 |
| MLP (prix log) | 632,7 | 47,5 |

### 4.3 ML classique vs Deep Learning

XGBoost obtient la meilleure MAE en validation croisée (428,2 ± 28,1 DT) et la meilleure MAE sur le test (480,0 DT). Random Forest confirme la pertinence des méthodes à base d'arbres sur des données tabulaires de taille modeste.

Les MLP sont moins performants et plus instables : le MLP sur prix brut obtient 554,9 DT de MAE et un écart-type de 84,3 DT en CV. Le MLP sur prix log améliore le RMSE (1 041,7 DT) mais dégrade fortement la MAE (571,8 DT), car la transformation logarithmique privilégie les erreurs relatives et pénalise les petits prix. Avec seulement 620 annonces d'entraînement, un modèle gradient boosting régularisé reste plus adapté qu'un réseau dense.

## 5. Sélection rigoureuse et résultat final

La règle de sélection a été fixée **avant** l'évaluation finale :

> Retenir le candidat qui obtient la **MAE de validation croisée 5-fold la plus faible sur le train**.

Deux variantes de XGBoost ont été comparées :

| Candidat | MAE CV (DT) | MAE test (DT) | RMSE test (DT) | R² test |
|---|---:|---:|---:|---:|
| **XGBoost base** (400 arbres, depth 4) | **428,17 ± 28,12** | **480,0** | **1 035,3** | **0,681** |
| XGBoost amélioré (800 arbres, depth 6) | 428,39 ± 36,63 | 462,9 | 1 082,5 | 0,651 |

La variante améliorée obtient une meilleure MAE sur le test, mais elle est **écartée** : sa MAE de validation croisée est légèrement supérieure (428,39 contre 428,17 DT), et l'écart de 0,2 DT est très inférieur à la variabilité des folds. Choisir sur le test aurait constitué une fuite d'information et biaisé l'estimation de la performance. Le modèle de base, plus simple, est donc retenu.

**Performance finale sur le test indépendant (155 annonces) :**

- **MSE** : 1 071 832 DT²
- **MAE** : 480,03 DT
- **RMSE** : 1 035,29 DT
- **R²** : 0,681
- **Erreur absolue relative médiane** : 22,9 %

Le R² de 0,681 signifie que le modèle explique 68,1 % de la variabilité des prix ; 31,9 % reste inexpliquée par les variables disponibles.

## 6. Application web

L'application **Streamlit** charge le modèle final et le préprocesseur, puis reproduit le feature engineering du notebook. Elle ne réentraîne rien.

**Pages disponibles :**

- **Estimation** : formulaire complet, profils rapides (bureautique, gaming, pro, Apple), prix estimé, fourchette à 80 %, contexte marché, contributions TreeSHAP, annonces comparables et export CSV.
- **Marché** : distribution des prix, prix médian par marque, répartition par type de PC, prix par RAM, tendance mensuelle et prix par état.
- **Modèle** : comparaison ML/DL, justification du choix XGBoost, importance globale des variables, procédure de validation et limites.
- **À propos** : pipeline, stack technique, commande de lancement et transparence méthodologique.

**Lancement** (depuis la racine du projet) :

```powershell
.venv-ds\Scripts\python.exe -m streamlit run web\app.py
```

ou double-clic sur `run_web.bat`, puis <http://localhost:8501>.

**Formulaire** : la page Estimation est encadrée dans un `st.form` avec le bouton **💰 Estimer le prix**. Tous les composants matériels (type, marque, gamme, état, OS, gouvernorat, CPU, RAM, série GPU, modèle GPU, stockage, écran, fréquence…) se choisissent via des listes, puis la prédiction est recalculée après validation. Les profils rapides restent disponibles en un clic.

**Fourchette de confiance** : les quantiles 10 % et 90 % des résidus du test sont -542,34 DT et +559,28 DT. La fourchette affichée est donc `prix estimé - 542 DT` à `prix estimé + 559 DT`, bornée à 0.

**Test de fumée** (section 20 du notebook) :

- Bureautique HP : 1 390 DT, fourchette 848–1 950 DT ;
- Gaming ASUS : 2 936 DT, fourchette 2 394–3 495 DT ;
- MacBook Air M2 : 2 747 DT, fourchette 2 204–3 306 DT ;
- additivité TreeSHAP vérifiée : somme des contributions + biais = prédiction (écart 0,0015 DT).

## 7. Limites

- **Taille de l'échantillon** : 775 annonces avec prix, dont 620 pour l'entraînement. Les modèles profonds manquent de données pour exprimer leur potentiel.
- **Variance inexpliquée** : 31,9 % de la variabilité reste hors de portée. Une partie dépend de facteurs absents des annonces (négociation, état réel, accessoires, urgence de la vente).
- **Erreur hétérogène** : une MAE de 480 DT n'a pas le même impact relatif sur un PC à 800 DT que sur un PC à 4 000 DT ; l'erreur relative médiane de 22,9 % le rappelle.
- **Dérive temporelle** : le marché évolue ; le modèle est entraîné sur un historique donné et devra être réentraîné périodiquement.
- **Localisation** : les effets de quartier et de gouvernorat peuvent refléter des spécificités de l'échantillon et ne sont pas nécessairement causalement interprétables.
- **Annonces comparables** : elles proviennent du jeu d'entraînement historique et peuvent avoir été vendues depuis.
- **Usage** : l'estimation est **indicative** et ne remplace pas une expertise ou une négociation réelle.

## 8. Reproductibilité

**Environnement** : Python 3.11, `.venv-ds`, XGBoost 3.2.0, scikit-learn 1.9.1, Streamlit 1.68.0, Altair 6.3.0.

**Notebook** : `notebooks/tayara2.ipynb`, 63 cellules, sections 1 à 20. La section 20 vérifie les artefacts, teste trois profils et contrôle l'additivité TreeSHAP.

**Artefacts principaux** :

```text
data/
├── preprocessor.pkl          # ColumnTransformer ajusté sur le train
├── X_train.csv, X_test.csv   # 620 / 155 lignes, 169 features encodées
├── y_train.csv, y_test.csv   # cible prix_final
└── dernierversion_ml.csv     # 775 annonces avec prix

models/
├── best_model.pkl            # XGBoost final (400 arbres, depth 4)
├── best_model_meta.json      # nom, métriques, absence de log
├── model_comparison.csv      # comparaison des six modèles
└── app_config.json           # configuration complète de l'application

web/
├── app.py                    # interface Streamlit (4 pages)
├── inference.py              # features, prédiction, intervalle, TreeSHAP
├── requirements.txt
└── README.md
```

**Vérifications réalisées** :

- exécution complète du notebook dans un noyau neuf, sans erreur ;
- test de l'interface avec `streamlit.testing.v1.AppTest` : aucune exception, navigation et presets fonctionnels ;
- démarrage réel du serveur Streamlit et réponse HTTP 200 ;
- contrôle de l'additivité TreeSHAP ;
- contrôle de cohérence entre `best_model.pkl`, `preprocessor.pkl` et `app_config.json`.

## 9. Conclusion

Le projet couvre l'ensemble de la chaîne : collecte, nettoyage, feature engineering, analyse exploratoire, modélisation ML et DL, sélection rigoureuse, évaluation unique sur un test indépendant et déploiement web.

Le modèle final, **XGBoost (400 arbres, profondeur 4)**, atteint une **MAE de 480 DT**, un **RMSE de 1 035 DT** et un **R² de 0,681** sur 155 annonces jamais utilisées pour la sélection. Il est exposé dans une application Streamlit qui fournit une estimation, une fourchette de confiance, une explication locale des facteurs et un contexte de marché.

La démarche privilégie la **rigueur méthodologique** plutôt que le score le plus flatteur : le modèle n'a pas été choisi sur le test, aucune variable de prix n'a fuité dans les features, et les limites de l'estimation sont explicitées dans l'interface comme dans ce rapport.
