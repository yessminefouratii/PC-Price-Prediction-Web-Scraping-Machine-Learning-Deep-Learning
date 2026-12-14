# PC Price AI — application web

Interface Streamlit de prédiction du prix des PC d'occasion sur **Tayara.tn**.
Elle charge le modèle final **XGBoost** et le préprocesseur du projet, puis
reproduit exactement le feature engineering du notebook `tayara2.ipynb`.

## Lancer l'application

Depuis la racine du projet (`C:\projetscrap\scrap 3`) :

```powershell
.venv-ds\Scripts\python.exe -m streamlit run web\app.py
```

Ou double-cliquez sur `run_web.bat` à la racine.

L'interface s'ouvre sur <http://localhost:8501>.

## Pages

| Page | Contenu |
|---|---|
| 🎯 **Estimation** | Formulaire (tous les composants choisis via des **listes** : type, marque, gamme, état, OS, gouvernorat, CPU, RAM, série et modèle GPU, stockage, écran, fréquence…), profils rapides (bureautique, gaming, pro, Apple), bouton **💰 Estimer le prix**, prix estimé, fourchette à 80 %, contexte marché, explication TreeSHAP et annonces comparables. |
| 📊 **Marché** | Distribution des prix, prix médian par marque, répartition par type de PC, prix par RAM, tendance mensuelle et prix par état. |
| 🧠 **Modèle** | Comparaison des modèles, justification du choix XGBoost, importance globale des variables, procédure de validation et limites. |
| ℹ️ **À propos** | Pipeline du projet, stack technique, commande de lancement et transparence méthodologique. |

## Fichiers

```text
web/
├── app.py                 # interface Streamlit (4 pages)
├── inference.py           # feature engineering + prédiction + TreeSHAP
├── requirements.txt       # dépendances
└── README.md

models/
├── best_model.pkl         # XGBoost final (400 arbres, depth 4)
├── app_config.json        # modalités, stats, métriques, importances
└── model_comparison.csv   # tableau comparatif des modèles

data/
├── preprocessor.pkl       # ColumnTransformer ajusté sur le train
├── dernierversion_ml.csv  # 775 annonces avec prix (marché + similaires)
└── feature_names.json     # 169 features encodées
```

## Contrat d'inférence

L'application construit **54 features brutes** :

- 11 catégories : type de PC, marque, gamme, marque/famille CPU, série GPU,
  type de stockage, état, OS, gouvernorat, quartier ;
- 20 numériques : génération CPU, RAM, SSD/HDD, stockage total, écran, Hz,
  numéro GPU, vendeur, âge, mois/jour, longueurs de texte, état ordinal,
  ratio stockage/RAM ;
- 12 booléens : tactile, batterie HS, défaut, écran inclus, garantie,
  vendeur pro, GPU dédié, SSD/HDD, gaming, pro, Apple ;
- 11 indicateurs de valeurs manquantes.

Le préprocesseur applique ensuite l'imputation, la standardisation et le
one-hot encoding appris **uniquement sur le train**, produisant les 169
colonnes attendues par XGBoost.

Points de cohérence reproduits depuis le notebook :

- `stockage_total_estime` vaut `0` (constante dans les données d'entraînement) ;
- le type de stockage est recalculé à partir des capacités SSD/HDD ;
- un fixe sans écran inclus a `ecran_pouces = 0` ;
- `est_apple`, `est_gaming` et `est_pro` sont dérivés de la marque, du GPU,
  de la gamme et du texte de l'annonce ;
- `age_jours` est borné à 0–365 et la date de publication est recalculée ;
- aucune variable de prix (`price`, `source_prix`, `prix_corrige_main`,
  `prix_suspect`, `prix_final`, `prix_log`) n'entre dans les features.

## Régénérer `models/app_config.json`

Si les données ou le modèle changent :

```powershell
.venv-ds\Scripts\python.exe scripts\prepare_web_artifacts.py
```

Le script recalcule les métriques du test, les quantiles de résidus (fourchette
de confiance), les modalités, les mappings marque → gamme, les importances
globales et les métriques de sélection CV.

## Tests rapides

```powershell
# Syntaxe
.venv-ds\Scripts\python.exe -m py_compile web\app.py web\inference.py

# Test de l'interface sans navigateur
.venv-ds\Scripts\python.exe -c "from streamlit.testing.v1 import AppTest; at=AppTest.from_file('web/app.py', default_timeout=180).run(); print('exceptions:', len(at.exception)); assert not at.exception"
```

## Limites

- L'estimation est **indicative** : elle ne remplace pas une expertise.
- La MAE de 480 DT correspond à une erreur relative médiane d'environ 23 %.
- Le modèle ne connaît ni la négociation finale, ni l'état exact, ni les
  accessoires ; 31,9 % de la variance du prix reste inexpliquée.
- Les annonces comparables proviennent du jeu d'entraînement historique et
  peuvent avoir été vendues depuis.
