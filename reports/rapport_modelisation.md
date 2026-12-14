# Rapport de modelisation - prediction du prix des PC Tayara

> Ce fichier est la synthese generee par le notebook (section 17).
> Le rapport complet, avec la selection rigoureuse et l'application web, se trouve dans
> [`rapport_final.md`](rapport_final.md).

## Modeles compares

              Modele       MSE   MAE   RMSE  R2
             XGBoost 1071832.1 480.0 1035.3 0.7
       Random Forest 1306230.4 487.2 1142.9 0.6
     MLP (prix brut) 1265976.4 554.9 1125.2 0.6
HistGradientBoosting 1378990.8 556.7 1174.3 0.6
      MLP (prix log) 1085045.1 571.8 1041.7 0.7
 Regression lineaire 1403163.8 572.7 1184.6 0.6

## Validation croisee (5-fold, MAE en DT)

- Regression lineaire : 537.7 +/- 39.7 DT
- Random Forest : 440.3 +/- 44.0 DT
- HistGradientBoosting : 472.0 +/- 24.6 DT
- XGBoost : 428.2 +/- 28.1 DT
- MLP (prix brut) : 514.2 +/- 84.3 DT
- MLP (prix log) : 632.7 +/- 47.5 DT

## Modele retenu

- **XGBoost** : MAE=480.0 DT, RMSE=1035.3 DT, R2=0.681

## Justification

- XGBoost obtient la MAE la plus faible sur le jeu de test, tout en restant stable en validation croisee.
- La regression lineaire sert de reference : elle suppose une relation lineaire, ce qui est trop restrictif pour des prix de PC.
- Random Forest et HistGradientBoosting capturent les relations non lineaires entre RAM, GPU, stockage, ecran et prix.
- Le MLP est un reseau dense simple (2 couches cachees) : il represente la partie Deep Learning.
- La variante MLP sur prix_log illustre l'interet de la transformation log pour les reseaux.
- XGBoost (version 3.2.0) est installe dans l'environnement et constitue le modele final deploye.

## Fichiers produits

- `models/best_model.pkl` : modele final sauvegarde
- `models/best_model_meta.json` : nom du modele, transformation log, scores
- `models/model_comparison.csv` : tableau comparatif complet