# SILLAGE M2 V4.3 — Test final de la réserve synthétique

Ce complément **n'entraîne aucun modèle**. Il utilise `v43_dev_001/01_models/modele_v43.joblib`, déjà entraîné et audité sur les données réelles.

## Installation

Décompresser l'archive dans `C:\Users\chadh\Projects\Givaudan` en gardant la structure. Aucun ancien fichier n'est remplacé : le pack ajoute uniquement `SILLAGE_M2_V4/v43/evaluation_finale/`.

Depuis Git Bash :

```bash
cd ~/Projects/Givaudan

# 1. Gel du modèle et du protocole : ne lit PAS les 200 réservés
py -3.12 SILLAGE_M2_V4/v43/evaluation_finale/test_final_v43.py freeze --run-id v43_dev_001

# 2. Ouverture UNIQUE du holdout après gel : PAS de fit
py -3.12 SILLAGE_M2_V4/v43/evaluation_finale/test_final_v43.py evaluate --run-id v43_dev_001 --confirm-open-reserve
```

La première commande inscrit `GEL_AVANT_RESERVE_V43.json` dans le dossier du run. La seconde produit `05_TEST_FINAL_RESERVE_SYNTH_200_V43/` avec matrice de confusion, erreurs individuelles, revue opérationnelle et rapport final. Les fichiers existants ne sont jamais écrasés.

## Validité scientifique

- **120 scénarios réservés** (`buzz`: 60, `tendance`: 60) : on peut mesurer l'accord avec leurs **labels synthétiques**, la matrice de confusion, l'accuracy, le F1, le rappel des tendances et le taux de revue.
- **80 scénarios initialement appelés `indetermine`** : ils représentent saisonnalité, pays divergents ou faible signal. V4.3 a abandonné ces cas comme définition de l'incertitude de futur. On les conserve donc **uniquement comme diagnostics de comportement**, sans les compter comme vrais positifs/négatifs pour le détecteur d'ambiguïté.
- Le **sixième objectif, rappel sur de véritables incertitudes de futur**, nécessite un jeu réservé supplémentaire de cas incertains correctement définis, élaboré **sans examiner les résultats du modèle sur ce jeu**. L'OOF 32/32 de développement n'est pas une validation finale indépendante.
- Les 23 concepts TEST réels n'ayant pas de labels indépendants, il est impossible de calculer une précision commerciale réelle sur ces concepts.
- Si des critères échouent, **ne pas ajuster les paramètres à partir de cette réserve** puis redéclarer la même réserve indépendante. Conserver les résultats, créer un nouveau développement et un nouveau test réservé.
- `as_of` historique : toute intégration à M3 doit reconstruire les informations à la date de prévision, sans exploiter les observations ultérieures.
