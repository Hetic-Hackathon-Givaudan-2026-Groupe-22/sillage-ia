# SILLAGE M2 V3.2 — préparation des bases GT150

Le script `preparer_m2_v32_bases_gt150.py` utilise les deux fichiers existants de ton ordinateur :

1. `SILLAGE_GT150_TECH_RELEASES/GT150_TECH_20261201T115640Z/csv/02_M3_M4_SERIES_94MOIS_TECH_PASS.csv`
2. `SILLAGE_ROUA_PUBLICATION_ISOLEE_20261201/sillage-ml/m2_classifier_v2/data/raw/reference_30_aliments_pistache_PROVISOIRE.csv`

Il crée un dossier inédit `SILLAGE_M2_V32_BASES_FIGEES_GT150_20261201/`, en lecture seule sur les sources :

- `00_SOURCES_ORIGINALES/` : copies identiques des deux sources.
- `01_BASE_MAITRE/` : toutes les 59 784 observations, tous les 147 concepts, colonne `split`, et index des 147 concepts contenant les 30 labels historiques.
- `02_SPLITS/` : 94 concepts entraînement (sans label), 23 concepts test non étiqueté, 30 concepts de validation historique (15 buzz/15 tendance).
- `03_AUDIT/` : contrôles d'effectifs, empreintes SHA256 et protocole.

La séparation est par concept entier (tous les mois, tous les pays), aléatoire à graine 42 et reproductible. Le jeu maître est destiné à l'archivage, **pas à l'entraînement** : pour éviter les fuites, l'entraînement doit lire exclusivement le split TRAIN.

## Exécution sous Git Bash

Extraire le ZIP directement dans `C:\Users\chadh\Projects\Givaudan\`, ou télécharger le script à cet emplacement, puis :

```bash
cd ~/Projects/Givaudan
py -3.12 preparer_m2_v32_bases_gt150.py
```

Si le dossier de sortie existe déjà, le script s'arrête sans modifier son contenu. Ne pas supprimer ni écraser les dossiers précédents. L'import dans un dépôt GitHub public des données Google Trends brutes dépend des droits de redistribution ; publier en priorité code, manifest, et résumés.

## Limites

La validation à 30 labels évalue l'accord avec des labels **historiques provisoires**. Les 30 cas ont pu influencer la conception des règles de M2 V3.1 : ils sont exclus de l'ajustement V3.2, mais ne sont pas une épreuve entièrement indépendante de l'historique du projet. Le test non étiqueté sur 23 concepts évalue la robustesse, **pas** l'accuracy. Les données synthétiques éventuelles devront être archivées séparément.
