# SILLAGE × Givaudan — enrichissement Google Trends (+60 concepts) sans perte de la V1

**Date : 1 décembre 2026**  
**Cible :** conserver les 30 concepts d'origine et ajouter 60 nouveaux concepts sélectionnés dans le lexique OFF/Japon V3. **90 concepts = cible, pas un résultat de collecte déjà atteint.**  
**Données réelles nouvellement collectées dans ce kit : 0 série, 0 observation.**

## 1. Livré immédiatement

- `CATALOGUE_60_NOUVEAUX_CONCEPTS.csv` : 60 concepts, IDs sans collision avec les 30 concepts historiques, familles thématiques, synonymes de référence, avertissements de polysémie, statut de validation explicite.
- `PLAN_300_SERIES_5_MARCHES.csv` : 60 concepts × FR, US, JP, KR, AE, un terme par périmètre de normalisation, liens Google Trends Explore et nom du fichier CSV à importer.
- `MANIFEST_CATALOGUE.json` : volumes **prévisionnels** et empreintes SHA-256 des fichiers de sélection.
- `sillage_gt_v2_plus60.py` : lecture de l'historique en mode **SQLite read-only**, collecte optionnelle, import QA et assemblage **dans un dossier séparé**.

**Provenance des concepts :** 207 candidats lexicaux du fichier `off_flavor_lexicon_global_v3.json` créé précédemment, lui-même issu du travail OFF/Japon; nous en avons retenu 60 ne partageant pas d'ID canonique avec les 30 sujets Google Trends historiques. Ce choix n'atteste pas d'une hausse de recherches.

**Important :** les suggestions de traductions FR/JP/KR ne sont **pas utilisées automatiquement** et doivent être vérifiées avant tout nouveau périmètre de recherche. Les requêtes principales sont en anglais et leur couverture d'un marché non anglophone peut être faible.

## 2. Installation dans ton dossier Givaudan

Extraire le **dossier complet** `SILLAGE_GT_V2_PLUS_60_2026-12-01` à la racine de :

`C:\Users\chadh\Projects\Givaudan\`

Puis, dans Git Bash :

```bash
cd /c/Users/chadh/Projects/Givaudan
py -3.12 SILLAGE_GT_V2_PLUS_60_2026-12-01/sillage_gt_v2_plus60.py status --root .
```

Attendu : `30 concepts`, `12784 lignes` historiques ; `60 concepts` nouveaux ; `0 / 300 fichiers` si aucune collecte n'a commencé.

Le script choisit le fichier existant `SILLAGE_DATA_MASTER_V1/04_master/global_v3/FULL_*/sillage_global_evidence_v3.sqlite` en lecture seule. Si absent, il utilise l'ancien fichier `SILLAGE_DATA_MASTER_V1/04_master/build_*/sillage_data_master.sqlite`. Tu peux préciser `--master chemin/vers/fichier.sqlite`.

## 3. Collecter les données — deux possibilités

### A. Depuis Google Trends Explore (CSV, si la fonctionnalité est disponible)

Ouvrir les liens dans `PLAN_300_SERIES_5_MARCHES.csv` ; exporter le graphique **Évolution de l'intérêt** depuis l'interface Google Trends pour **un seul terme**, le pays et la période indiqués. Nommer le fichier comme dans la colonne `expected_filename`, par exemple :

`GT__black_sesame__FR.csv`

Placer les fichiers dans :

`SILLAGE_GT_V2_PLUS_60_2026-12-01/raw_downloads/`

Le CSV doit avoir une seule série mensuelle. Si le site fournit d'autres colonnes, fréquences ou périodes, le programme rejette ces cas plutôt que de les convertir sans justification.

### B. Collecte optionnelle automatisée avec `pytrends` (client tiers non officiel)

La **version alpha de l'API officielle Google Trends est sur accès anticipé** et son historique n'englobe pas tout 2019–2026. `pytrends` utilise les interfaces non officielles et peut être indisponible ou bloqué. Ne pas considérer cet outil comme un accès autorisé garanti ; respecter les règles applicables à l'accès et à la réutilisation.

Installer seulement si tu choisis cette méthode :

```bash
py -3.12 -m pip install pytrends
```

Tester un lot de 5 recherches :

```bash
py -3.12 SILLAGE_GT_V2_PLUS_60_2026-12-01/sillage_gt_v2_plus60.py collect --root . --max-series 5
```

Si Google répond et si la collecte est permise, reprendre les recherches manquantes :

```bash
py -3.12 SILLAGE_GT_V2_PLUS_60_2026-12-01/sillage_gt_v2_plus60.py collect --root . --max-series 300
```

Le script ne fait **aucune rotation de proxy, d'identité, de cookie ou de contournement**. Il **s'arrête** sur une limitation 429 ou une interdiction 403. Il ne relance pas les fichiers déjà enregistrés. Le statut réel est conservé dans `COLLECTE_ETAT_LOCAL.json` ; l'apparition de ce fichier ne signifie pas que les 300 séries existent.

> **Ne pas lancer une session de 300 requêtes avant d'avoir examiné les cinq premières et les conditions d'accès.** Les 300 requêtes représentent une cible, pas un engagement de disponibilité ni de délai.

## 4. Nettoyer/assembler (sans modifier aucune base existante)

Après avoir reçu des CSV, lancer :

```bash
py -3.12 SILLAGE_GT_V2_PLUS_60_2026-12-01/sillage_gt_v2_plus60.py assemble --root .
```

Un nouveau dossier versionné est créé dans `SILLAGE_GT_V2_60_RUNS/ASSEMBLAGE_.../` :

1. `01_GOOGLE_TRENDS_HISTORIQUE_30_REFERENCE_COPIE.csv` — copie dérivée des 30 historiques ; **SQLite source inchangée**.
2. `02_GOOGLE_TRENDS_NOUVEAUX_60_PARTIEL.csv` — seules les observations réellement importées et techniquement lisibles ; zéro donnée inventée.
3. `03_GOOGLE_TRENDS_30_PLUS_NOUVEAUX_JOINTURE_TECHNIQUE.csv` — assemblage technique ; ne pas appeler ceci « 90 concepts validés » avant contrôle de couverture.
4. `04_M1_LONG_FORMAT_CANDIDAT_NON_VALIDE.csv` — format long correspondant aux colonnes requises par M1 (`ingredient`, `country`, `date`, `source`, `metric`, `value`, `normalization_scope`, `is_synthetic`, `source_url`). **Candidat technique, pas release**.
5. `05_LIGNES_REJETEES_NOUVELLES.csv` — valeurs censurées `<1`, lignes hors période, semaines non mensuelles, dates invalides, recherches non conformes, etc.
6. `06_CONTROLE_SERIES.csv` — couverture par concept et marché.
7. `07_BILAN_ASSEMBLAGE_QA.json` — nombres **effectivement collectés**, raisons de rejet, `is_release_ready=false`.
8. `08_MANIFEST_SHA256.json` — empreintes des exports.

## 5. Restrictions scientifiques et de publication

- **Les 30 anciens concepts et leurs 12 784 observations ne doivent pas être réécrits ou recalibrés.** Ils servent de baseline figée.
- **Un indice Google Trends n'est ni une vente ni un volume absolu de demande.** Sa normalisation dépend de la requête, du pays et de la fenêtre d'export.
- **Éviter d'agréger les indices de requêtes/exports indépendants comme s'ils partageaient une échelle absolue.** Pour le CNN 1D, apprendre par séries et vérifier les normalisations à l'intérieur des folds.
- **Ne pas créer des zéro artificiels**, ne pas remplir un mois manquant sans indicateur. Un `0` Google Trends signifie indice relatif faible/supprimé, pas « aucune recherche ».
- **Pas d'entraînement CNN dans ce kit.** M3 Last Value reste baseline et toute amélioration doit être vérifiée hors échantillon temporel, en évaluant le risque de normalisation à posteriori.
- Le module M2 reste une expérimentation avec labels provisoires ; 60 nouveaux concepts ne créent pas automatiquement des labels `buzz` / `durable`.
- Contrôler les droits de réutilisation et de redistribution des données Google Trends avant de déposer des exports réels sur GitHub public ou de combiner avec des données propriétaires.

## 6. Résultats des tests locaux

- Validation de la présence des **30** anciens sujets et des **12 784** observations dans la base master référencée.
- Validation de l'absence de collision des **60** nouveaux IDs.
- Validation du plan de **300** couples sujet–pays.
- **Test sur faux CSV temporaires** : import de 2 formats (CSV Google Explore et CSV pytrends), rejet des valeurs `<1`, des dates hors période et des en-têtes ne correspondant pas au terme attendu.
- **Aucune donnée de test fictive n'est incluse dans les exports livrés.**

## 7. Sources

- Programme alpha officiel : https://developers.google.com/search/apis/trends
- Interface Explore : https://trends.google.com/trends/explore
- Jeu historique et lexique : sources locales SILLAGE V1/V3 existantes, dont `BILAN_QA_GLOBAL_V3.json`.
