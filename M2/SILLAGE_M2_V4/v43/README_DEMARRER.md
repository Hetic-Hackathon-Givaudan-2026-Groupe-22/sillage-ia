# SILLAGE — M2 V4.3, candidat de fiabilité

**Ce pack est additif** : décompresser dans `C:\Users\chadh\Projects\Givaudan`. Il ajoute uniquement `SILLAGE_M2_V4/v43/`. Aucun TRAIN, TEST, historique, 200 synthétiques réservés, modèle V4.1/V4.2 ni résultat existant n'est modifié.

## Objectif

- **Classificateur K-Means K=2** : réentraîné exclusivement sur les **94 concepts TRAIN réels**. La classe `buzz/tendance` est binaire **globale par concept**, pas par pays.
- **Détecteur d'incertitude** : refit sur **360 scénarios synthétiques clairs (buzz/tendance) + variantes atténuées conservant un signal exploitable + 32 ambiguïtés futures TRAIN**. Le modèle d'ambiguïté reste **entraîné sur des labels synthétiques**.
- **Saisonnalité et marchés divergents** : descriptifs (`context_saisonnier`, `context_pays_divergents`), **pas des labels d'incertitude par défaut**.
- Les **40 cas historiques `indetermine` (saisonnalité, divergences de marchés, signaux faibles)** restent archivés pour audit, **mais ne servent pas à superviser le nouveau détecteur** : leur label est contestable.
- **Qualité** : règles conservatrices séparées (`ABSTENTION_QUALITE`, `REVUE_QUALITE`, `SIGNAL_ANALYSABLE`). Aucune baisse de seuil réglée à partir des 23 TEST réels.
- **Émergence incertaine** : les 32 scénarios à futurs alternatifs servent à apprendre des exemples de précaution ; leur ambiguïté est **artificiellement construite et non une vérité métier**. Tout préfixe fini peut avoir plusieurs futurs possibles : cela limite la portée du test.

## Commandes Git Bash

```bash
cd ~/Projects/Givaudan
py -3.12 SILLAGE_M2_V4/v43/tests/test_v43_sanity.py
py -3.12 SILLAGE_M2_V4/v43/run_v43.py develop --run-id v43_dev_001 --dataset-id train_ambig_futur_v1
```

La seconde commande **ne lit ni les 23 TEST ni les 30 labels historiques, ni la réserve synthétique 200**. Le rapport est dans :

`SILLAGE_M2_V4/v43/runs/v43_dev_001/rapport_developpement_v43.json`

Pour le diagnostic **APRÈS** le développement, sans ajuster les seuils sur ce résultat :

```bash
py -3.12 SILLAGE_M2_V4/v43/run_v43.py audit-real --run-id v43_dev_001
```

Pour classifier un nouveau CSV compatible :

```bash
py -3.12 SILLAGE_M2_V4/v43/run_v43.py predict --run-id v43_dev_001 --input chemin/mon_csv.csv --out mon_dossier_sortie
```

## Format d'entrée universel

Colonnes obligatoires : `topic_id`, `country_iso2`, `period_start` (1er jour du mois, ex. `2026-10-01`), `value` (index 0–100).

Colonnes possibles : `source`, `source_url`, `query_original`, `normalization_scope_id`, `batch_id`, `is_synthetic` (**en inference réelle doit être False**). La série doit comporter **au moins 24 mois consécutifs**, sinon retour `ABSTENTION_QUALITE`. Les observations de différents mois et pays d'un même concept doivent rester groupées ; aucun mélange de labels.

## Sorties prévues pour FastAPI / M3 / RAG

- `topic_id`, `as_of_month`, `scope_classification` (global, **non spécifique au pays**)
- `classification` (`buzz`/`tendance`/null si insuffisant)
- `score_orientation_non_calibre` (pas une probabilité)
- `risque_ambiguite_synthetique_non_calibre` (pas une probabilité de risque réel)
- `qa_signal`, `operational_gate`, `decision_status`
- `context_saisonnier`, `context_pays_divergents`, `n_countries`
- `m2_version` et `provenance.json` avec hashes modèle et entrée.

Pour M3 CNN glissant : les caractéristiques de M2 doivent être **recalculées à chaque date historique `as_of_month` à partir du passé disponible**, jamais injecter une sortie fin-2026 dans des prédictions de 2024/25. Le CNN ne garantit pas de réparer une erreur M2 ; tester M3 seul et M3+M2 sur les mêmes splits et horizons.

## Limites scientifiques (obligatoires dans la documentation commerciale)

1. Le score de classification a des poids heuristiques, et le KMeans ne connaît pas les labels.
2. Le seuil du détecteur est choisi sur les **mêmes out-of-folds de développement** qui sont utilisés pour ses métriques. Ce n'est pas une validation finale indépendante.
3. Les 30 labels réels historiques ont influencé l'histoire du projet. Leur accord n'est pas une accuracy commerciale indépendante.
4. Les 23 concepts TEST ont déjà été analysés au cours du développement; ne pas les utiliser pour ajuster le seuil V4.3.
5. La réserve synthétique 200 contient des familles initialement `indetermine` dont les définitions sont contestables : **ne pas l'utiliser comme preuve de détection d'incertitude sans audit des labels**. Une seule ouverture d'un test réellement indépendant après pré-enregistrement.
6. Les indices Google Trends sont relatifs/normalisés et ne mesurent pas des ventes. Les amplitudes peuvent dépendre de la requête et de la fenêtre d'extraction.
7. Pas de certification de précision commerciale sur données réelles tant que les références métier indépendantes ne sont pas obtenues.
