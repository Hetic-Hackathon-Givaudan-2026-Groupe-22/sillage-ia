# SILLAGE — M3 V2 : prévisions + persistance sur données **100 % réelles**

**État (2 décembre 2026) :** premier candidat opérationnel expérimental, **aucun modèle final commercialement certifié**. La classification M2 V4.3 et le CNN V1 restent gelés. L'évaluation du TEST M3 (23 concepts) n'a pas été ouverte.

## Réponse à la demande produit

Notre produit doit répondre par **concept + pays**, à une **date de décision** :

- Quelle est l'évolution attendue de l'**indice relatif de recherche** ? Valeurs M+1/M+3/M+6 issues du **CNN V1 déjà entraîné et évalué** ; trajectoire auxiliaire M+1…M+6 produite par le nouveau CNN V2.
- Quel est le diagnostic de **maintien de cet indice sur 6 mois** ? Accord conservateur entre le CNN V2 et une régression logistique indépendante (tous deux entraînés sur les mêmes observations GT150 réelles du TRAIN de développement). Conclusion positive, négative, **revue** ou **abstention**.
- Combien de mois ? Indicateur exploratoire borné **0–6 mois** et censuré à 6 ; **pas de durée commerciale certaine** ni extrapolation au-delà de l'horizon.
- Quelles preuves pour le RAG ? Dernière valeur observée, médiane récente, URL source, date, hash du GT150, normalisation, statut M2, scores non calibrés, projections identifiées comme telles.

Le module ne fait pas « M1/M2 → CNN → magie » : **M1 sélectionne, M2 contrôle**, M3 produit des prévisions et une conclusion prudente ; M5/RAG explique seulement à partir des preuves. Les poids numériques de M3 ne prennent pas M1/M2 comme caractéristiques historiques, car M2 est entraîné sur des observations jusqu'en octobre 2026 : les injecter rétrospectivement dans l'entraînement M3 créerait un risque de fuite.

## Livrables de ce ZIP

- `src/persistence_v2.py` : vraie préparation des six futures valeurs observées à partir des NPZ/CSV Phase 1, trois variantes CNN, baseline logistique, comparaison, abstentions, rapports. **Aucune donnée synthétique**.
- `src/predict_agent.py` : inférence sans `fit`, assemblage M1 + M2 gelé + CNN V1 + modèles V2 ; construit `agent_payloads.json`, `agent_summary.csv`, `run_manifest.json` ; toutes les sources sont identifiées.
- `pretrained/` : checkpoint CNN V2 déjà entraîné sur le TRAIN GT150 téléchargé dans cette conversation, régression logistique portable **JSON**, rapports et prédictions de validation réelles. Chaque artefact possède un SHA-256 dans le manifeste.
- `tests/test_real_gt150.py` : tests sur **vrais fichiers** Phase 1 uniquement (aucune métrique sur exemples synthétiques).
- `docs/RAPPORT_V2_REEL_ET_LIMITES.md` : protocole, résultats, réserves scientifiques et métier.
- `docs/CONTRAT_AGENT_RAG_V2.json` : schéma du premier agent et règles de non-hallucination.

## 1) Installer dans ton projet Windows

Extraire le ZIP **dans la racine** : `C:\Users\chadh\Projects\Givaudan\sillage-ia`. Le ZIP n'ajoute que `M3/persistance_v2/` et ne modifie aucun fichier M2 ou M3 précédent.

```bash
cd ~/Projects/Givaudan/sillage-ia
py -3.12 -m pip install -r M3/persistance_v2/requirements.txt
py -3.12 -m pytest M3/persistance_v2/tests/test_real_gt150.py -q
```

Les tests exigent les fichiers réels déjà générés dans `M3/runs/phase1_gt150_w24_001/`. Ils ne lisent pas les TEST 23.

## 2) Générer immédiatement des conclusions pour les 4 concepts M1 réels

Pré-requis : les précédents tests M1→M2 et M1→M2→CNN sont exécutés ; les fichiers suivants sont présents :

- `M3/integration_m1_m2_eval/runs/integration_courante_001/concepts_m1_selectionnes.csv`
- `M3/integration_m1_m2_eval/runs/integration_courante_001/predictions_m2_courantes.csv`
- `M3/runs/cnn_w24_v1/cnn1d_multihorizon_w24_state_dict.pt`
- GT150 source déjà versionnée sous `M2/data/collecte_gt150/GT150_TECH_20261201T115640Z/csv/`.

```bash
cd ~/Projects/Givaudan/sillage-ia
py -3.12 M3/persistance_v2/src/predict_agent.py --as-of 2026-10 --out M3/runs/agent_persistence_v2_oct2026_001
```

Lire ensuite :

- `M3/runs/agent_persistence_v2_oct2026_001/run_manifest.json`
- `M3/runs/agent_persistence_v2_oct2026_001/agent_summary.csv`
- `M3/runs/agent_persistence_v2_oct2026_001/agent_payloads.json` **→ entrée M5/RAG**.

**Attention à la date :** cette prédiction est **ancrée au 31 octobre 2026**, dernière observation de GT150, et non à la date actuelle de décembre 2026. Il faut une nouvelle collecte et une nouvelle évaluation à date pour des prévisions réellement actualisées.

Une sortie M2 en `REVUE_AMBIGUITE` empêche le pipeline de présenter une conclusion automatique. C'est notamment pertinent pour Dubai Chocolate.

## 3) Reproduire / optimiser à partir des vrais fichiers, sans écrasement

Le code déjà livré inclut un pré-entraînement, mais tu peux reproduire toi-même, dans un **nouveau dossier** :

```bash
py -3.12 M3/persistance_v2/src/persistence_v2.py \
  --phase1 M3/runs/phase1_gt150_w24_001 \
  --out M3/runs/persistence_v2_real_replay_001 \
  --epochs 20 --patience 5
```

La recherche compare **trois variantes**, ne voit jamais les 23 TEST et n'utilise que des labels de persistance **dérivés des six observations futures réelles**. Les données synthétiques de M2 sont totalement absentes de cet entraînement.

L'optimisation et la politique finale de consensus restent *choisies sur VALIDATION* : les mêmes 30 concepts ne sont plus un test indépendant. **Ne pas réouvrir ni optimiser sur les 23 TEST** avant le gel complet du système et du protocole.

## 4) À réaliser avant une offre commerciale

1. Définir avec Givaudan ce que « tendance durable » signifie en termes métier ; confirmer les conditions de réutilisation des exports Google Trends.
2. Rejouer sur exports Google Trends pris **à date** (normalisation rétrospective non neutre) et collecter des labels indépendants quand ils existent.
3. Geler toute sélection des seuils, du modèle et du périmètre, puis exécuter **une seule** évaluation finale TEST.
4. Quantifier erreur par pays, faibles signaux, nouveaux concepts, calibration, couverture des abstentions, et suivi des dérives.
5. Tester les garde-fous du RAG et la vérifiabilité des références avant présentation externe.

Consulter `docs/RAPPORT_V2_REEL_ET_LIMITES.md` pour les résultats précis.
