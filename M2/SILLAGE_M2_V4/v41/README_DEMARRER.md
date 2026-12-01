# SILLAGE — M2 V4.1 : classification + qualité + détection d'ambiguïté

## Objectif

Cette version ne remplace **aucun** fichier V4. Elle crée de nouveaux résultats dans `SILLAGE_M2_V4/v41/runs/<run-id>/`.

1. **Classification binaire (inchangée)** : onze caractéristiques, score à poids fixes, `StandardScaler` + `KMeans` **K=2 fixe** (94 mois), entraînés uniquement sur les **94 concepts réels TRAIN**.
2. **Contrôle qualité** : règles explicites et prudentes de signal très faible, de dynamique et de couverture, *sans utiliser de labels* ; un faible niveau récent seul n'est pas assimilé à une mauvaise donnée.
3. **Détecteur d'ambiguïté** : ExtraTrees supervisé entraîné sur **400 concepts SYNTHÉTIQUES DEV**, dont 40 avec label `indetermine`. Il ne donne **PAS une probabilité réelle d'ambiguïté** : sortie synthétique exploratoire. Les features de ce détecteur sont calculées uniquement à partir des courbes et ne comprennent ni labels, ni identifiant de famille, ni prévisions futures.
4. **Politique opérationnelle** : `CLASSIFICATION_EXPLOITABLE_SOUS_RESERVE_VALIDATION_METIER`, `REVUE_MODELE`, `REVUE_QUALITE`, `REVUE_AMBIGUITE`, `ABSTENTION_QUALITE`. La classe binaire originale est conservée à titre de diagnostic même lorsque la décision doit être suspendue.

## Installation

Décompresser l'archive à la racine `C:\Users\chadh\Projects\Givaudan` : elle **ajoute uniquement** `SILLAGE_M2_V4/v41/`.

Pré-requis : V4 initialisé (`SILLAGE_M2_V4/data/GT150_V32_FIGE/`), et base synthétique 600 déjà présente (`SILLAGE_M2_V4/validation_synthetique/jeu_synthetique_600_v1/`). Python 3.12 avec `pandas`, `numpy`, `scikit-learn`, `joblib`.

## Étape 1 — Entraîner et comparer (MAINTENANT)

```bash
cd ~/Projects/Givaudan
py -3.12 SILLAGE_M2_V4/v41/run_v41.py develop --run-id v41_dev_001
```

Cette commande :
- vérifie les empreintes des données sources et des fichiers DEV ; contrôle les ensembles **94 / 23 / 30** disjoints ;
- réentraîne un **KMeans K=2 neuf** sur les 94 concepts non étiquetés ;
- utilise les 400 synthétiques pour entraîner le détecteur d'ambiguïté, avec **validation croisée stratifiée à 5 plis** pour comparer les seuils ;
- calcule les performances de la classification sur 360 scénarios synthétiques étiquetés, et celles de la revue sur 40 indéterminés ;
- produit les prédictions des 23 concepts réels sans labels et l'accord aux 30 références historiques ;
- ne lit **aucune des séries, labels ni descriptions des 200 scénarios réservés** ;
- écrit `rapport_v41.json`, plus les tableaux par étape.

**Ce qui n'est pas démontré** : le 30/30 hypothétique sur les labels historiques ne constituerait pas une précision métier indépendante ; la validation croisée du détecteur sur la même famille de générateur synthétique ne constitue pas un test hors distribution ; les cas `indetermine` synthétiques ne sont pas une vérité terrain de comportements commerciaux réels.

### Vérifier le rapport

```bash
py -3.12 - <<'PY'
import json
from pathlib import Path
p=Path('SILLAGE_M2_V4/v41/runs/v41_dev_001/rapport_v41.json')
d=json.loads(p.read_text(encoding='utf-8'))
for k in ('synthetic_dev_binary_accuracy_not_external','synthetic_dev_fn','synthetic_dev_fp','oof','threshold','historical_accuracy_agreement_not_independent','reserved_200_opened'):
    print(k,':',d.get(k))
PY
```

**Objectifs proposés pour la revue sur DEV, avant réserve** : rappel ambiguïté ≥80%, taux de revue sur étiquetés clairs ≤20%. Si la sélection de seuil indique `OBJECTIFS_DEV_NON_ATTEINTS`, **ne pas ouvrir les 200 réservés** : corriger d'abord sur DEV et entraîner une autre version, avec un autre run-id.

**Attention** : les mesures de performance après entraînement final du détecteur sur les 400 synthétiques (`in_sample_fullfit_metrics_not_test`) ne sont **pas des tests indépendants**. Utiliser prioritairement les valeurs `ambiguity_oof_5fold` et le rapport de sélection.

## Étape 2 — Gel après revue (PAS AVANT)

Quand les métriques DEV et les prédictions réelles ont été examinées et les règles retenues, exécuter :

```bash
py -3.12 SILLAGE_M2_V4/v41/run_v41.py freeze --run-id v41_dev_001
```

Le gel stocke les empreintes du modèle, du code et du manifeste synthétique. Il ne valide pas commercialement le modèle.

## Étape 3 — Test synthétique final UNE FOIS après gel

```bash
py -3.12 SILLAGE_M2_V4/v41/run_v41.py final --run-id v41_dev_001 --confirm-open-reserve
```

Cette commande charge **une seule fois** les 200 synthétiques réservés, sans aucun `fit()`, enregistre les faux négatifs, faux positifs, le taux de détection des `indetermine`, le taux de revues sur les cas clairs, et un `all_targets_passed` fondé sur les critères annoncés (F1≥95%, rappel tendance≥95%, rappel ambiguïté≥80%, revues claires≤20%). **Aucun réglage ultérieur n'est autorisé sur cette réserve** : en cas d'échec, présenter l'échec honnêtement ; créer un **nouveau** jeu indépendant pour une future validation finale.

## Étape 4 — Inférence sur de nouveaux CSV

```bash
py -3.12 SILLAGE_M2_V4/v41/run_v41.py predict --run-id v41_dev_001 \
  --input CHEMIN/NOUVELLES_SERIES.csv --out SILLAGE_M2_V4/v41/predictions/nouvelle_001
```

Colonnes obligatoires : `topic_id`, `country_iso2`, `period_start` (1er du mois), `value` (0..100). Chaque série exploitable doit couvrir au moins 24 mois consécutifs. `is_synthetic=False` si ce champ est fourni (ou omis pour les nouvelles données). L'inférence n'entraîne jamais le modèle. Le score de l'ambiguïté n'est **pas calibré** pour les données réelles.

## Interface M2 → M3

Le dossier `05_interface_m3` contient un exemple sur 23 concepts TEST `as_of_month=2026-10`. Il est **interdit de l'utiliser comme feature dans un entraînement de M3 sur des dates antérieures** : ce serait une fuite temporelle. Pour un backtest M3, recalculer la prédiction de M2 à chaque cutoff sans voir le futur et mesurer **M3 seul vs M3 avec M2**. La classification reste globale par concept, non spécifique par pays.

## Contrats de sortie

- `classification` : `buzz` ou `tendance` (score heuristique, pas probabilité).
- `operational_gate` : autorisation conditionnelle ou revue / abstention ; c'est la valeur à consulter avant de présenter la classe au client.
- `risque_ambiguite_synthetique_non_calibre` : score d'un détecteur entraîné exclusivement sur des séries générées ; **ne pas exposer comme % de confiance réel**.
- `qa_signal` : signal technique de couverture et d'intensité ; une valeur faible ne signifie pas automatiquement un buzz.
- `decision_status` : ancien drapeau V4, conservé pour comparaison et traçabilité.

## Pour une commercialisation réelle

Il restera à constituer **une vérité terrain métier indépendante**, étiquetée à l'aveugle et datée, idéalement avec plusieurs experts et des données réelles externes. Le jeu synthétique est un **banc d'essai**, pas une certification de prédiction de marché. Avant production : vérifier la dérive des recherches, la normalisation Google Trends dans le temps, et calibrer la politique de revue sur des cas réels.
