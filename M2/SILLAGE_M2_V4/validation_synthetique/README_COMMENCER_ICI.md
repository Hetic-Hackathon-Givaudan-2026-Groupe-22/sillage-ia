# SILLAGE M2 V4 — Jeu synthétique de validation V1

**600 concepts artificiels**, représentant **2 562 séries concept × pays** de **94 mois** du 01/2019 au 10/2026, soit **240 828 observations**. Une réserve de **30 744 observations futures artificielles** (12 mois par série, 11/2026 à 10/2027) est stockée dans des fichiers distincts et n'est jamais envoyée au classificateur.

**Cette base ne contient AUCUN ingrédient ou comportement de recherche réel.** Les valeurs 0–100 simulent des indices relatifs, pas des volumes Google Trends. La validité métier commerciale doit toujours être évaluée sur les 30 références historiques (provisoires) et sur les 23 concepts réels annotés indépendamment.

## Installation sans risque

Extraire ce ZIP **dans `C:\Users\chadh\Projects\Givaudan`** en conservant le chemin interne `SILLAGE_M2_V4/validation_synthetique/`. Ne pas extraire dans `runs/`. Ce pack n'écrase pas `src/`, `run_m2_v4.py`, `data/GT150_V32_FIGE/`, ni `runs/essai_001/`.

L'archive contient **les CSV déjà générés**, avec SHA-256. Il n'est pas nécessaire de relancer le générateur.

```bash
cd ~/Projects/Givaudan

# 1) Vérifier les données et les empreintes SHA-256
py -3.12 SILLAGE_M2_V4/validation_synthetique/tests/verifier_jeu_synthetique.py

# 2) TEST DE DÉVELOPPEMENT : V4 existant, AUCUN réentraînement
py -3.12 SILLAGE_M2_V4/validation_synthetique/evaluer_m2_v4_synthetique.py evaluate \
  --run-id essai_001 --split developpement --experiment-id synth_dev_001
```

Une fois les résultats examinés et **le modèle figé** pour une évaluation finale sur les scénarios jamais utilisés pour l'ajustement :

```bash
# 3) Empreinte de gel du modèle : contrôle de l'intégrité de l'artefact existant
py -3.12 SILLAGE_M2_V4/validation_synthetique/evaluer_m2_v4_synthetique.py freeze --run-id essai_001

# 4) Ouvrir la réserve une seule fois après gel
py -3.12 SILLAGE_M2_V4/validation_synthetique/evaluer_m2_v4_synthetique.py evaluate \
  --run-id essai_001 --split reserve --experiment-id synth_final_001
```

**Ne lancer les étapes 3–4 qu'après clôture de la phase de développement**, sinon la réserve cesse d'être un test final propre. La commande refuse d'écraser un gel ou une évaluation déjà existante. Si l'on améliore V4, créer un **nouveau `run-id`/modèle** : ne jamais remplacer `essai_001`.

## Splits et scénarios

| Comportement simulé | Label par construction | Développement | Réserve |
|---|---|---:|---:|
| Pic viral suivi d'une chute | buzz | 60 | 20 |
| Plusieurs rebonds puis déclin | buzz | 60 | 20 |
| Repli lent après adoption temporaire | buzz | 60 | 20 |
| Croissance progressive | tendance | 60 | 20 |
| Plateau d'intérêt durable | tendance | 60 | 20 |
| Pic initial suivi d'un socle durable | tendance | 60 | 20 |
| Saisonnalité récurrente, difficile à qualifier | indetermine | 14 | 26 |
| Signal très faible / zéros | indetermine | 13 | 27 |
| Marchés affichant des directions opposées | indetermine | 13 | 27 |
| **Total** | | **400** | **200** |

Les 200 concepts réservés sont **plus difficiles par construction** : événements locaux supplémentaires, bruit, saisonnalité et émergences plus tardives. Il ne s'agit pas des mêmes courbes avec simplement un nouveau tirage aléatoire.

## Séparation stricte — à respecter

- `data/developpement_400/series_m2_developpement_400.csv` : **X** accessible pour les diagnostics. Aucune colonne de label.
- `data/developpement_400/labels_developpement_400.csv` : références générées **par le processus synthétique**, sans utiliser M2.
- `data/reserve_200/series_m2_reserve_200.csv` : données de la réserve, sans label dans X ; ne pas analyser avant le gel.
- `data/reserve_200/NE_PAS_OUVRIR_AVANT_GEL_labels_reserve_200.csv` : références scellées **par convention procédurale**, pas par chiffrement.
- `data/.../FUTUR_SIMULE_12M...csv` : observations artificielles des 12 mois suivants, séparées de X. Servent à un diagnostic d'avenir, **pas** à classer à la date limite.
- `generator/` : code complet versionné, graine `20261201` ; `manifest_sha256.json` contient les empreintes et la traçabilité.

## Que mesurent les scores ?

Le script produit `accuracy`, `balanced_accuracy`, `F1 macro`, précision/rappel de `buzz` et `tendance`, `matrice_confusion.csv`, `erreurs_individuelles.csv`, le diagnostic de chaque scénario et le taux `A_REVOIR` sur les cas indéterminés.

Les scénarios `indetermine` sont **exclus du dénominateur accuracy/F1** et utilisés pour tester la prudence : un système commercial devrait signaler leur ambiguïté, voire s'abstenir. Le modèle actuel émet toujours un label binaire et `A_REVOIR`, sans abstention réelle.

Une baseline très simple (`med_active_fraction >= 0.50`) est calculée pour comparaison descriptive ; elle ne sert ni à générer les labels ni à entraîner le modèle.

## Limites scientifiques et commerciales

1. Les labels de synthèse sont **connus parce que nous avons choisi la famille générative**, pas parce qu'un expert métier a établi la vérité d'une tendance alimentaire réelle.
2. `indetermine` est un statut d'absence de vérité binaire défendable ; il ne faut pas le compter comme buzz.
3. Les indices sont artificiels et indépendamment mis à l'échelle par concept/pays. Ils ne reproduisent pas tous les biais réels de Google Trends, ni les ventes, l'adoption produit et les réseaux sociaux.
4. Aucune précision synthétique, **même 100 %**, n'autorise l'affirmation « M2 est validé commercialement ».
5. Le futur synthétique permet des analyses après cutoff **uniquement** et ne valide pas une véritable prédiction prospective sur des données réelles.
6. Le jeu de développement a lui-même des labels fictifs. Si une version suivante les utilise pour modifier les règles, **aucun de ces 400 concepts ne peut ensuite servir de test indépendant**.
7. Ne pas publier cette base sous l'étiquette GT150 réel. `source=SILLAGE_SYNTH_V1_20261201`, `is_synthetic=True`, `data_status=SYNTHETIC_GENERATED` l'identifient explicitement.

## Arborescence

```text
SILLAGE_M2_V4/
  validation_synthetique/
    README_COMMENCER_ICI.md
    generator/generer_base_synthetique.py
    tests/verifier_jeu_synthetique.py
    evaluer_m2_v4_synthetique.py
    jeu_synthetique_600_v1/
      manifest_sha256.json
      data/developpement_400/
        series_m2_developpement_400.csv
        labels_developpement_400.csv
        scenarios_developpement_400.csv
        FUTUR_SIMULE_12M_developpement.csv
      data/reserve_200/
        series_m2_reserve_200.csv
        NE_PAS_OUVRIR_AVANT_GEL_labels_reserve_200.csv
        NE_PAS_OUVRIR_AVANT_GEL_scenarios_reserve_200.csv
        NE_PAS_OUVRIR_AVANT_GEL_futur_simule_12M_reserve.csv
    figures/                         # 9 scénarios DEV, pour visualiser
    evaluations/                     # les résultats se créeront sur ton PC
```
