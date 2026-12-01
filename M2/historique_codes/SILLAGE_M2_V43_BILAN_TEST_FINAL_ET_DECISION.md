# SILLAGE — M2 V4.3 : bilan du test final synthétique et décision d'intégration

**Date :** 1 décembre 2026  
**Run :** `v43_dev_001`  
**Modèle SHA-256 :** `5332338396a67789fabc31125d547060b19f403976eb40aae96f277f85653f04`  
**Source :** rapports et fichiers du test final synthétique fournis par l'équipe.  
**Protocole :** modèle gelé ; réserve de 200 concepts consultée après gel ; aucun nouvel entraînement pendant l'évaluation.

## Verdict

**GO pour l'intégration expérimentale M2 → M3**, en maintenant les contrôles de qualité et le statut de décision.  
**NO GO pour une affirmation de précision commerciale indépendante** : l'accuracy sur les 23 TEST réels n'a pas été mesurée faute de références métier nouvelles.  
**NO GO pour considérer la détection de vraie incertitude temporelle comme validée en test final** : les 80 anciens `indetermine` ne constituent pas une vérité terrain pour cette propriété.

## Résultats sur les 120 scénarios synthétiques clairs réservés

| Indicateur | Valeur | Objectif |
|---|---:|---:|
| Accuracy | 115/120 = **95,83 %** | descriptif |
| F1 macro | **0,958307** | ≥ 0,95 — atteint |
| Rappel des tendances | 59/60 = **98,33 %** | ≥ 0,95 — atteint |
| Revues/non-exploitations sur cas étiquetés | 19/120 = **15,83 %** | ≤ 0,20 — atteint |
| Décisions exploitables malgré abstention qualité | **0** | 0 — atteint |
| Chevauchement TRAIN/TEST/VALIDATION réel | **0** | 0 — atteint |
| Rappel des véritables incertitudes de futur sur réserve indépendante | **Non mesurable** | ≥ 0,80 — non vérifié |

**Matrice de confusion** (lignes = référence, colonnes = prédiction ; ordre buzz, tendance) :

| | Prédit buzz | Prédit tendance |
|---|---:|---:|
| Référence buzz | 56 | 4 |
| Référence tendance | 1 | 59 |

La référence contient **60 buzz** et **60 tendances**. Les cinq erreurs sont concentrées en : **4 faux positifs tendance** (tous `buzz_rebonds_declin`) et **1 faux négatif tendance** (`tendance_pic_socle`).

### Erreurs individuelles

| ID | Référence | Prédiction | Famille | Barrière |
|---|---|---|---|---|
| `syn_m2v4_000259` | buzz | tendance | buzz_rebonds_declin | REVUE_MODELE |
| `syn_m2v4_000320` | tendance | buzz | tendance_pic_socle | REVUE_MODELE |
| `syn_m2v4_000387` | buzz | tendance | buzz_rebonds_declin | REVUE_QUALITE |
| `syn_m2v4_000420` | buzz | tendance | buzz_rebonds_declin | REVUE_QUALITE |
| `syn_m2v4_000546` | buzz | tendance | buzz_rebonds_declin | **CLASSIFICATION_EXPLOITABLE_SOUS_RESERVE_VALIDATION_METIER** |

**Sélectivité du système sur ce jeu :** 101/120 cas clairs ont une sortie exploitable ; **100/101 = 99,01 %** des sorties exploitables sont correctes par rapport au générateur. **Une erreur est passée à travers la barrière** : `syn_m2v4_000546`. Les résultats de sous-groupes restent sensibles à la taille de l'échantillon et ne garantissent pas la précision réelle.

### Résultats par famille

| Famille | Accords / n | Accuracy |
|---|---:|---:|
| buzz_pic_chute | 20/20 | 100 % |
| buzz_rebonds_declin | 16/20 | **80 %** |
| buzz_repli_lent | 20/20 | 100 % |
| tendance_pic_socle | 19/20 | 95 % |
| tendance_plateau | 20/20 | 100 % |
| tendance_progressive | 20/20 | 100 % |

## Les 80 anciens « indetermine » : diagnostic uniquement

Ces cas sont 27 `ambig_divergence_pays`, 26 `ambig_saisonnier`, et 27 `ambig_signal_faible`. Ces caractéristiques **ne suffisent pas** à définir une vraie incertitude temporelle.

| Gate | Effectif |
|---|---:|
| CLASSIFICATION_EXPLOITABLE_SOUS_RESERVE_VALIDATION_METIER | 54 |
| REVUE_QUALITE | 18 |
| ABSTENTION_QUALITE | 6 |
| REVUE_AMBIGUITE | 2 |

Ne pas utiliser ces 80 lignes pour proclamer un rappel d'ambiguïté indépendant, ni les transformer en vrais labels après lecture des prédictions.

## Interprétation et décision

1. **Le classificateur M2 satisfait les objectifs de développement vérifiables en réserve synthétique.** La matrice montre néanmoins une faiblesse sur les buzz avec rebonds puis déclin.
2. **La politique de fiabilité améliore les décisions exploitables, mais ne couvre pas tous les faux positifs.** Le cas `syn_m2v4_000546` a été autorisé malgré une erreur.
3. **La fiabilité sur des concepts alimentaires réels reste à démontrer.** Le TEST de 23 concepts non étiquetés est séparé de TRAIN, mais aucun label indépendant nouveau ne permet d'y calculer F1 ou accuracy. Les 30 labels historiques sont une référence de développement, non une preuve finale entièrement indépendante.
4. **La réserve 200 a été consommée.** Toute amélioration postérieure doit devenir une nouvelle version ; il faut une nouvelle réserve pour une nouvelle prétention de test final indépendant.

### Contrat recommandé pour l'intégration expérimentale dans M3 / FastAPI / RAG

Inclure pour chaque sortie : `topic_id`, `as_of_month`, `scope_classification`, `classification`, `score_orientation_non_calibre`, `profil_temporel`, `qa_signal`, `operational_gate`, `m2_version`, identifiant du modèle et références de provenance. Le score n'est **pas une probabilité calibrée**.

- **M3** : comparer avec/sans M2 et calculer les caractéristiques M2 *as-of* à chaque coupe historique ; ne jamais injecter une sortie utilisant octobre 2026 dans des prévisions datées 2024 ou 2025.
- **FastAPI/Product** : n'afficher une classification comme exploitable que si `operational_gate` l'autorise, tout en rappelant la limite de validation métier ; sinon afficher revue/abstention et motif.
- **RAG** : citer les séries, la date, les caractéristiques et la provenance ; séparer observation, prédiction du modèle et information documentaire.

**Décision : GO M2 → M3 en intégration et benchmark expérimental ; validation commerciale indépendante toujours ouverte.**
