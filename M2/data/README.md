# Données réelles M2 (stockées dans M2 en local)

- **Référentiel figé et splits** : `M2/SILLAGE_M2_V4/data/GT150_V32_FIGE/` après collecte sur le PC. Trois fichiers dans `02_SPLITS/` : TRAIN94, TEST23, VALIDATION30. `00_SOURCES_ORIGINALES` conserve les copies sources et `01_BASE_MAITRE` le jeu techniquement nettoyé.
- **Exports de collecte/technique GT150 étendus** : `M2/data/collecte_gt150/`, créés avec `tools/copier_collecte_gt150.py`. Ils conservent l'organisation originale des fichiers.
- **Jeu synthétique (distinct du réel)** : `M2/SILLAGE_M2_V4/validation_synthetique/jeu_synthetique_600_v1/data/`.

Les données réelles ne sont pas déjà contenues dans l'archive. Ne pas pousser publiquement avant validation des droits. `.gitignore` protège les fichiers, pas leur usage en mémoire ou en local.
