#!/usr/bin/env python3
"""SILLAGE M2 V3.2 — préparation conservatrice et reproductible des bases.

Ne modifie JAMAIS les fichiers sources ni les expériences précédentes.
Crée une archive maître + splits par TOPIC, avec les 30 labels réservés.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path.home() / 'Projects' / 'Givaudan'
SOURCE = ROOT / 'SILLAGE_GT150_TECH_RELEASES/GT150_TECH_20261201T115640Z/csv/02_M3_M4_SERIES_94MOIS_TECH_PASS.csv'
REFERENCE = ROOT / 'SILLAGE_ROUA_PUBLICATION_ISOLEE_20261201/sillage-ml/m2_classifier_v2/data/raw/reference_30_aliments_pistache_PROVISOIRE.csv'
OUT = ROOT / 'SILLAGE_M2_V32_BASES_FIGEES_GT150_20261201'
SEED = 42
EXPECTED_TOPICS = 147
EXPECTED_ROWS = 59784
EXPECTED_SERIES = 636
EXPECTED_LABELED = 30
N_TRAIN = 94
N_TEST = 23


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def validate_source(df: pd.DataFrame) -> pd.DataFrame:
    needed = {'topic_id','country_iso2','period_start','value', 'normalization_scope_id',
              'source','source_url','query_original','batch_id','is_synthetic','data_status'}
    missing = needed - set(df)
    if missing:
        raise ValueError(f'Colonnes GT150 manquantes: {sorted(missing)}')
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f'Lignes GT150 inattendues: {len(df)} (attendu {EXPECTED_ROWS})')
    d = df.copy()
    if d[list(needed)].isna().any().any():
        raise ValueError('Valeurs nulles dans les colonnes GT150 essentielles')
    for col in ('topic_id','country_iso2','normalization_scope_id'):
        if d[col].astype(str).str.strip().eq('').any():
            raise ValueError(f'Identifiant vide: {col}')
    d['topic_id'] = d['topic_id'].astype(str).str.strip()
    d['country_iso2'] = d['country_iso2'].astype(str).str.upper().str.strip()
    d['period_start'] = pd.to_datetime(d.period_start, errors='raise').dt.strftime('%Y-%m-%d')
    if (d.period_start.str[8:10] != '01').any():
        raise ValueError('Les observations doivent être mensuelles (premier jour du mois)')
    d['value'] = pd.to_numeric(d['value'],errors='raise')
    if not d.value.between(0,100).all():
        raise ValueError('Valeurs hors de [0,100]')
    if not d.is_synthetic.astype(str).str.lower().eq('false').all():
        raise ValueError('Lignes synthétiques détectées: REFUS de les mélanger')
    if not d.data_status.eq('TECHNICAL_PASS_NOT_BUSINESS_VALIDATED').all():
        raise ValueError('Données non techniquement validées dans le jeu fourni')
    keys = ['topic_id','country_iso2','period_start']
    if d.duplicated(keys).any():
        raise ValueError('Doublons topic/pays/mois')
    series_keys = ['topic_id','country_iso2']
    if d.groupby(series_keys).ngroups != EXPECTED_SERIES:
        raise ValueError(f'Nombre de séries inattendu: {d.groupby(series_keys).ngroups}')
    if d.topic_id.nunique() != EXPECTED_TOPICS:
        raise ValueError(f'Nombre de concepts inattendu: {d.topic_id.nunique()}')
    counts = d.groupby(series_keys).size()
    if not counts.eq(94).all():
        raise ValueError(f'Chaque série doit contenir 94 mois; hors contrat: {(counts!=94).sum()}')
    if d.groupby(series_keys)['normalization_scope_id'].nunique().gt(1).any():
        raise ValueError('Normalisation incohérente pour une série')
    target_months = list(pd.date_range('2019-01-01','2026-10-01',freq='MS').strftime('%Y-%m-%d'))
    if len(target_months) != 94:
        raise AssertionError('Erreur calendrier')
    for k,g in d.groupby(series_keys,sort=False):
        if sorted(g.period_start.tolist()) != target_months:
            raise ValueError(f'Série non complète: {k}')
    return d


def read_labels(path:Path) -> pd.DataFrame:
    ref = pd.read_csv(path, encoding='utf-8-sig', low_memory=False)
    if {'topic_id','label'} - set(ref):
        raise ValueError('Référentiel sans topic_id et label')
    ref['topic_id'] = ref.topic_id.astype(str).str.strip()
    ref['label'] = ref.label.astype(str).str.strip().str.lower()
    if not ref.label.isin(['buzz','tendance']).all():
        raise ValueError('Un label historique n’est pas buzz/tendance')
    if ref.groupby('topic_id').label.nunique().gt(1).any():
        raise ValueError('Contradiction de labels par topic')
    labels = ref[['topic_id','label']].drop_duplicates().sort_values('topic_id').reset_index(drop=True)
    if len(labels)!=EXPECTED_LABELED:
        raise ValueError(f'Labels historiques attendus: 30, obtenus: {len(labels)}')
    if labels.label.value_counts().to_dict() != {'buzz':15,'tendance':15}:
        raise ValueError('Répartition historique 15/15 non vérifiée')
    return labels


def main():
    if OUT.exists():
        raise FileExistsError(f'STOP: destination existante (aucun écrasement): {OUT}')
    for f in (SOURCE, REFERENCE):
        if not f.is_file():
            raise FileNotFoundError(f)
    original = pd.read_csv(SOURCE,low_memory=False)
    data = validate_source(original)
    labels = read_labels(REFERENCE)
    all_ids = set(data.topic_id.unique())
    labeled_ids = set(labels.topic_id)
    if not labeled_ids <= all_ids:
        raise ValueError(f'Labels absents de GT150: {sorted(labeled_ids-all_ids)}')
    unlabelled = sorted(all_ids - labeled_ids)
    if len(unlabelled) != 117:
        raise ValueError(f'117 concepts sans label attendus; {len(unlabelled)}')
    rng = random.Random(SEED)
    rng.shuffle(unlabelled)
    train = set(unlabelled[:N_TRAIN]); test = set(unlabelled[N_TRAIN:])
    valid = labeled_ids
    if len(train)!=N_TRAIN or len(test)!=N_TEST or (train&test) or (train&valid) or (test&valid) or (train|test|valid)!=all_ids:
        raise AssertionError('Chevauchement ou perte de concepts')
    split_by_topic = {t:'TRAIN_UNLABELED' for t in train}
    split_by_topic.update({t:'TEST_UNLABELED' for t in test})
    split_by_topic.update({t:'VALIDATION_HISTORICAL_LABELS' for t in valid})
    meta = pd.DataFrame({'topic_id': sorted(all_ids)})
    meta['split'] = meta.topic_id.map(split_by_topic)
    label_lookup = dict(zip(labels.topic_id,labels.label))
    meta['reference_label'] = meta.topic_id.map(label_lookup).fillna('')
    meta['reference_label_status'] = meta.split.map(lambda s: 'HISTORICAL_UNVERIFIED' if s=='VALIDATION_HISTORICAL_LABELS' else 'UNLABELED')
    counts=data.groupby('topic_id').agg(n_observations=('value','size'),n_countries=('country_iso2','nunique')).reset_index()
    meta=meta.merge(counts,on='topic_id',validate='one_to_one')
    master = data.merge(meta[['topic_id','split','reference_label','reference_label_status']],on='topic_id',validate='many_to_one')
    if len(master)!=len(data):
        raise AssertionError('Lignes perdues lors de la jointure')
    if master[['topic_id','country_iso2','period_start']].duplicated().any():
        raise AssertionError('Doublons suite à la jointure')
    # Ne créer le dossier qu'après toutes les validations des données.
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'00_SOURCES_ORIGINALES').mkdir()
    (OUT/'01_BASE_MAITRE').mkdir()
    (OUT/'02_SPLITS').mkdir()
    (OUT/'03_AUDIT').mkdir()
    shutil.copyfile(SOURCE,OUT/'00_SOURCES_ORIGINALES'/'GT150_TECH_PASS_SOURCE_INCHANGEE.csv')
    shutil.copyfile(REFERENCE,OUT/'00_SOURCES_ORIGINALES'/'REFERENCE_30_LABELS_SOURCE_INCHANGEE.csv')
    master.to_csv(OUT/'01_BASE_MAITRE'/'M2_GT150_MASTER_147_CONCEPTS_59784_LIGNES.csv',index=False,encoding='utf-8-sig')
    meta.to_csv(OUT/'01_BASE_MAITRE'/'INDEX_147_CONCEPTS_SPLITS_LABELS.csv',index=False,encoding='utf-8-sig')
    for split,filename in [
        ('TRAIN_UNLABELED','TRAIN_94_CONCEPTS_SANS_LABEL.csv'),
        ('TEST_UNLABELED','TEST_23_CONCEPTS_SANS_LABEL.csv'),
        ('VALIDATION_HISTORICAL_LABELS','VALIDATION_30_CONCEPTS_LABELS_HISTORIQUES.csv'),
    ]:
        subset = master.loc[master.split==split].copy()
        if split != 'VALIDATION_HISTORICAL_LABELS':
            subset=subset.drop(columns=['reference_label','reference_label_status'])
        subset.to_csv(OUT/'02_SPLITS'/filename,index=False,encoding='utf-8-sig')
    audit = (master.groupby('split').agg(n_lignes=('topic_id','size'),n_concepts=('topic_id','nunique')).reset_index())
    audit.to_csv(OUT/'03_AUDIT'/'CONTROLE_EFFECTIFS.csv',index=False)
    if int(audit.n_lignes.sum()) != EXPECTED_ROWS or int(audit.n_concepts.sum()) != EXPECTED_TOPICS:
        raise AssertionError('Effectifs des splits non conservés')
    # Assurer que l'ensemble de toutes les lignes des splits reproduit le master.
    split_files=sorted((OUT/'02_SPLITS').glob('*.csv'))
    rejoined=pd.concat([pd.read_csv(p,encoding='utf-8-sig',low_memory=False) for p in split_files],ignore_index=True)
    if len(rejoined)!=len(master):raise AssertionError('Lignes perdues dans les splits')
    if set(map(tuple,rejoined[['topic_id','country_iso2','period_start']].to_numpy())) != set(map(tuple,master[['topic_id','country_iso2','period_start']].to_numpy())):
        raise AssertionError('Les splits ne couvrent pas exactement les mêmes clés')
    files = sorted(p for p in OUT.rglob('*') if p.is_file())
    manifest={
      'date_utc':datetime.now(timezone.utc).isoformat(),
      'version':'M2_V3.2_DATA_SPLIT_V1',
      'seed':SEED,'split_unit':'TOPIC_ID (tous les mois/pays du concept dans un seul split)',
      'counts':{str(k):{'concepts':int(v.n_concepts),'rows':int(v.n_lignes)} for k,v in audit.set_index('split').iterrows()},
      'total_topics':EXPECTED_TOPICS,'total_rows':EXPECTED_ROWS,
      'source_sha256':sha256(SOURCE),'historical_labels_sha256':sha256(REFERENCE),
      'files_sha256':{str(p.relative_to(OUT)):sha256(p) for p in files},
      'labels_are_provisional':True,'synthetic_used':False,
      'rule':'VALIDATION labels ne participent ni au StandardScaler, ni au KMeans, ni a la politique de decision',
      'test_note':'TEST_UNLABELED evalue la robustesse, pas l accuracy; validation 30 labels reservee pour controle externe provisoire',
      'future_note':'Pour une optimisation supervisée ou du score en fonction des 30 labels, créer un NOUVEAU test étiqueté indépendant.',
      'warning':'Les labels historiques peuvent avoir guidé la conception initiale des règles: validation hors echantillon du clustering, pas validation totalement indépendante du système.'
    }
    (OUT/'03_AUDIT'/'MANIFEST_SHA256.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    readme='''# SILLAGE — BASES M2 V3.2 — partage figé GT150\n\n**AUCUN ancien fichier n’est modifié ou supprimé.**\n\n- `00_SOURCES_ORIGINALES/` : copies strictement identiques en octets des fichiers GT150 et des labels historiques.\n- `01_BASE_MAITRE/M2_GT150_MASTER_147_CONCEPTS_59784_LIGNES.csv` : **toutes** les observations, avec la colonne split et les 30 labels historiques (provisoires). À ARCHIVER. **NE PAS utiliser comme entrée unique d'entraînement**, car contient la validation.\n- `01_BASE_MAITRE/INDEX_147_CONCEPTS_SPLITS_LABELS.csv` : vue de pilotage des concepts et de leur appartenance.\n- `02_SPLITS/TRAIN_94_CONCEPTS_SANS_LABEL.csv` : uniquement cette base pour fit du StandardScaler/KMeans et politiques non supervisées prédéfinies.\n- `02_SPLITS/TEST_23_CONCEPTS_SANS_LABEL.csv` : concepts non vus, évaluation de stabilité/novelty ; aucune accuracy sans labels.\n- `02_SPLITS/VALIDATION_30_CONCEPTS_LABELS_HISTORIQUES.csv` : 15 buzz + 15 tendance, hors apprentissage. Les labels sont provisoires.\n- `03_AUDIT/` : effectifs et sommes SHA256.\n\n**Séparation stricte par topic_id**, pas par ligne ou par pays. Random seed=42.\n**Synthétique :** aucune donnée synthétique dans ce dossier; créer des jeux synthétiques plus tard dans un espace dédié, marqués `is_synthetic=True`.\n**Point scientifique :** les 30 concepts peuvent avoir influencé les décisions de design de M2 V3.1 : cette validation n'est pas un test entièrement aveugle des heuristiques.\n**Aucune revendication d'accuracy de M2 sur les 23 concepts sans labels.**\n**Sécurité :** vérifier les droits avant toute publication GitHub des courbes GT brutes ; versionner de préférence code, manifest et résumés.\n'''
    (OUT/'README_LIRE_EN_PREMIER.md').write_text(readme,encoding='utf-8')
    print(json.dumps({'destination':str(OUT),'counts':manifest['counts'],
      'total_rows':len(master),'total_topics':meta.topic_id.nunique(),
      'source_copy_unchanged':sha256(OUT/'00_SOURCES_ORIGINALES'/'GT150_TECH_PASS_SOURCE_INCHANGEE.csv')==sha256(SOURCE),
      'labels_copy_unchanged':sha256(OUT/'00_SOURCES_ORIGINALES'/'REFERENCE_30_LABELS_SOURCE_INCHANGEE.csv')==sha256(REFERENCE),
      'status':'PREPARED_NO_OLD_FILES_MODIFIED'},ensure_ascii=False,indent=2))

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'ERREUR: {exc}', file=sys.stderr)
        raise
