#!/usr/bin/env python3
"""SILLAGE M2 V3.2: entraînement sur 94, test hors apprentissage sur 23,
validation étiquetée sur 30. Aucun écrasement, aucun changement de la politique V3.1.

Exécution depuis ~/Projects/Givaudan:
    py -3.12 entrainer_evaluer_m2_v32.py
"""
from __future__ import annotations
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path.home() / 'Projects' / 'Givaudan'
BASE = ROOT / 'SILLAGE_M2_V32_BASES_FIGEES_GT150_20261201'
M2_DIR = ROOT / 'SILLAGE_ROUA_PUBLICATION_ISOLEE_20261201/sillage-ml/m2_classifier_v2'
OUT = ROOT / 'SILLAGE_M2_V32_TRAIN_TEST_VALIDATION_V1'
FILES = {
 'train': BASE/'02_SPLITS/TRAIN_94_CONCEPTS_SANS_LABEL.csv',
 'test': BASE/'02_SPLITS/TEST_23_CONCEPTS_SANS_LABEL.csv',
 'validation': BASE/'02_SPLITS/VALIDATION_30_CONCEPTS_LABELS_HISTORIQUES.csv',
 'index': BASE/'01_BASE_MAITRE/INDEX_147_CONCEPTS_SPLITS_LABELS.csv',
 'manifest': BASE/'03_AUDIT/MANIFEST_SHA256.json',
}
EXPECTED = {'train':(94,38070),'test':(23,10058),'validation':(30,11656)}
CLASSES = ['buzz','tendance']


def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()


def load_and_verify():
 for name,p in FILES.items():
  if not p.is_file():raise FileNotFoundError(f'{name}: {p}')
 manifest=json.loads(FILES['manifest'].read_text(encoding='utf-8'))
 frames={}
 ids={}
 for split in ('train','test','validation'):
  p=FILES[split]
  rel=str(p.relative_to(BASE)).replace('\\','/')
  recorded={k.replace('\\','/'):v for k,v in manifest.get('files_sha256',{}).items()}
  if rel not in recorded:raise ValueError(f'Empreinte non inscrite dans le manifest: {rel}')
  if sha(p)!=recorded[rel]:raise ValueError(f'Fichier modifié depuis le gel: {p}')
  df=pd.read_csv(p,encoding='utf-8-sig',low_memory=False)
  if {'topic_id','country_iso2','period_start','value','split'}-set(df):
   raise ValueError(f'Colonnes absentes dans {split}')
  expected_topics,expected_rows=EXPECTED[split]
  if (df.topic_id.nunique(),len(df))!=(expected_topics,expected_rows):
   raise ValueError(f'Effectifs inattendus dans {split}: {df.topic_id.nunique()} topics, {len(df)} lignes')
  exp_split={'train':'TRAIN_UNLABELED','test':'TEST_UNLABELED','validation':'VALIDATION_HISTORICAL_LABELS'}[split]
  if not df['split'].eq(exp_split).all():raise ValueError(f'Split incohérent {split}')
  if split!='validation' and 'reference_label' in df.columns:raise ValueError('Fuite de labels hors validation')
  if split=='validation':
   if 'reference_label' not in df:raise ValueError('Label absent en validation')
   if not df.reference_label.isin(CLASSES).all():raise ValueError('Label non reconnu')
   if df.groupby('topic_id').reference_label.nunique().ne(1).any():raise ValueError('Labels contradictoires')
   counts=df[['topic_id','reference_label']].drop_duplicates().reference_label.value_counts().to_dict()
   if counts!={'buzz':15,'tendance':15}:raise ValueError(f'Distribution des labels incorrecte: {counts}')
  frames[split]=df
  ids[split]=set(df.topic_id)
 if ids['train']&ids['test'] or ids['train']&ids['validation'] or ids['test']&ids['validation']:
  raise ValueError('Fuite inter-splits: topic dupliqué')
 if len(ids['train']|ids['test']|ids['validation'])!=147:raise ValueError('Concept manquant')
 if sum(map(len,frames.values()))!=59784:raise ValueError('Perte de lignes')
 # Vérifier également que le fichier d'index correspond à l'appartenance attendue.
 idx=pd.read_csv(FILES['index'],encoding='utf-8-sig').set_index('topic_id')
 for split,topics in ids.items():
  label={'train':'TRAIN_UNLABELED','test':'TEST_UNLABELED','validation':'VALIDATION_HISTORICAL_LABELS'}[split]
  if not idx.loc[sorted(topics),'split'].eq(label).all():raise ValueError('Index incohérent')
 return frames,manifest


def make_features(raw, cutoff, m2, columns_expected=None):
 from sillage_v2.features import FEATURE_COLUMNS,FeaturePolicy,features_for_new_topic
 import sillage_m2_v3_hybride_gt150 as v3
 f,a=v3.extract_snapshot(raw,cutoff,FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy)
 cols=list(FEATURE_COLUMNS)+v3.DERIVED
 if columns_expected is not None and cols!=columns_expected:raise ValueError('Schéma des features différent')
 if set(f.topic_id)!=set(raw.topic_id):
  raise ValueError(f'Concept(s) exclu(s) au feature engineering: {sorted(set(raw.topic_id)-set(f.topic_id))}')
 if not np.isfinite(f[cols].to_numpy(float)).all():raise ValueError('Features non finies')
 return f,a,cols


def counts_status(df):
 return {
  'n_topics':int(len(df)),
  'classes':{k:int((df.classification==k).sum()) for k in CLASSES},
  'a_revoir':int(df.decision_status.eq('A_REVOIR').sum()),
  'mediane_score_non_calibre':round(float(df.score_orientation_non_calibre.median()),5),
  'pays_median':float(df.n_countries.median()),
 }


def metric_report(df):
 y=df.reference_label.to_numpy()
 p=df.classification.to_numpy()
 precision,recall,f1,support=precision_recall_fscore_support(
  y,p,labels=CLASSES,zero_division=0)
 return {
  'n_topics':len(df),
  'accuracy':float(accuracy_score(y,p)),
  'balanced_accuracy':float(balanced_accuracy_score(y,p)),
  'f1_macro':float(f1_score(y,p,labels=CLASSES,average='macro',zero_division=0)),
  'confusion_rows_true_columns_pred':confusion_matrix(y,p,labels=CLASSES).tolist(),
  'class_order':CLASSES,
  'by_class':{c:{'precision':float(precision[i]),'recall':float(recall[i]),
                 'f1':float(f1[i]),'support':int(support[i])} for i,c in enumerate(CLASSES)}
 }


def main():
 if OUT.exists():raise FileExistsError(f'Refus d\'écraser: {OUT}')
 if not (M2_DIR/'sillage_v2/features.py').is_file():raise FileNotFoundError(M2_DIR/'sillage_v2/features.py')
 for src in ('sillage_m2_v31_binaire_gt150.py','sillage_m2_v3_hybride_gt150.py'):
  if not (ROOT/src).is_file():raise FileNotFoundError(ROOT/src)
 sys.path.insert(0,str(ROOT))
 sys.path.insert(0,str(M2_DIR))
 import sillage_m2_v31_binaire_gt150 as m2
 import sillage_m2_v3_hybride_gt150 as v3
 frames,manifest=load_and_verify()
 cutoff=pd.Timestamp('2026-10-01')
 # v3.read_data attend un CHEMIN CSV, pas le DataFrame déjà chargé.
 # Les fichiers ont été vérifiés par load_and_verify() ci-dessus.
 raw={name:v3.read_data(FILES[name]) for name in ('train','test','validation')}
 train_f,train_a,cols=make_features(raw['train'],cutoff,m2)
 test_f,test_a,_=make_features(raw['test'],cutoff,m2,cols)
 valid_f,valid_a,_=make_features(raw['validation'],cutoff,m2,cols)
 print('TRAIN: fit StandardScaler/KMeans UNIQUEMENT sur 94 concepts...',flush=True)
 scaler,kmeans,cluster_means,selection=m2.train_kmeans(train_f,cols)
 outputs={
  'train':m2.classify(train_f,scaler,kmeans,cluster_means,cols),
  'test':m2.classify(test_f,scaler,kmeans,cluster_means,cols),
  'validation':m2.classify(valid_f,scaler,kmeans,cluster_means,cols),
 }
 # Les labels sont ajoutés APRES toutes les prédictions, pour métriques uniquement.
 labels=frames['validation'][['topic_id','reference_label']].drop_duplicates()
 outputs['validation']=outputs['validation'].merge(labels,on='topic_id',validate='one_to_one')
 outputs['validation']['label_correct']=outputs['validation'].classification.eq(outputs['validation'].reference_label)
 metrics=metric_report(outputs['validation'])
 uncertain=outputs['validation'].loc[outputs['validation'].decision_status.eq('A_REVOIR')]
 certain=outputs['validation'].loc[outputs['validation'].decision_status.ne('A_REVOIR')]
 metrics['a_revoir_n']=len(uncertain)
 metrics['a_revoir_correct_n']=int(uncertain.label_correct.sum())
 metrics['non_signales_n']=len(certain)
 metrics['non_signales_correct_n']=int(certain.label_correct.sum())
 baseline={}
 for fixed in CLASSES:
  pred=np.repeat(fixed,len(outputs['validation']))
  baseline[fixed]={'accuracy':float(accuracy_score(labels_for_eval:=outputs['validation'].reference_label,pred)),
                   'f1_macro':float(f1_score(labels_for_eval,pred,labels=CLASSES,average='macro',zero_division=0))}
 report={
  'version':'M2_V3.2_FIRST_STRICT_SPLIT_EVAL',
  'resultat_label_30_historique_provisoire':metrics,
  'reference_triviale_classe_constante':baseline,
  'train':counts_status(outputs['train']),
  'test_non_etiquete':counts_status(outputs['test']),
  'validation':counts_status(outputs['validation']),
  'kmeans_train_only':selection,
  'decision_policy':'V3.1 inchangée, score 0.8 individuel + 0.2 moyenne cluster, seuil 0.50',
  'training_labels_used':False,
  'warning_labels_historically_seen_during_design':True,
  'warning_gt150_retrospectively_normalized':True,
  'warning_test_23_without_labels_has_no_accuracy':True,
  'important':'Ne pas ajuster le modèle après ce résultat et prétendre que ces mêmes 30 labels sont un test final indépendant.'
 }
 OUT.mkdir(parents=True,exist_ok=False)
 joblib.dump({'scaler':scaler,'kmeans':kmeans,'cluster_means':cluster_means,
              'feature_columns':cols,'threshold':0.5,'version':'M2_V3.2_TRAIN94',
              'cutoff_trained':'2026-10','train_topics':sorted(raw['train'].topic_id.unique()),
              'training_file_sha256':sha(FILES['train'])},OUT/'modele_m2_v32_train94.joblib')
 for name,out in outputs.items():
  out.to_csv(OUT/f'predictions_{name}.csv',index=False,encoding='utf-8-sig')
 pd.concat([train_a.assign(split='train'),test_a.assign(split='test'),valid_a.assign(split='validation')],ignore_index=True).to_csv(
  OUT/'audit_extraction_features.csv',index=False,encoding='utf-8-sig')
 err=outputs['validation'].loc[~outputs['validation'].label_correct].copy()
 err.to_csv(OUT/'desaccords_30_labels.csv',index=False,encoding='utf-8-sig')
 (OUT/'rapport_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 prov={
  'timestamp_utc':datetime.now(timezone.utc).isoformat(),
  'python':platform.python_version(),'sklearn':sklearn.__version__,
  'data_manifest_sha256':sha(FILES['manifest']),
  'inputs_sha256':{key:sha(path) for key,path in FILES.items()},
  'code_sha256':{name:sha(ROOT/name) for name in ['sillage_m2_v31_binaire_gt150.py','sillage_m2_v3_hybride_gt150.py']},
  'source_splits_preserved':True,'train_only_fit':True,
  'validation_labels_held_out_from_fit':True,
  'trained_on_2026_10_snapshots_not_historical_backtest':True,
 }
 (OUT/'provenance.json').write_text(json.dumps(prov,ensure_ascii=False,indent=2),encoding='utf-8')
 print('\n=== SORTIE M2 V3.2 ===',flush=True)
 print(json.dumps({'destination':str(OUT),'train':report['train'],
                   'test_non_etiquete':report['test_non_etiquete'],
                   'validation_labels_30':metrics,'k_train':selection['chosen_k'],
                   'n_desaccords':len(err)},indent=2,ensure_ascii=False),flush=True)
 print('\n=== DESACCORDS AVEC LABELS HISTORIQUES ===',flush=True)
 if len(err):
  print(err[['topic_id','reference_label','classification','score_orientation_non_calibre','decision_status']].to_string(index=False),flush=True)
 else:print('Aucun désaccord',flush=True)
 print('\nATENTION : évaluation sur labels historiques provisoires, pas vérité métier indépendante.',flush=True)

if __name__=='__main__':
 main()
