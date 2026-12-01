"""SILLAGE M2 V3.1 : apprentissage non supervise + decision binaire interpretable.

Deux commandes (depuis ~/Projects/Givaudan):
  py -3.12 sillage_m2_v31_binaire_gt150.py train
  py -3.12 sillage_m2_v31_binaire_gt150.py predict --input NOUVELLES_SERIES.csv --out NOUVELLES_PREDICTIONS

Le classement binaire provient d'une politique de score EXPLICITE et d'un cluster,
PAS d'un classificateur supervise appris sur des labels valides.
La valeur du score n'est PAS une probabilite ni une confiance calibree.
M3 demeure responsable de la duree et des valeurs futures.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import sillage_m2_v3_hybride_gt150 as v3

ROOT = Path.home() / 'Projects' / 'Givaudan'
DEFAULT_GT = v3.DEFAULT_GT
DEFAULT_M2 = v3.DEFAULT_M2
DEFAULT_OUT = ROOT / 'SILLAGE_M2_V31_BINAIRE_GT150_20261201'
FEATURE_NAMES = None
SEED = 42


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for piece in iter(lambda:f.read(1024*1024),b''):
            h.update(piece)
    return h.hexdigest()


def clip(v):
    return np.clip(v,0.0,1.0)


def individual_score(df):
    """Indice d'orientation 0 buzz ... 1 persistance, heuristique fixe.
    Aucune variable future, aucune etiquette, aucun score M3.
    """
    active=clip(df['med_active_fraction'].to_numpy(float))
    near=clip(df['med_recent_to_peak'].to_numpy(float))
    concentration=clip(df['med_peak_concentration'].to_numpy(float))
    stability=clip(df['med_stability'].to_numpy(float))
    trend=clip((df['med_recent_3_vs_12'].to_numpy(float)+0.50)/1.50)
    recent_support=clip((df['med_recent_vs_history'].to_numpy(float)+0.50)/1.50)
    return (0.35*active + 0.27*near + 0.14*(1-concentration)
            +0.10*stability+0.08*trend+0.06*recent_support)


def train_kmeans(features,columns):
    x=features[columns].to_numpy(float)
    scaler=StandardScaler().fit(x)
    z=scaler.transform(x)
    candidates=[]
    for k in range(2, min(7,len(x)-1)):
        km=KMeans(n_clusters=k,n_init=20,random_state=SEED).fit(z)
        ids=km.labels_
        if np.bincount(ids,minlength=k).min()<2:
            continue
        candidates.append({'k':k,'silhouette':float(silhouette_score(z,ids))})
    if not candidates:raise ValueError('Aucun regroupement valide')
    chosen=sorted(candidates,key=lambda d:(-d['silhouette'],d['k']))[0]
    km=KMeans(n_clusters=chosen['k'],n_init=20,random_state=SEED).fit(z)
    s=individual_score(features)
    cmean={int(c):float(s[km.labels_==c].mean()) for c in range(chosen['k'])}
    return scaler,km,cmean,{'chosen_k':int(chosen['k']), 'candidates':candidates}


def classify(features,scaler,km,cluster_means, columns):
    if features.empty:return features.copy()
    z=scaler.transform(features[columns].to_numpy(float))
    assigned=km.predict(z)
    personal=individual_score(features)
    prior=np.asarray([cluster_means[int(i)] for i in assigned],float)
    score=0.80*personal+0.20*prior
    dist=km.transform(z)
    assigned_dist=dist[np.arange(len(z)),assigned]
    alt=np.partition(dist,1,axis=1)[:,1]
    margin=(alt-assigned_dist)/np.maximum(alt,1e-9)
    out=features.copy()
    out['cluster_id']=assigned
    out['profil_temporel']= [v3.heuristic(row)[0] for _,row in out.iterrows()]
    out['score_orientation_non_calibre']=np.round(score,6)
    out['classification']=np.where(score>=0.50,'tendance','buzz')
    out['distance_seuil_binaire']=np.round(np.abs(score-0.50),6)
    out['cluster_margin_non_calibree']=np.round(margin,6)
    # Les alertes N'ANNULENT PAS la classification binaire contractuelle.
    low=(np.abs(score-0.5)<0.10)|(margin<0.08)|(out.n_countries.to_numpy(int)<2)
    out['decision_status']=np.where(low,'A_REVOIR','HEURISTIQUE_EXPLORATOIRE')
    out['score_est_probabilite']=False
    out['method']='regles_fixes_80pct_et_profil_cluster_20pct'
    return out


def get_snapshot(raw,cutoff,m2_dir):
    from sillage_v2.features import FEATURE_COLUMNS,FeaturePolicy,features_for_new_topic
    f,a=v3.extract_snapshot(raw,cutoff,FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy)
    return f,a,list(FEATURE_COLUMNS)+v3.DERIVED


def persistence_diagnostic(raw,cutoff,out):
    """Diagnostic independent: futur inspecte APRES classification, non une vérité buzz/tendance."""
    previous=raw.loc[(raw.date>cutoff-pd.DateOffset(months=12))&(raw.date<=cutoff)]
    future=raw.loc[(raw.date>cutoff)&(raw.date<=cutoff+pd.DateOffset(months=12))]
    a=previous.groupby(['topic_id','country_iso2']).value.mean().rename('previous')
    b=future.groupby(['topic_id','country_iso2']).value.mean().rename('future')
    pair=pd.concat([a,b],axis=1).dropna()
    pair['ratio']=pair.future/pair.previous.clip(lower=5)
    med=pair.groupby(level='topic_id').ratio.median().rename('future_12m_to_past_12m_ratio')
    diag=out[['topic_id','classification','score_orientation_non_calibre','decision_status']].merge(
        med,left_on='topic_id',right_index=True,how='left',validate='one_to_one')
    diag['future_persistence_indicateur_08']=np.where(diag.future_12m_to_past_12m_ratio.isna(),np.nan,
        (diag.future_12m_to_past_12m_ratio>=.80).astype(float))
    return diag


def write_file_manifest(out,source,extra):
    d={'version':'m2_v3.1_binary_exploratory','timestamp_utc':datetime.now(timezone.utc).isoformat(),
       'input':str(source),'input_sha256':digest(source),'python':platform.python_version(),
       'pandas':pd.__version__,'sklearn':sklearn.__version__,
       'binary_policy':'fixed weighted temporal evidence (80%) + fitted KMeans cluster member means (20%), cutoff 0.50',
       'score_not_probability':True,
       'new_labels_used':False,
       'retrospective_normalization_warning':True,
       'role':'M2 classifies; M3 forecasts intensity and duration',**extra}
    (out/'manifest.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')


def run_train(args):
    if args.out.exists():raise FileExistsError(f'Refuse ecrasement: {args.out}')
    if not args.input.exists():raise FileNotFoundError(args.input)
    if not (args.m2_dir/'sillage_v2/features.py').exists():raise FileNotFoundError(args.m2_dir)
    import sys
    sys.path.insert(0,str(args.m2_dir))
    raw=v3.read_data(args.input)
    latest=raw.date.max()
    past=pd.Timestamp(args.past_cutoff)
    if past+pd.DateOffset(months=12)>latest or past<=raw.date.min()+pd.DateOffset(months=24):
        raise ValueError('Cutoff historique incompatible avec 12 mois de futur')
    current,audit_now,cols=get_snapshot(raw,latest,args.m2_dir)
    prior,audit_past,_=get_snapshot(raw,past,args.m2_dir)
    if len(current)<8 or len(prior)<8:raise ValueError('Trop peu de concepts')
    s,km,cm,selection=train_kmeans(current,cols)
    current=classify(current,s,km,cm,cols)
    # Modèle AS-OF sur passé uniquement: fit et décisions sans mois au-delà de past.
    sp,kmp,cmp,selection_past=train_kmeans(prior,cols)
    prior=classify(prior,sp,kmp,cmp,cols)
    diag=persistence_diagnostic(raw,past,prior)
    evolution=prior[['topic_id','classification']].rename(columns={'classification':'classe_2024'}).merge(
        current[['topic_id','classification']].rename(columns={'classification':'classe_2026'}),on='topic_id',validate='one_to_one')
    evolution['classe_changee']=evolution.classe_2024!=evolution.classe_2026
    # RF historique exclusivement audit optionnel : ne sert ni au score, ni à la validation 2024.
    old_path=args.m2_dir/'artifacts/comparison_v2/model_v2.joblib'
    old,old_hash=v3.infer_with_legacy(current,old_path,cols[:7])
    old=old.merge(current[['topic_id','classification']],on='topic_id',validate='one_to_one')
    old['accord']=old.m2_v2_reference==old.classification
    args.out.mkdir(parents=True,exist_ok=False)
    current.to_csv(args.out/'m2_v31_classifications_latest.csv',index=False)
    prior.to_csv(args.out/'m2_v31_classifications_2024_10.csv',index=False)
    diag.to_csv(args.out/'m2_v31_diagnostic_futur_12m.csv',index=False)
    evolution.to_csv(args.out/'m2_v31_evolution_classes.csv',index=False)
    old.to_csv(args.out/'m2_v31_comparaison_rf_historique.csv',index=False)
    pd.concat([audit_now,audit_past],ignore_index=True).to_csv(args.out/'audit_series.csv',index=False)
    profile=current.groupby(['cluster_id','classification']).agg(n=('topic_id','size')).reset_index()
    profile.to_csv(args.out/'clusters_et_classes.csv',index=False)
    joblib.dump({'scaler':s,'kmeans':km,'cluster_means':cm,'feature_columns':cols,
                 'threshold':0.50,'version':'M2_V3.1','cutoff_trained':latest.strftime('%Y-%m'),
                 'source_sha256':digest(args.input)},args.out/'model_m2_v31.joblib')
    report={'n_topics':int(len(current)), 'k':selection['chosen_k'],
            'silhouette_candidates':selection['candidates'],
            'binary_counts':current.classification.value_counts().to_dict(),
            'n_low_reliability':int(current.decision_status.eq('A_REVOIR').sum()),
            'n_class_changed_since_cutoff':int(evolution.classe_changee.sum()),
            'diagnostic_2024':diag.groupby('classification').agg(n=('topic_id','size'),
               persistence_rate=('future_persistence_indicateur_08','mean')).round(5).to_dict('index'),
            'temporal_cutoff':'2024-10',
            'old_rf_agreement_only_if_available':int(old.accord.sum()) if old_hash!='non_disponible' else None,
            'limitations':['Binaire heuristique non supervisee, pas une precision de classification validee',
                'Le clustering decouvre des groupes, leur denomination binaire est une politique explicite',
                'Le test future-persistence n est pas une verite terrain buzz/tendance',
                'Les snapshots GT normalises retrospectivement peuvent incorporer futur dans l echelle',
                'Peu de concepts, la stabilite par marché et par date doit etre testee',
                'La classification n estime PAS la duree: c est le role de M3']}
    (args.out/'rapport_m2_v31.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    write_file_manifest(args.out,args.input,{'n_topics':len(current),'m2_v2_sha256':old_hash,'cutoff_latest':latest.strftime('%Y-%m')})
    print(json.dumps({'out':str(args.out),**report},ensure_ascii=False,indent=2))


def run_predict(args):
    if args.out.exists():raise FileExistsError(f'Refuse ecrasement: {args.out}')
    if not args.model.exists():raise FileNotFoundError(args.model)
    if not args.input.exists():raise FileNotFoundError(args.input)
    import sys
    sys.path.insert(0,str(args.m2_dir))
    # Charger UNIQUEMENT les artefacts locaux dont l'origine est connue.
    model=joblib.load(args.model)
    raw=v3.read_data(args.input)
    cutoff=pd.Timestamp(args.cutoff) if args.cutoff else raw.date.max()
    snapshot,audit,cols=get_snapshot(raw,cutoff,args.m2_dir)
    if cols!=model['feature_columns']:raise ValueError('Schema de features incompatible')
    predicted=classify(snapshot,model['scaler'],model['kmeans'],model['cluster_means'],cols)
    args.out.mkdir(parents=True,exist_ok=False)
    predicted.to_csv(args.out/'m2_v31_predictions.csv',index=False)
    audit.to_csv(args.out/'audit_series.csv',index=False)
    write_file_manifest(args.out,args.input,{'model_sha256':digest(args.model),'n_topics':len(predicted),
              'cutoff':cutoff.strftime('%Y-%m'),'model_fitted_until':model['cutoff_trained']})
    print(json.dumps({'out':str(args.out),'topics':len(predicted),
                      'binary_counts':predicted.classification.value_counts().to_dict()},ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    tr=sub.add_parser('train')
    tr.add_argument('--input',type=Path,default=DEFAULT_GT)
    tr.add_argument('--m2-dir',type=Path,default=DEFAULT_M2)
    tr.add_argument('--out',type=Path,default=DEFAULT_OUT)
    tr.add_argument('--past-cutoff',default='2024-10-01')
    pr=sub.add_parser('predict')
    pr.add_argument('--input',type=Path,required=True)
    pr.add_argument('--model',type=Path,default=DEFAULT_OUT/'model_m2_v31.joblib')
    pr.add_argument('--m2-dir',type=Path,default=DEFAULT_M2)
    pr.add_argument('--out',type=Path,required=True)
    pr.add_argument('--cutoff',default=None)
    args=p.parse_args()
    try:
        if args.cmd=='train':run_train(args)
        else:run_predict(args)
    except (ValueError,FileNotFoundError,FileExistsError) as e:p.error(str(e))

if __name__=='__main__':main()
