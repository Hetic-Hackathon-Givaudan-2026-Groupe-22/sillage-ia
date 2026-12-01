"""SILLAGE — audit approfondi M2 V3.1, sans écrasement, sans modification du modèle.

5 cutoffs historiques, robustesse par marché, sensibilité K=4/6 et seuil 0.45/0.50/0.55.
Les indicateurs 'persistants' NE SONT PAS des labels buzz/tendance indépendants.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
import sillage_m2_v3_hybride_gt150 as v3
import sillage_m2_v31_binaire_gt150 as m2

ROOT = Path.home() / "Projects" / "Givaudan"
GT = v3.DEFAULT_GT
M2DIR = v3.DEFAULT_M2
OUT = ROOT / "SILLAGE_M2_V31_EVALUATION_APPROFONDIE_V1"
DATES = ["2023-10-01","2024-04-01","2024-10-01","2025-04-01","2025-10-01"]
MARKETS = ["AE","FR","US","JP","KR"]

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def fit_fixed(feat, cols, k):
    x=feat[cols].to_numpy(float)
    sc=StandardScaler().fit(x)
    z=sc.transform(x)
    km=KMeans(n_clusters=k,random_state=42,n_init=20).fit(z)
    individual=m2.individual_score(feat)
    cm={j:float(individual[km.labels_==j].mean()) for j in range(k)}
    return sc,km,cm

def snapshot(raw,date,cols7,feature_function,policy):
    return v3.extract_snapshot(raw,pd.Timestamp(date),cols7,feature_function,policy)[0]

def evaluate_proxy(raw, date, classifications):
    d=m2.persistence_diagnostic(raw,pd.Timestamp(date),classifications)
    d=d.dropna(subset=["future_persistence_indicateur_08"])
    y=d.future_persistence_indicateur_08.to_numpy(int)
    p=d.classification.eq("tendance").to_numpy(int)
    tp=int(((p==1)&(y==1)).sum())
    fn=int(((p==0)&(y==1)).sum())
    fp=int(((p==1)&(y==0)).sum())
    tn=int(((p==0)&(y==0)).sum())
    return {
        "date":date[:7],"n":len(d),"TP_persistance":tp,
        "FN_persistance":fn,"FP_persistance":fp,"TN_persistance":tn,
        "recall_persistance":round(tp/(tp+fn),4) if tp+fn else None,
        "specificite_non_persistance":round(tn/(tn+fp),4) if tn+fp else None,
        "accord_proxy_pas_accuracy":round((tp+tn)/len(d),4) if len(d) else None,
        "fraction_persistante":round(float(y.mean()),4) if len(y) else None,
    },d

def main():
    if OUT.exists():
        raise FileExistsError(f"Refus d'écraser {OUT}")
    sys.path.insert(0,str(M2DIR))
    from sillage_v2.features import FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy
    if not GT.is_file():raise FileNotFoundError(GT)
    raw=v3.read_data(GT)
    cols=list(FEATURE_COLUMNS)+v3.DERIVED
    histories=[]
    preds={}
    diagnostics=[]
    print("=== EVALUATION TEMPORALITE ===", flush=True)
    for date in DATES:
        feat=snapshot(raw,date,FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy)
        if len(feat)<12:raise ValueError(f"Pas assez de concepts au cutoff {date}")
        s,km,means,selection=m2.train_kmeans(feat,cols)
        d=m2.classify(feat,s,km,means,cols)
        preds[date]=d
        r,detail=evaluate_proxy(raw,date,d)
        r.update({"n_topics":len(d),"k":selection["chosen_k"],
                  "n_a_revoir":int(d.decision_status.eq("A_REVOIR").sum()),
                  "n_buzz":int(d.classification.eq("buzz").sum()),
                  "n_tendance":int(d.classification.eq("tendance").sum())})
        histories.append(r)
        detail["cutoff"]=date[:7]
        diagnostics.append(detail)
        print(date[:7],r,flush=True)

    # Stabilité entre cutoffs : interpréter les changements, pas appeler cela des erreurs.
    transitions=[]
    for a,b in zip(DATES,DATES[1:]):
        left=preds[a][["topic_id","classification","profil_temporel"]]
        right=preds[b][["topic_id","classification","profil_temporel"]]
        joined=left.merge(right,on="topic_id",suffixes=("_before","_after"),validate="one_to_one")
        changed=joined[joined.classification_before!=joined.classification_after].copy()
        changed["from_month"]=a[:7];changed["to_month"]=b[:7]
        transitions.append(changed)

    latest=preds[DATES[-1]]
    print("\n=== ROBUSTESSE K ET SEUIL (sur dernier cutoff historique) ===",flush=True)
    target=latest
    feats=snapshot(raw,DATES[-1],FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy)
    standard=latest[["topic_id","classification","cluster_id"]].rename(
        columns={"classification":"reference_class","cluster_id":"reference_cluster"})
    perturbations=[]
    for k in (4,6):
        sc,km,means=fit_fixed(feats,cols,k)
        other=m2.classify(feats,sc,km,means,cols)
        j=other.merge(standard,on="topic_id",validate="one_to_one")
        perturbations.append({
            "perturbation":f"k={k}",
            "n_topics_common":len(j),
            "n_class_flips":int((j.classification!=j.reference_class).sum()),
            "flip_rate":round(float((j.classification!=j.reference_class).mean()),4),
            "cluster_ARI_comparaison_numero_invariant":round(float(adjusted_rand_score(j.reference_cluster,j.cluster_id)),4),
        })
    for threshold in (0.45,0.55):
        adjusted=np.where(latest.score_orientation_non_calibre>=threshold,"tendance","buzz")
        perturbations.append({
            "perturbation":f"seuil={threshold}",
            "n_topics_common":len(latest),
            "n_class_flips":int(np.sum(adjusted!=latest.classification)),
            "flip_rate":round(float(np.mean(adjusted!=latest.classification)),4),
            "cluster_ARI_comparaison_numero_invariant":None,
        })
    print(pd.DataFrame(perturbations).to_string(index=False),flush=True)

    print("\n=== ABLATION D'UN MARCHE (sur dernier cutoff historique) ===",flush=True)
    drops=[];dropped_topics=[]
    for market in MARKETS:
        r=raw[raw.country_iso2!=market]
        ft=snapshot(r,DATES[-1],FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy)
        if len(ft)<8:continue
        sc,km,means,sel=m2.train_kmeans(ft,cols)
        out=m2.classify(ft,sc,km,means,cols)
        j=latest[["topic_id","classification"]].merge(
            out[["topic_id","classification"]],on="topic_id",suffixes=("_full","_without"),validate="one_to_one")
        flips=j[j.classification_full!=j.classification_without].copy()
        flips["market_removed"]=market
        dropped_topics.append(flips)
        drops.append({
            "market_removed":market,"topics_evaluable":len(j),
            "topics_lost":len(latest)-len(j),
            "n_decisions_changed":len(flips),
            "flip_rate":round(len(flips)/len(j),4) if len(j) else None,
            "k_retrained":sel["chosen_k"],
        })
    print(pd.DataFrame(drops).to_string(index=False),flush=True)

    OUT.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(histories).to_csv(OUT/"audit_multidates_12m.csv",index=False)
    pd.concat(diagnostics,ignore_index=True).to_csv(OUT/"diagnostics_12m_detail.csv",index=False)
    pd.concat(transitions,ignore_index=True).to_csv(OUT/"changements_classes_entre_dates.csv",index=False)
    pd.DataFrame(perturbations).to_csv(OUT/"robustesse_k_et_seuil.csv",index=False)
    pd.DataFrame(drops).to_csv(OUT/"robustesse_suppression_marche.csv",index=False)
    if dropped_topics:
        pd.concat(dropped_topics,ignore_index=True).to_csv(OUT/"details_decisions_sensibles_aux_marches.csv",index=False)
    plan={
        "date_utc":datetime.now(timezone.utc).isoformat(),
        "gt150_sha256":sha(GT),
        "cutoffs":DATES,
        "purpose":"Evaluation retrospective de la robustesse M2 V3.1, PAS reentrainement final",
        "no_modified_previous_artifacts":True,
        "proxy_definition":"ratio median par pays: moyenne future 12m / max(moyenne passee 12m,5) >=0.8",
        "known_limitations":[
            "Le proxy 12 mois n'est pas une verite terrain buzz/tendance",
            "Normalisation Google Trends retroactive, risque de fuite implicite",
            "Le seuil 0.5 et les poids 80/20 sont heuristiques",
            "Les decisions a faible couverture par pays restent fragiles",
            "Pas de selection des seuils sur les performances des tests",
            "Aucun concept totalement hors entrainement du clustering pour l'evaluation nouvelle-entree"
        ]
    }
    (OUT/"protocole.json").write_text(json.dumps(plan,indent=2,ensure_ascii=False),encoding="utf-8")
    print("\nAudit sauve dans",OUT,flush=True)
if __name__=="__main__": main()
