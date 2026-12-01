"""SILLAGE M2 — nouvelle experience supervisee GT150, sans remplacer M2 V2.
Usage depuis ~/Projects/Givaudan:
 py -3.12 sillage_m2_retrain_gt150.py
Ne jamais interpreter des labels historiques non verifies comme une verite terrain.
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
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneOut

ROOT = Path.home() / "Projects" / "Givaudan"
M2 = ROOT / "SILLAGE_ROUA_PUBLICATION_ISOLEE_20261201/sillage-ml/m2_classifier_v2"
GT = ROOT / "SILLAGE_GT150_TECH_RELEASES/GT150_TECH_20261201T115640Z/csv/02_M3_M4_SERIES_94MOIS_TECH_PASS.csv"
LABELS = M2 / "data/raw/reference_30_aliments_pistache_PROVISOIRE.csv"
OUT = ROOT / "SILLAGE_M2_GT150_RETRAIN_V1"

sys.path.insert(0, str(M2))
from sillage_v2.features import FEATURE_COLUMNS, FeaturePolicy, features_for_new_topic

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    for f in (GT, LABELS):
        if not f.is_file():
            raise FileNotFoundError(f)
    if OUT.exists():
        raise FileExistsError(f"Dossier deja present (ne pas ecraser): {OUT}")
    raw = pd.read_csv(GT, low_memory=False)
    needed = {"topic_id", "country_iso2", "period_start", "value",
              "normalization_scope_id", "is_synthetic", "data_status"}
    if needed - set(raw.columns):
        raise ValueError(f"Colonnes GT150 absentes: {sorted(needed-set(raw.columns))}")
    real = raw["is_synthetic"].astype(str).str.lower().eq("false")
    valid = raw["data_status"].eq("TECHNICAL_PASS_NOT_BUSINESS_VALIDATED")
    if not (real & valid).all():
        raise ValueError("Fichier de travail contient des lignes non TECH_PASS ou synthetiques")
    raw["topic_id"] = raw["topic_id"].astype(str).str.strip()
    raw["country_iso2"] = raw["country_iso2"].astype(str).str.upper().str.strip()
    raw["period_start"] = pd.to_datetime(raw["period_start"], errors="raise").dt.strftime("%Y-%m")
    raw["value"] = pd.to_numeric(raw["value"], errors="raise")
    if not np.isfinite(raw["value"]).all() or not raw["value"].between(0,100).all():
        raise ValueError("Indices hors [0,100]")
    if raw.duplicated(["topic_id", "country_iso2", "period_start"]).any():
        raise ValueError("Doublons topic/pays/mois")
    if raw.groupby(["topic_id", "country_iso2"])["normalization_scope_id"].nunique().gt(1).any():
        raise ValueError("Normalisation heterogene dans une meme serie")

    ref = pd.read_csv(LABELS, encoding="utf-8-sig", low_memory=False)
    if {"topic_id", "label"} - set(ref):
        raise ValueError("Fichier historique sans topic_id/label")
    ref["topic_id"] = ref["topic_id"].astype(str).str.strip()
    ref["label"] = ref["label"].astype(str).str.strip().str.lower()
    if not ref["label"].isin(["buzz", "tendance"]).all():
        raise ValueError("Labels historiques non conformes")
    if ref.groupby("topic_id")["label"].nunique().gt(1).any():
        raise ValueError("Labels contradictoires")
    label_map = ref.groupby("topic_id")["label"].first().to_dict()
    label_map.pop("oud", None)

    feats, audit = [], []
    for topic, group in raw.groupby("topic_id", sort=True):
        status, reason = "eligible", ""
        try:
            frame = group.rename(columns={
                "country_iso2": "zone",
                "period_start": "mois",
                "value": "indice_0_100",
            })[["zone","mois","indice_0_100"]]
            # Compatibilite avec la V2, y compris les cas a un seul pays
            f = features_for_new_topic(frame, FeaturePolicy(min_zones=1))
            item = {"topic_id": topic, "label_historique":label_map.get(topic,""),
                    "n_pays":int(group.country_iso2.nunique()),
                    "n_observations":len(group)}
            item.update(f)
            feats.append(item)
        except (ValueError, TypeError, KeyError) as ex:
            status, reason = "exclu", str(ex)
        audit.append({"topic_id":topic, "status":status,"reason":reason,
                      "has_historical_label":topic in label_map,
                      "n_pays":int(group.country_iso2.nunique())})
    features = pd.DataFrame(feats)
    if features.empty:
        raise ValueError("Aucune caracteristique extraite")
    labeled = features.loc[features.label_historique.isin(["buzz","tendance"])].copy()
    unlabeled = features.loc[~features.label_historique.isin(["buzz","tendance"])].copy()
    if labeled.label_historique.nunique()!=2 or len(labeled)<10:
        raise ValueError(f"Etiquettes insuffisantes pour entrainer M2 : {len(labeled)} sujets, classes {labeled.label_historique.unique()}")
    x = labeled[FEATURE_COLUMNS].to_numpy(float)
    y = labeled.label_historique.eq("tendance").astype(int).to_numpy()
    model_spec = RandomForestClassifier(
        n_estimators=200,max_depth=3,min_samples_leaf=2,
        class_weight="balanced",random_state=42,n_jobs=1)
    pred = np.zeros(len(labeled),dtype=int)
    prob = np.zeros(len(labeled),dtype=float)
    for tr,te in LeaveOneOut().split(x):
        if len(np.unique(y[tr]))<2:
            raise ValueError("Fold sans les deux classes")
        model=clone(model_spec)
        model.fit(x[tr],y[tr])
        pred[te]=model.predict(x[te])
        prob[te]=model.predict_proba(x[te])[:,list(model.classes_).index(1)]
    metrics={
        "n_labeled":len(labeled),
        "n_buzz":int((y==0).sum()),
        "n_tendance":int((y==1).sum()),
        "n_unlabeled_eligible":len(unlabeled),
        "n_excluded":sum(a["status"]=="exclu" for a in audit),
        "accuracy_looto":float(accuracy_score(y,pred)),
        "balanced_accuracy_looto":float(balanced_accuracy_score(y,pred)),
        "f1_macro_looto":float(f1_score(y,pred,average="macro",zero_division=0)),
        "confusion_matrix_order_buzz_tendance":confusion_matrix(y,pred,labels=[0,1]).tolist(),
        "errors":labeled.loc[y!=pred,"topic_id"].tolist(),
        "evaluation":"leave_one_topic_out_retrospective; not early_prediction",
        "labels":"historic_team_labels_not_independently_validated; pistachio_provisional",
        "model_selection":"RF hyperparameters frozen to M2 V2; no winner search on new data",
        "gt_normalization":"retrospective, possible future-scaling leakage",
        "no_gt150_label_invention":True
    }
    final=clone(model_spec).fit(x,y)
    OUT.mkdir(parents=True,exist_ok=False)
    features.to_csv(OUT/"features_gt150.csv",index=False)
    pd.DataFrame(audit).to_csv(OUT/"audit_gt150.csv",index=False)
    cv=labeled[["topic_id","label_historique"]].copy()
    cv["prediction_oof"]=np.where(pred==1,"tendance","buzz")
    cv["score_tendance_non_calibre"]=prob
    cv["correct_oof"]=pred==y
    cv.to_csv(OUT/"predictions_labeled_looto.csv",index=False)
    if not unlabeled.empty:
        xu=unlabeled[FEATURE_COLUMNS].to_numpy(float)
        pu=final.predict(xu)
        pr=final.predict_proba(xu)[:,list(final.classes_).index(1)]
        result=unlabeled[["topic_id","n_pays","n_observations"]].copy()
        result["prediction"]=np.where(pu==1,"tendance","buzz")
        result["score_tendance_non_calibre"]=pr
        result["statut"]="EXPLORATOIRE_SANS_LABEL_VERIFIE"
    else:
        result=pd.DataFrame(columns=["topic_id","n_pays","n_observations","prediction","score_tendance_non_calibre","statut"])
    result.to_csv(OUT/"predictions_new_topics.csv",index=False)
    joblib.dump({
        "model":final,"feature_columns":FEATURE_COLUMNS,
        "model_type":"Random Forest","training_topic_ids":labeled.topic_id.tolist(),
        "training_n":len(labeled),"label_status":"historic_unverified",
        "scope":"GT150 retrospective full trajectories",
    },OUT/"model_m2_gt150_v1.joblib")
    (OUT/"metrics_gt150.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    manifest={
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),
        "source_gt150":str(GT),"source_sha256":digest(GT),
        "labels_historic":str(LABELS),"labels_sha256":digest(LABELS),
        "python":platform.python_version(),"sklearn":sklearn.__version__,
        "features":FEATURE_COLUMNS,
        "n_topics_raw":int(raw.topic_id.nunique()),
        "n_rows_raw":len(raw),
        "protocol":"GT150 94-month curves, historical labels only, LOOTO, frozen RF"
    }
    (OUT/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(OUT),**metrics},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
