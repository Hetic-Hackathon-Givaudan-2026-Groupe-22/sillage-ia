"""SILLAGE M2 V3 — exploration hybride des trajectoires Google Trends.

Ce script ne remplace pas M2 V2, n'invente aucune etiquette, et ne valide PAS
une capacite prospective a detecter les tendances durables. Python >=3.12.

Lancement depuis ~/Projects/Givaudan :
  py -3.12 sillage_m2_v3_hybride_gt150.py

Dependances: pandas, numpy, scikit-learn, joblib et module sillage_v2 local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import load
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

HOME = Path.home() / "Projects" / "Givaudan"
DEFAULT_GT = HOME / "SILLAGE_GT150_TECH_RELEASES/GT150_TECH_20261201T115640Z/csv/02_M3_M4_SERIES_94MOIS_TECH_PASS.csv"
DEFAULT_M2 = HOME / "SILLAGE_ROUA_PUBLICATION_ISOLEE_20261201/sillage-ml/m2_classifier_v2"
DEFAULT_OUT = HOME / "SILLAGE_M2_V3_HYBRIDE_GT150_20261201"
DERIVED = ["med_recent_3_vs_12", "med_early_to_late", "med_peak_age_fraction", "med_recent_volatility"]
MIN_MONTHS = 24
RANDOM_STATE = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_data(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, low_memory=False)
    required = {"topic_id", "country_iso2", "period_start", "value", "normalization_scope_id", "is_synthetic", "data_status"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Colonnes manquantes: {sorted(missing)}")
    good = raw["is_synthetic"].astype(str).str.lower().eq("false") & raw["data_status"].eq("TECHNICAL_PASS_NOT_BUSINESS_VALIDATED")
    if not good.all():
        raise ValueError("Source fournie contient des lignes non admissibles: selectionner le TECH_PASS uniquement")
    raw["topic_id"] = raw["topic_id"].astype(str).str.strip()
    raw["country_iso2"] = raw["country_iso2"].astype(str).str.strip().str.upper()
    raw["date"] = pd.to_datetime(raw["period_start"], errors="raise")
    if not raw.date.dt.day.eq(1).all():
        raise ValueError("period_start doit commencer le premier jour du mois")
    raw["value"] = pd.to_numeric(raw["value"], errors="raise")
    if not np.isfinite(raw.value.to_numpy(float)).all() or not raw.value.between(0, 100).all():
        raise ValueError("Indices Google Trends non finis ou hors [0,100]")
    if raw.duplicated(["topic_id", "country_iso2", "date"]).any():
        raise ValueError("Doublons topic/pays/mois")
    if raw.groupby(["topic_id", "country_iso2"])["normalization_scope_id"].nunique().gt(1).any():
        raise ValueError("Multiple scopes de normalisation dans une meme serie")
    return raw


def derived_zone(x: np.ndarray) -> dict[str, float]:
    if len(x) < MIN_MONTHS:
        raise ValueError("historique inferieur a 24 mois")
    recent3, recent12, prior12 = float(np.mean(x[-3:])), float(np.mean(x[-12:])), float(np.mean(x[-24:-12]))
    return {
        "med_recent_3_vs_12": float(np.clip((recent3 - recent12) / max(recent12, 5.0), -2.0, 5.0)),
        "med_early_to_late": float(np.clip((recent12 - prior12) / max(prior12, 5.0), -2.0, 5.0)),
        "med_peak_age_fraction": float((len(x) - 1 - int(np.argmax(x))) / max(len(x) - 1, 1)),
        "med_recent_volatility": float(np.std(x[-12:]) / max(recent12, 5.0)),
    }


def extract_snapshot(raw: pd.DataFrame, cutoff: pd.Timestamp, original_feature_columns, feature_function, policy_class):
    prefix = raw.loc[raw.date <= cutoff].copy()
    rows, audit = [], []
    for topic, group in prefix.groupby("topic_id", sort=True):
        valid_zones = []
        for country, zg in group.groupby("country_iso2", sort=True):
            zg = zg.sort_values("date")
            dates = zg.date.to_numpy(dtype="datetime64[ns]")
            expected = pd.date_range(zg.date.iloc[0], zg.date.iloc[-1], freq="MS").to_numpy(dtype="datetime64[ns]")
            if len(zg) < MIN_MONTHS or not np.array_equal(dates, expected):
                continue
            valid_zones.append((country, zg))
        # 1 pays minimum, afin de documenter explicitement les concepts de faible couverture.
        if not valid_zones:
            audit.append({"topic_id": topic, "cutoff": cutoff.strftime("%Y-%m"), "status": "EXCLU_SERIE_INCOMPLETE", "n_countries": 0})
            continue
        frame = pd.concat([pd.DataFrame({
            "zone": country,
            "mois": zg.date.dt.strftime("%Y-%m"),
            "indice_0_100": zg.value.to_numpy(float),
        }) for country, zg in valid_zones], ignore_index=True)
        try:
            seven = feature_function(frame, policy_class(min_months=MIN_MONTHS, min_zones=1))
        except (ValueError, TypeError, KeyError) as exc:
            audit.append({"topic_id": topic, "cutoff": cutoff.strftime("%Y-%m"), "status": "EXCLU_FEATURES", "n_countries": len(valid_zones), "reason": str(exc)})
            continue
        more = {key: float(np.median([derived_zone(zg.value.to_numpy(float))[key] for _, zg in valid_zones])) for key in DERIVED}
        row = {"topic_id": topic, "cutoff": cutoff.strftime("%Y-%m"), "n_countries": len(valid_zones),
               "n_observations": int(sum(len(zg) for _, zg in valid_zones)), **seven, **more}
        rows.append(row)
        audit.append({"topic_id": topic, "cutoff": cutoff.strftime("%Y-%m"), "status": "OK_1_PAYS" if len(valid_zones) == 1 else "OK", "n_countries": len(valid_zones)})
    return pd.DataFrame(rows), pd.DataFrame(audit)


def heuristic(row: pd.Series) -> tuple[str, str]:
    """Regles explicables: interpretations exploratoires, PAS des labels vrais."""
    active, near, recent, concentration = (float(row[c]) for c in (
        "med_active_fraction", "med_recent_to_peak", "med_recent_vs_history", "med_peak_concentration"))
    recent3 = float(row["med_recent_3_vs_12"])
    if active >= .55 and near >= .45:
        return "persistance_observee", "Activite frequente et niveau recent encore eleve par rapport au pic"
    if recent3 >= .25 and near >= .20:
        return "acceleration_recente", "Hausse des 3 derniers mois par rapport aux 12 derniers mois"
    if near < .25 and (concentration >= .15 or active < .3):
        return "pic_suivi_repli_probable", "Niveau recent tres inferieur au pic; lecture retrospective seulement"
    if active < .20 and near < .25:
        return "faible_attention", "Attention relative faible et rarement active"
    if recent > .20 and near >= .25:
        return "interet_recent_soutenu", "Niveau recent eleve comparativement a l'historique"
    return "profil_incertain", "Trajectoire non tranchee par les regles predefinies"


def clusters(features: pd.DataFrame, columns: list[str], *, min_cluster_size: int = 2):
    x = features[columns].to_numpy(dtype=float)
    if len(x) < 8 or not np.isfinite(x).all():
        raise ValueError("Nombre ou valeurs de features insuffisants pour le clustering")
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    # Cherche seulement la structure des trajectoires, sans label historique et sans test futur.
    tested = []
    for k in range(2, min(7, len(x) - 1)):
        km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
        p = km.fit_predict(z)
        min_size = int(np.bincount(p).min())
        if min_size < min_cluster_size:
            continue
        tested.append((float(silhouette_score(z, p)), k))
    if not tested:
        raise ValueError("Clustering non conclu: aucun k n'a une taille de groupe acceptable")
    score, k = max(tested, key=lambda t: (t[0], -t[1]))
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(z)
    ids = km.predict(z)
    # La distance n'est pas une probabilite ni une confiance calibree.
    distances = km.transform(z)
    best_dist = distances[np.arange(len(z)), ids]
    second_dist = np.partition(distances, 1, axis=1)[:, 1]
    margin = (second_dist - best_dist) / np.maximum(second_dist, 1e-9)
    return ids.astype(int), margin, {"k": int(k), "silhouette": score, "tested": [{"k":int(j),"silhouette":float(s)} for s,j in tested], "min_cluster_size":min_cluster_size}


def infer_with_legacy(features, model_path: Path, cols: list[str]):
    if not model_path.is_file():
        return pd.DataFrame({"topic_id":features.topic_id, "m2_v2_reference": "NON_DISPONIBLE", "m2_v2_score_non_calibre":np.nan}), "non_disponible"
    # joblib est un format pickle: ne charger que notre artefact local de confiance.
    old = load(model_path)
    if list(old["feature_columns"]) != cols:
        raise ValueError("Features V2 incompatibles")
    x = features[cols].to_numpy(float)
    p = old["model"].predict(x)
    classes = list(old["model"].classes_)
    proba = old["model"].predict_proba(x)[:,classes.index(1)]
    return pd.DataFrame({"topic_id":features.topic_id, "m2_v2_reference":np.where(p==1,"tendance","buzz"), "m2_v2_score_non_calibre":proba}), sha256(model_path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_GT)
    ap.add_argument("--m2-dir", type=Path, default=DEFAULT_M2)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--past-cutoff", default="2024-10-01")
    args=ap.parse_args()
    for path in (args.input, args.m2_dir / "sillage_v2/features.py"):
        if not path.is_file():
            ap.error(f"Fichier absent: {path}")
    if args.out.exists():
        ap.error(f"Dossier de sortie deja present; refuse d'ecraser: {args.out}")
    sys.path.insert(0, str(args.m2_dir))
    from sillage_v2.features import FEATURE_COLUMNS, FeaturePolicy, features_for_new_topic
    raw=read_data(args.input)
    latest=raw.date.max()
    past=pd.Timestamp(args.past_cutoff)
    if not raw.date.min() + pd.DateOffset(months=MIN_MONTHS+12) <= past < latest - pd.DateOffset(months=12):
        ap.error("Date de coupe historique incompatible: exiger au moins 12 mois futurs")
    cols=list(FEATURE_COLUMNS)+DERIVED
    now, audit_now=extract_snapshot(raw,latest, FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy)
    before,audit_before=extract_snapshot(raw,past, FEATURE_COLUMNS,features_for_new_topic,FeaturePolicy)
    for f in (now,before):
        if f.empty:
            raise ValueError("Aucun sujet eligible")
        f["decision_m2_v3"],f["justification"] = zip(*(heuristic(row) for _,row in f.iterrows()))
        ids,margins,meta=clusters(f,cols)
        f["cluster_id"] = ids
        f["cluster_margin_non_calibree"] = margins
        if f is now:
            now_clustering=meta
        else:
            past_clustering=meta
    legacy_path=args.m2_dir / "artifacts/comparison_v2/model_v2.joblib"
    old,old_sha=infer_with_legacy(now,legacy_path,list(FEATURE_COLUMNS))
    now=now.merge(old,on="topic_id",validate="one_to_one")
    compare=before[["topic_id","decision_m2_v3"]].rename(columns={"decision_m2_v3":"decision_past"}).merge(
        now[["topic_id","decision_m2_v3"]].rename(columns={"decision_m2_v3":"decision_latest"}),on="topic_id",how="inner",validate="one_to_one")
    compare["decision_changed"] = compare.decision_past != compare.decision_latest
    # Comparer la persistance future avec les indices futurs UNIQUEMENT APRES les decisions du cutoff.
    # Ce diagnostic retrospectif n'est pas une validation de labels buzz/tendance.
    future=raw[(raw.date>past)&(raw.date <= past + pd.DateOffset(months=12))]
    origin=raw[(raw.date>past-pd.DateOffset(months=12))&(raw.date<=past)]
    def zone_summary(frame):
        return frame.groupby(["topic_id","country_iso2"])["value"].mean().rename("level")
    origin_level=zone_summary(origin)
    future_level=zone_summary(future)
    matched=pd.concat([origin_level.rename("origin_level"),future_level.rename("future_level")],axis=1).dropna()
    matched["future_to_past_ratio"] = matched.future_level / matched.origin_level.clip(lower=5)
    topic_ratio=matched.groupby(level=0)["future_to_past_ratio"].median().rename("median_future_12m_to_past_12m_ratio")
    compare=compare.merge(topic_ratio,left_on="topic_id",right_index=True,how="left")
    compare["future_persistence_indicator_ge_0_8"] = np.where(
        compare["median_future_12m_to_past_12m_ratio"].isna(),
        np.nan,
        (compare["median_future_12m_to_past_12m_ratio"]>=0.8).astype(float))
    # Cluster IDs sont arbitraires: ARI se calcule sur sujets communs, sans comparer numeriquement les IDs.
    cluster_compare=before[["topic_id","cluster_id"]].merge(now[["topic_id","cluster_id"]],on="topic_id",suffixes=("_past","_latest"))
    ari=float(adjusted_rand_score(cluster_compare.cluster_id_past,cluster_compare.cluster_id_latest)) if len(cluster_compare)>1 else None
    cluster_profile=now.groupby("cluster_id",sort=True).agg(
        n_topics=("topic_id","size"), n_countries_median=("n_countries","median"),
        median_active_fraction=("med_active_fraction","median"),
        median_recent_to_peak=("med_recent_to_peak","median"),
        median_peak_concentration=("med_peak_concentration","median"),
        median_recent_3_vs_12=("med_recent_3_vs_12","median")) .reset_index()
    decisions=now.groupby(["cluster_id","decision_m2_v3"],sort=True).size().reset_index(name="n_topics")

    args.out.mkdir(parents=True,exist_ok=False)
    now.to_csv(args.out/"m2_v3_decisions_latest.csv",index=False)
    before.to_csv(args.out/"m2_v3_decisions_cutoff_2024_10.csv",index=False)
    compare.to_csv(args.out/"m2_v3_retrospective_12m.csv",index=False)
    pd.concat([audit_now,audit_before],ignore_index=True).to_csv(args.out/"audit_series.csv",index=False)
    cluster_profile.to_csv(args.out/"clusters_profiles_latest.csv",index=False)
    decisions.to_csv(args.out/"clusters_decisions_latest.csv",index=False)
    report={
        "version":"m2_v3_hybrid_exploratory_2026-12-01",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "source_file":str(args.input),"source_sha256":sha256(args.input),
        "source_rows":len(raw),"source_topics":int(raw.topic_id.nunique()),
        "latest_cutoff":latest.strftime("%Y-%m"),"past_cutoff":past.strftime("%Y-%m"),
        "n_latest":len(now),"n_past":len(before),"n_common":len(compare),
        "latest_decisions":now.decision_m2_v3.value_counts().to_dict(),
        "clustering_latest":now_clustering,"clustering_past":past_clustering,
        "cluster_stability_ari_between_snapshots":ari,
        "n_decisions_changed":int(compare.decision_changed.sum()),
        "median_future_persistence_indicator":"median(country future12mean/max(past12mean,5)); threshold >=0.8 exploratory",
        "future_diagnostic_on_2024_10_cutoff_only":True,
        "legacy_rf_reference_sha256":old_sha,
        "legacy_rf_is_training_target":False,
        "trained_supervised_classifier":False,
        "limitations":[
            "Clustering non supervise par KMeans; les noms de comportements proviennent de regles heuristiques, pas d'etiquettes prouvees.",
            "Les clusters n'apprennent pas la semantique buzz/durable automatiquement; les regles interpretable sont distinctes des clusters.",
            "Les references Random Forest V2 ne sont pas utilisees pour entrainer KMeans ni pour definir les regles.",
            "Les indices Google Trends sont normalises par requete/pays et periode, potentiellement avec information future.",
            "Le cutoff 2024-10 evalue une stabilite descriptive; pas une performance de prediction precoce validee.",
            "Les indicateurs >=0.8 sont exploratoires; les changements entre deux snapshots ne mesurent pas une precision de classification.",
            "Les concepts avec un seul pays sont gardes et signales; on ne compare pas les indices comme des volumes entre pays.",
            "Ne pas publier des donnees Google Trends sans verifier les droits de redistribution.",
        ],
        "python":platform.python_version(),"sklearn":sklearn.__version__,
    }
    (args.out/"rapport_m2_v3.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    readme=("# SILLAGE M2 V3 - experiment hybride GT150\n\n"
      "Ce dossier est une experience additive : le Random Forest M2 V2 demeure inchange.\n\n"
      "- `m2_v3_decisions_latest.csv`: caracteristiques, decisions descriptives automatiques, clusters, RF V2 de reference.\n"
      "- `m2_v3_decisions_cutoff_2024_10.csv`: meme analyse n'utilisant que le passe jusqu'en octobre 2024.\n"
      "- `m2_v3_retrospective_12m.csv`: diagnostic des 12 mois suivants, sans utiliser ces mois pour calculer la decision au cutoff.\n"
      "- `clusters_profiles_latest.csv`, `clusters_decisions_latest.csv`: lecture et interpretations des groupes.\n"
      "- `audit_series.csv`: exclusions, couverture et controles.\n"
      "- `rapport_m2_v3.json`: effectifs, regles, limites, tracabilite.\n\n"
      "**IMPORTANT:** clustering = decouverte de groupes; classement = regles exploratoires separees. "
      "Aucun score de precision supervisee n'est revendique. La normalisation retrospectives de Google Trends "
      "rend l'evaluation prospective incomplete.\n")
    (args.out/"README.md").write_text(readme,encoding="utf-8")
    print(json.dumps({"out":str(args.out),"topics":len(now),"clusters":now_clustering,
      "decisions":report["latest_decisions"],"changed_since_cutoff":int(compare.decision_changed.sum())},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
