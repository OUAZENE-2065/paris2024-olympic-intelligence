"""Experiments for M3 SportMatch (multiclass) and M4 discipline archetypes (clustering)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, balanced_accuracy_score, calinski_harabasz_score, davies_bouldin_score, f1_score,
                             log_loss, silhouette_score, top_k_accuracy_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olympics.config import REPORTS_DIR, SEED  # noqa: E402
from olympics.data.loader import load_warehouse  # noqa: E402
from olympics.models.sport import (CLUSTER_FEATURES, SPORT_CAT, SPORT_NUM, discipline_profiles,  # noqa: E402
                                   sport_frame, sport_preprocessor)
from olympics.tracking import wandb_utils as wb  # noqa: E402

OUT = REPORTS_DIR / "sport_experiments.json"


def _macro_topk(y, P, labels, k):
    top = np.argsort(-P, axis=1)[:, :k]
    hit = (labels[top] == y[:, None]).any(1)
    return float(pd.Series(hit).groupby(y).mean().mean())


def sport_models():
    from lightgbm import LGBMClassifier
    return {
        "knn_k50": KNeighborsClassifier(50, weights="distance"),
        "logreg_multinomial": LogisticRegression(max_iter=3000, C=1.0),
        "random_forest": RandomForestClassifier(500, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                                   verbose=-1, random_state=SEED),
        "mlp": MLPClassifier((64, 64), alpha=1e-2, early_stopping=True, max_iter=500, random_state=SEED),
        "logreg_balanced": LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"),
        "lightgbm_balanced": LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                            min_child_samples=20, class_weight="balanced", verbose=-1,
                                            random_state=SEED),
        "random_forest_balanced": RandomForestClassifier(500, min_samples_leaf=5, class_weight="balanced",
                                                         n_jobs=-1, random_state=SEED),
    }


def exp_sportmatch(w, results):
    df = sport_frame(w)
    y = df["discipline"].to_numpy(dtype=object)
    labels = np.unique(y).astype(object)
    print(f"  SportMatch data: {len(df)} athletes, {len(labels)} disciplines")
    run = wb.init_run("S1-sportmatch", "experiment", "sport-experiments", tags=["multiclass"],
                      config={"n": len(df), "classes": len(labels)})
    skf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y))
    res = {"n_athletes": len(df), "n_classes": len(labels), "classes": labels.tolist()}
    prior = pd.Series(y).value_counts(normalize=True).reindex(labels).values
    res["prior_baseline"] = {"top1": float(prior.max()), "top3": float(np.sort(prior)[-3:].sum()),
                             "log_loss": float(log_loss(y, np.tile(prior, (len(y), 1)), labels=labels)),
                             "balanced_acc": 1 / len(labels), "macro_top3_recall": 3 / len(labels)}
    print(f"  prior baseline {res['prior_baseline']}")
    for ctx in (False, True):
        for name, est in sport_models().items():
            P = np.zeros((len(df), len(labels)))
            for tr, te in skf:
                pipe = Pipeline([("prep", sport_preprocessor(ctx)), ("m", est)])
                pipe.fit(df.iloc[tr][SPORT_NUM + SPORT_CAT], y[tr])
                proba = pipe.predict_proba(df.iloc[te][SPORT_NUM + SPORT_CAT])
                P[np.ix_(te, np.searchsorted(labels, pipe.classes_))] = proba
            key = f"{name}{'+continent' if ctx else ''}"
            m = {"top1": float(top_k_accuracy_score(y, P, k=1, labels=labels)),
                 "top3": float(top_k_accuracy_score(y, P, k=3, labels=labels)),
                 "macro_f1": float(f1_score(y, labels[P.argmax(1)], average="macro")),
                 "log_loss": float(log_loss(y, np.clip(P, 1e-6, 1), labels=labels)),
                 "balanced_acc": float(balanced_accuracy_score(y, labels[P.argmax(1)])),
                 "macro_top3_recall": _macro_topk(y, P, labels, 3)}
            res[key] = m
            print(f"  {key:36s} top1={m['top1']:.3f} top3={m['top3']:.3f} F1={m['macro_f1']:.3f} "
                  f"balAcc={m['balanced_acc']:.3f} mTop3={m['macro_top3_recall']:.3f} LL={m['log_loss']:.3f}")
            wb.log(run, {f"{key}/{k}": v for k, v in m.items()})
    # KDE-Bayes over ALL disciplines from age+gender only (covers sports without height data)
    a = w.athletes.dropna(subset=["age"])
    ya = a["discipline"].values
    labs = np.unique(ya)
    P = np.zeros((len(a), len(labs)))
    from scipy.stats import gaussian_kde
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(a, ya):
        atr, ate = a.iloc[tr], a.iloc[te]
        for g in ("Male", "Female"):
            msk_te = (ate.gender == g).values
            sub = atr[atr.gender == g]
            pri = sub["discipline"].value_counts(normalize=True)
            for j, d in enumerate(labs):
                ages = sub.loc[sub.discipline == d, "age"].values
                if len(ages) < 5:
                    continue
                P[te[msk_te], j] = gaussian_kde(ages)(ate.loc[msk_te, "age"].values) * pri.get(d, 0)
    P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    res["kde_bayes_age_gender_all45"] = {"top1": float(top_k_accuracy_score(ya, P, k=1, labels=labs)),
                                         "top3": float(top_k_accuracy_score(ya, P, k=3, labels=labs)),
                                         "n_classes": len(labs)}
    print(f"  kde_bayes (45 classes)          {res['kde_bayes_age_gender_all45']}")
    wb.finish(run)
    results["S1_sportmatch"] = res


def exp_clustering(w, results):
    run = wb.init_run("K1-discipline-archetypes", "experiment", "sport-experiments", tags=["clustering"])
    prof = discipline_profiles(w)
    Z = StandardScaler().fit_transform(prof[CLUSTER_FEATURES])
    res = {"kmeans": {}, "gmm_bic": {}, "agglomerative_ward": {}}
    for k in range(2, 10):
        km = KMeans(k, n_init=50, random_state=SEED).fit(Z)
        ag = AgglomerativeClustering(k, linkage="ward").fit(Z)
        gm = GaussianMixture(k, covariance_type="diag", n_init=5, random_state=SEED).fit(Z)
        res["kmeans"][k] = {"silhouette": float(silhouette_score(Z, km.labels_)),
                            "davies_bouldin": float(davies_bouldin_score(Z, km.labels_)),
                            "calinski_harabasz": float(calinski_harabasz_score(Z, km.labels_)),
                            "inertia": float(km.inertia_)}
        res["agglomerative_ward"][k] = {"silhouette": float(silhouette_score(Z, ag.labels_)),
                                        "ari_vs_kmeans": float(adjusted_rand_score(km.labels_, ag.labels_))}
        res["gmm_bic"][k] = float(gm.bic(Z))
        wb.log(run, {"k": k, "kmeans_silhouette": res["kmeans"][k]["silhouette"],
                     "ward_silhouette": res["agglomerative_ward"][k]["silhouette"], "gmm_bic": res["gmm_bic"][k]})
        print(f"  k={k} kmeans sil={res['kmeans'][k]['silhouette']:.3f} DB={res['kmeans'][k]['davies_bouldin']:.2f} "
              f"ward sil={res['agglomerative_ward'][k]['silhouette']:.3f} ARI={res['agglomerative_ward'][k]['ari_vs_kmeans']:.2f} "
              f"GMM BIC={res['gmm_bic'][k]:.0f}")
    hd = HDBSCAN(min_cluster_size=3).fit(Z)
    res["hdbscan"] = {"n_clusters": int(hd.labels_.max() + 1), "noise_share": float((hd.labels_ == -1).mean())}
    print(f"  HDBSCAN {res['hdbscan']}")
    # bootstrap stability of k-means for k in 3..6
    rng = np.random.default_rng(SEED)
    stab = {}
    for k in range(3, 7):
        base = KMeans(k, n_init=20, random_state=SEED).fit(Z).labels_
        aris = []
        for _ in range(30):
            idx = rng.choice(len(Z), len(Z), replace=True)
            lab = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(Z[idx]).predict(Z)
            aris.append(adjusted_rand_score(base, lab))
        stab[k] = float(np.mean(aris))
    res["bootstrap_stability_ari"] = stab
    print(f"  bootstrap stability {stab}")
    wb.finish(run)
    results["K1_clustering"] = res


if __name__ == "__main__":
    w = load_warehouse()
    results = {}
    exp_sportmatch(w, results)
    exp_clustering(w, results)
    OUT.write_text(json.dumps(results, indent=2, default=float))
