"""
Member 1: Dimensionality Reduction (PCA) + Clustering (KMeans, DBSCAN)
Module 1 & Module 2 of the syllabus.

Input:  data/cleaned_traffic.csv   (produced by 00_phase0_cleaning.py)
Output: outputs/plots/m1_pca_variance.png
        outputs/plots/m2_kmeans_selection.png
        outputs/plots/m2_dbscan_kdistance.png
        outputs/plots/m2_dbscan_anomalies.png
        outputs/models/traffic_regimes.csv  (optional handoff; not required
                                              by any other member's script)

This script has NO dependency on Member 2 or Member 3's code.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

CLEAN_PATH = "data/cleaned_traffic.csv"
PLOTS_DIR = "outputs/plots"
MODELS_DIR = "outputs/models"

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 300


# ---------------------------------------------------------------------------
# Module 1: PCA
# ---------------------------------------------------------------------------

def run_pca(df: pd.DataFrame):
    numeric_cols = ["temp_c", "rain_1h", "snow_1h", "clouds_all",
                     "hour", "day_of_week", "month", "is_weekend", "is_holiday"]
    categorical_cols = ["weather_main", "weather_description"]

    X_numeric = df[numeric_cols]
    X_categorical = pd.get_dummies(df[categorical_cols], drop_first=True)
    X = pd.concat([X_numeric, X_categorical], axis=1)

    X_scaled = StandardScaler().fit_transform(X)

    pca_full = PCA().fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_components_95 = np.argmax(cum_var >= 0.95) + 1

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(cum_var) + 1), cum_var, marker="o", markersize=3)
    plt.axhline(0.95, color="red", linestyle="--", label="95% variance threshold")
    plt.axvline(n_components_95, color="green", linestyle="--",
                label=f"{n_components_95} components")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA: Cumulative Explained Variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/m1_pca_variance.png")
    plt.close()

    print(f"[PCA] {X.shape[1]} input features -> {n_components_95} components "
          f"explain 95% of variance")
    print(f"[PCA] Saved -> {PLOTS_DIR}/m1_pca_variance.png")

    pca_95 = PCA(n_components=0.95)
    X_pca = pca_95.fit_transform(X_scaled)
    return X_pca


# ---------------------------------------------------------------------------
# Module 2a: KMeans — traffic regime segmentation
# ---------------------------------------------------------------------------

def run_kmeans(df: pd.DataFrame):
    features = ["traffic_volume", "hour", "temp_c", "clouds_all"]
    X = StandardScaler().fit_transform(df[features])

    k_range = range(2, 7)
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Elbow Method")

    axes[1].plot(list(k_range), silhouettes, marker="o", color="orange")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Analysis")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/m2_kmeans_selection.png")
    plt.close()

    print("[KMeans] Silhouette scores by k:")
    for k, s in zip(k_range, silhouettes):
        print(f"         k={k}: silhouette = {s:.4f}")
    silhouette_best_k = list(k_range)[int(np.argmax(silhouettes))]
    print(f"[KMeans] Silhouette-optimal k: {silhouette_best_k}")

    best_k = 3
    print(f"[KMeans] Using k={best_k} for interpretability "
          f"(silhouette {silhouettes[list(k_range).index(best_k)]:.4f}, "
          f"within {abs(silhouettes[list(k_range).index(best_k)] - max(silhouettes)):.4f} "
          f"of the silhouette-optimal k={silhouette_best_k})")
    print(f"[KMeans] Saved -> {PLOTS_DIR}/m2_kmeans_selection.png")

    km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    labels = km_final.fit_predict(X)

    df_temp = df[features].copy()
    df_temp["cluster"] = labels
    cluster_profile = df_temp.groupby("cluster")[features].mean()
    cluster_sizes = df_temp["cluster"].value_counts()
    print("[KMeans] Full per-cluster feature profile:")
    for idx in cluster_profile.index:
        row = cluster_profile.loc[idx]
        print(f"         cluster {idx} (n={cluster_sizes[idx]}): "
              f"volume={row['traffic_volume']:.0f}, hour={row['hour']:.1f}, "
              f"temp_c={row['temp_c']:.1f}, clouds_all={row['clouds_all']:.1f}")

    cluster_means = cluster_profile["traffic_volume"].sort_values()
    night_idx = int(cluster_profile["hour"].sub(3).abs().idxmin())
    cluster_index_list = [int(idx) for idx in cluster_profile.index]
    day_clusters = [idx for idx in cluster_index_list if idx != night_idx]
    regime_names = {night_idx: "Off-Peak Night"}
    if len(day_clusters) == 2:
        c_a, c_b = day_clusters
        if cluster_profile.loc[c_a, "clouds_all"] < cluster_profile.loc[c_b, "clouds_all"]:
            regime_names[c_a] = "Daytime — Clear Skies"
            regime_names[c_b] = "Daytime — Overcast"
        else:
            regime_names[c_b] = "Daytime — Clear Skies"
            regime_names[c_a] = "Daytime — Overcast"
    else:
        for idx in day_clusters:
            regime_names[idx] = "Daytime"

    print("[KMeans] Regime mapping (labeled by actual distinguishing feature, "
          "not volume alone):")
    for idx in cluster_profile.index:
        print(f"cluster {idx} ({regime_names[idx]}): "
              f"volume={cluster_profile.loc[idx, 'traffic_volume']:.0f}, "
              f"hour={cluster_profile.loc[idx, 'hour']:.1f}, "
              f"clouds_all={cluster_profile.loc[idx, 'clouds_all']:.1f}")

    return labels, [regime_names.get(l, "Mid") for l in labels]

# ---------------------------------------------------------------------------
# Module 2b: DBSCAN — weather-induced congestion anomalies
# ---------------------------------------------------------------------------

def run_dbscan(df: pd.DataFrame):
    features = ["traffic_volume", "rain_1h", "snow_1h", "temp_c"]
    X = StandardScaler().fit_transform(df[features])

    # Choose eps via k-distance plot (k = min_samples) rather than guessing.
    min_samples = 5
    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(X)
    distances, _ = neighbors.kneighbors(X)
    k_distances = np.sort(distances[:, -1])

    plt.figure(figsize=(8, 5))
    plt.plot(k_distances)
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"Distance to {min_samples}th nearest neighbor")
    plt.title("DBSCAN eps Selection (k-distance plot)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/m2_dbscan_kdistance.png")
    plt.close()

    print(f"[DBSCAN] k-distance plot saved -> {PLOTS_DIR}/m2_dbscan_kdistance.png")
    print(f"[DBSCAN] Scanning eps candidates (min_samples = {min_samples}):")
    candidate_percentiles = [80, 85, 90, 92, 94, 96, 98]
    candidates = []
    for pct in candidate_percentiles:
        eps_candidate = np.percentile(k_distances, pct)
        labels_trial = DBSCAN(eps=eps_candidate, min_samples=min_samples).fit_predict(X)
        n_anom = int((labels_trial == -1).sum())
        n_clust = len(set(labels_trial)) - (1 if -1 in labels_trial else 0)
        pct_anom = n_anom / len(labels_trial) * 100
        print(f"         eps={eps_candidate:.3f} (p{pct}): "
              f"{n_clust} clusters, {n_anom} anomalies ({pct_anom:.2f}%)")
        candidates.append((eps_candidate, n_clust, pct_anom))


    valid = [c for c in candidates if 2 <= c[1] <= 20 and 1.0 <= c[2] <= 10.0]
    if valid:
        eps = max(valid, key=lambda c: c[0])[0]
    else:
        eps = candidates[-1][0]
    print(f"[DBSCAN] Selected eps = {eps:.3f}")





    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)

    n_anomalies = int((labels == -1).sum())
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"[DBSCAN] Found {n_clusters} dense clusters and {n_anomalies} "
          f"anomalies ({n_anomalies / len(labels) * 100:.2f}% of data)")

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(df["rain_1h"], df["traffic_volume"],
                           c=(labels == -1), cmap="coolwarm", s=8, alpha=0.6)
    plt.xlabel("Rain (mm/h)")
    plt.ylabel("Traffic Volume")
    plt.title(f"DBSCAN Anomalies: Weather-Induced Congestion "
              f"({n_anomalies} points flagged)")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/m2_dbscan_anomalies.png")
    plt.close()
    print(f"[DBSCAN] Saved -> {PLOTS_DIR}/m2_dbscan_anomalies.png")

    # Case-study summary: what do the flagged anomalies actually look like?
    anomaly_df = df.loc[labels == -1, features]
    if len(anomaly_df) > 0:
        print("[DBSCAN] Anomaly case-study summary (mean values):")
        print(anomaly_df.mean().to_string())

    return labels


# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("MEMBER 1: Dimensionality Reduction + Clustering")
    print("=" * 60)

    df = pd.read_csv(CLEAN_PATH)
    print(f"[load] {df.shape[0]} rows from {CLEAN_PATH}\n")

    print("--- Module 1: PCA ---")
    run_pca(df)

    print("\n--- Module 2a: KMeans ---")
    kmeans_labels, regime_names = run_kmeans(df)

    print("\n--- Module 2b: DBSCAN ---")
    dbscan_labels = run_dbscan(df)

    # Optional handoff file — not required by any other member's script,
    # but available if Member 3 wants cluster/regime as an extra MLP feature.
    out = df[["date_time", "traffic_volume"]].copy()
    out["kmeans_regime"] = regime_names
    out["dbscan_anomaly"] = (dbscan_labels == -1)
    out.to_csv(f"{MODELS_DIR}/traffic_regimes.csv", index=False)
    print(f"\n[done] Optional handoff file -> {MODELS_DIR}/traffic_regimes.csv")


if __name__ == "__main__":
    main()
