"""Milestone 2: K-Means Model Selection, Ablation Comparison & Stability Evaluation.

Evaluates unified, type-stratified, and representation ablation experiments across
K = 2..10 using inertia, silhouette score, Davies-Bouldin index, Calinski-Harabasz
score, cluster size balance, and multi-seed Adjusted Rand Index (ARI) stability.
Persists metrics tables and selection visualizations inside ``outputs/``.
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from clustering_pipeline import (
    ClusteringFeaturePipeline,
    ExperimentConfig,
    get_milestone2_experiments,
    train_kmeans_model,
)
from data_utils import compute_file_sha256, ensure_outputs_dir, load_dataset_readonly

sns.set_theme(style="whitegrid", context="notebook")

DEFAULT_K_RANGE = tuple(range(2, 11))
STABILITY_SEEDS = (42, 123, 2026)
SILHOUETTE_SAMPLE_CAP = 3000


def evaluate_single_experiment(
    df_raw: pd.DataFrame,
    config: ExperimentConfig,
    k_values: tuple[int, ...] = DEFAULT_K_RANGE,
    seeds: tuple[int, ...] = STABILITY_SEEDS,
    n_init: int = 20,
    silhouette_sample_cap: int = SILHOUETTE_SAMPLE_CAP,
) -> list[dict]:
    """Evaluate one ExperimentConfig across K values and multiple random seeds."""
    pipeline = ClusteringFeaturePipeline(config)
    X_csr = pipeline.fit_transform(df_raw)
    X_dense = X_csr.toarray()
    n_samples, n_features = X_dense.shape

    use_sample = n_samples > silhouette_sample_cap
    sil_sample_size = silhouette_sample_cap if use_sample else None

    records: list[dict] = []
    base_seed = seeds[0]
    for k in k_values:
        models_by_seed = {
            s: train_kmeans_model(X_csr, n_clusters=k, random_state=s, n_init=n_init)
            for s in seeds
        }
        base_model = models_by_seed[base_seed]
        labels = base_model.labels_

        sil = float(
            silhouette_score(
                X_dense,
                labels,
                sample_size=sil_sample_size,
                random_state=base_seed if use_sample else None,
            )
        )
        db = float(davies_bouldin_score(X_dense, labels))
        ch = float(calinski_harabasz_score(X_dense, labels))

        # Multi-seed stability via pairwise ARI against base seed
        aris = [
            float(adjusted_rand_score(labels, models_by_seed[s].labels_))
            for s in seeds[1:]
        ]
        mean_ari = float(np.mean(aris)) if aris else 1.0
        min_ari = float(np.min(aris)) if aris else 1.0

        counts = np.bincount(labels, minlength=k)
        min_size = int(counts.min())
        max_size = int(counts.max())
        min_pct = round(min_size / n_samples * 100, 2)
        max_pct = round(max_size / n_samples * 100, 2)
        tiny_flag = bool(min_pct < 2.0 or min_size < 50)

        records.append(
            {
                "experiment": config.name,
                "description": config.description,
                "scope": config.scope,
                "n_samples": n_samples,
                "n_features": n_features,
                "k": k,
                "inertia": round(float(base_model.inertia_), 2),
                "silhouette": round(sil, 4),
                "silhouette_sample_size": sil_sample_size or n_samples,
                "davies_bouldin": round(db, 4),
                "calinski_harabasz": round(ch, 2),
                "mean_seed_ari": round(mean_ari, 4),
                "min_seed_ari": round(min_ari, 4),
                "min_cluster_size": min_size,
                "min_cluster_pct": min_pct,
                "max_cluster_size": max_size,
                "max_cluster_pct": max_pct,
                "tiny_cluster_flag": tiny_flag,
                "cluster_sizes": counts.tolist(),
            }
        )
    return records


def plot_unified_and_stratified_selection(metrics_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Generate elbow, silhouette, Davies-Bouldin, Calinski-Harabasz, and stability charts."""
    saved: list[Path] = []

    # 1. Unified Core Ablation Curves (A1, A2, A3, A4)
    unified_core_exps = [
        "A1_unified_genre_only_raw",
        "A2_unified_genre_rating",
        "A3_unified_core",
        "A4_unified_core_country_g20",
    ]
    sub_u = metrics_df[metrics_df["experiment"].isin(unified_core_exps)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metric_specs = [
        ("inertia", "Inertia (Elbow Curve — Lower is Tighter)", axes[0, 0]),
        ("silhouette", "Silhouette Score (Higher is Better)", axes[0, 1]),
        ("davies_bouldin", "Davies-Bouldin Index (Lower is Better)", axes[1, 0]),
        ("mean_seed_ari", "Multi-Seed Stability (Mean ARI across 3 Seeds)", axes[1, 1]),
    ]
    for col, title, ax in metric_specs:
        for exp_name in unified_core_exps:
            edf = sub_u[sub_u["experiment"] == exp_name]
            ax.plot(edf["k"], edf[col], marker="o", linewidth=2, label=exp_name)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Number of Clusters (K)")
        ax.set_xticks(list(DEFAULT_K_RANGE))
        ax.legend(fontsize=8.5)

    fig.suptitle("Unified Clustering Experiments (A1–A4): K = 2 to 10 Model Selection", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    p1 = out_dir / "unified_elbow_and_metrics.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Type-Stratified Experiments (Movie vs TV Show)
    strat_exps = [
        "B1_movie_stratified_core",
        "B1b_movie_stratified_raw_genre",
        "B1c_movie_stratified_core_country_g20",
        "B2_tv_stratified_core",
        "B2b_tv_stratified_raw_genre",
        "B2c_tv_stratified_core_country_g20",
    ]
    sub_s = metrics_df[metrics_df["experiment"].isin(strat_exps)]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for col, title, ax in [
        ("inertia", "Inertia (Elbow Curve by Type)", axes[0, 0]),
        ("silhouette", "Silhouette Score (Higher is Better)", axes[0, 1]),
        ("davies_bouldin", "Davies-Bouldin Index (Lower is Better)", axes[1, 0]),
        ("mean_seed_ari", "Multi-Seed Stability (Mean ARI)", axes[1, 1]),
    ]:
        for exp_name in strat_exps:
            edf = sub_s[sub_s["experiment"] == exp_name]
            ls = "-" if "movie" in exp_name else "--"
            ax.plot(edf["k"], edf[col], marker="o", linestyle=ls, linewidth=1.8, label=exp_name)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Number of Clusters (K)")
        ax.set_xticks(list(DEFAULT_K_RANGE))
        ax.legend(fontsize=8)

    fig.suptitle("Type-Stratified Clustering (Movies vs. TV Shows): K = 2 to 10", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    p2 = out_dir / "stratified_elbow_and_metrics.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Feature Representation Ablation Comparison (C1..C5 + A1, A3, A4)
    rep_exps = [
        "A1_unified_genre_only_raw",
        "C1_unified_genre_only_l2",
        "A3_unified_core",
        "C2_unified_core_l2_genre",
        "C3_unified_core_rating_raw14",
        "C4_unified_core_year_standard",
        "A4_unified_core_country_g20",
        "C5_unified_core_country_g50",
    ]
    sub_r = metrics_df[metrics_df["experiment"].isin(rep_exps)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for exp_name in rep_exps:
        edf = sub_r[sub_r["experiment"] == exp_name]
        axes[0].plot(edf["k"], edf["silhouette"], marker="o", linewidth=1.8, label=exp_name)
        axes[1].plot(edf["k"], edf["calinski_harabasz"], marker="s", linewidth=1.8, label=exp_name)
    axes[0].set_title("Silhouette Score Across Feature Representations", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].set_xticks(list(DEFAULT_K_RANGE))
    axes[1].set_title("Calinski-Harabasz Score Across Feature Representations", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Calinski-Harabasz Score")
    axes[1].set_xticks(list(DEFAULT_K_RANGE))
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    fig.suptitle("Feature Representation & Ablation Comparison (Unified Scope)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    p3 = out_dir / "representation_ablation_comparison.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    return saved


def main() -> dict:
    """Run all Milestone 2 clustering experiments across K = 2..10 and save results."""
    out_dir = ensure_outputs_dir()
    df_raw, dataset_path, sha_before = load_dataset_readonly()
    experiments = get_milestone2_experiments()

    all_records: list[dict] = []
    for cfg in experiments:
        print(f"Evaluating {cfg.name} (scope={cfg.scope})...")
        recs = evaluate_single_experiment(df_raw, cfg)
        all_records.extend(recs)

    metrics_df = pd.DataFrame(all_records)
    csv_path = out_dir / "clustering_experiment_metrics.csv"
    metrics_df.to_csv(csv_path, index=False)

    plots = plot_unified_and_stratified_selection(metrics_df, out_dir)
    sha_after = compute_file_sha256(dataset_path)

    payload = {
        "k_range": list(DEFAULT_K_RANGE),
        "stability_seeds": list(STABILITY_SEEDS),
        "silhouette_sample_cap": SILHOUETTE_SAMPLE_CAP,
        "dataset_sha256": sha_before,
        "dataset_integrity_verified": sha_before == sha_after,
        "generated_plots": [str(p) for p in plots],
        "experiments_count": len(experiments),
        "records": all_records,
    }
    json_path = out_dir / "clustering_experiment_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = main()
    print(f"Evaluated {summary['experiments_count']} experiments ({len(summary['records'])} runs).")
    print(f"SHA256 verified={summary['dataset_integrity_verified']}")
