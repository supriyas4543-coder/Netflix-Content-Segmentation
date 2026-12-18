"""Milestone 2: Cluster Profiling, Representative Titles & 2D Visualizations.

Trains and persists the selected final K-Means models (unified, movie-stratified,
tv-show-stratified, and country-ablation comparison), computes exact full-dataset
evaluation metrics, generates detailed post-hoc cluster profiles (using title and
country strictly for interpretation when excluded from inputs), and produces
cluster size, composition, profile, and visualization-only 2D projection charts.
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
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from clustering_pipeline import (
    MODELS_DIR,
    ClusteringFeaturePipeline,
    ExperimentConfig,
    filter_scope_dataframe,
    get_milestone2_experiments,
    save_clustering_artifact,
    train_kmeans_model,
)
from data_utils import compute_file_sha256, ensure_outputs_dir, load_dataset_readonly
from eda import parse_duration_columns

sns.set_theme(style="whitegrid", context="notebook")

SELECTED_MODEL_SPECS = [
    {
        "artifact_name": "unified_core_l2_k7",
        "experiment_name": "C2_unified_core_l2_genre",
        "k": 7,
        "role": "Primary Unified Model",
    },
    {
        "artifact_name": "movie_stratified_k7",
        "experiment_name": "B1_movie_stratified_core",
        "k": 7,
        "role": "Primary Movie-Stratified Model",
    },
    {
        "artifact_name": "tv_stratified_k5",
        "experiment_name": "B2_tv_stratified_core",
        "k": 5,
        "role": "Primary TV Show-Stratified Model",
    },
    {
        "artifact_name": "unified_core_country_k6",
        "experiment_name": "A4_unified_core_country_g20",
        "k": 6,
        "role": "Ablation Comparison Model (Unified + Country)",
    },
]


def _top_items_pct(series: pd.Series, top_n: int) -> list[dict]:
    vc = series.value_counts().head(top_n)
    total = len(series)
    return [
        {"name": str(idx), "count": int(cnt), "pct": round(cnt / total * 100, 2)}
        for idx, cnt in vc.items()
    ]


def build_cluster_profiles(
    scoped_df: pd.DataFrame,
    X_csr,
    model,
    artifact_name: str,
) -> list[dict]:
    """Build detailed post-hoc cluster profiles and representative centroid-nearest titles."""
    parsed = parse_duration_columns(scoped_df).copy()
    parsed["cluster"] = model.labels_
    n_total = len(parsed)

    # Squared Euclidean distances to assigned centroids for representative title selection
    X_dense = X_csr.toarray()
    centroids = model.cluster_centers_
    dists = np.linalg.norm(X_dense - centroids[model.labels_], axis=1)
    parsed["_dist_to_centroid"] = dists

    profiles: list[dict] = []
    for cid in range(model.n_clusters):
        cdf = parsed[parsed["cluster"] == cid]
        c_size = len(cdf)

        # Genres exploded
        c_genres = cdf["listed_in"].str.split(",").explode().str.strip()
        genre_vc = c_genres.value_counts().head(5)
        top_genres = [
            {"genre": str(g), "count": int(cnt), "pct_of_cluster": round(cnt / c_size * 100, 2)}
            for g, cnt in genre_vc.items()
        ]

        # Type composition
        type_comp = {
            k: {"count": int(v), "pct": round(v / c_size * 100, 2)}
            for k, v in cdf["type"].value_counts().items()
        }

        # Movie duration & TV season stats (applicable subsets)
        m_sub = cdf["movie_duration_min"].dropna()
        t_sub = cdf["tv_seasons"].dropna()
        movie_dur_stats = (
            {
                "count": int(len(m_sub)),
                "mean": round(float(m_sub.mean()), 1),
                "median": round(float(m_sub.median()), 1),
                "q25": round(float(m_sub.quantile(0.25)), 1),
                "q75": round(float(m_sub.quantile(0.75)), 1),
            }
            if len(m_sub) > 0
            else None
        )
        tv_season_stats = (
            {
                "count": int(len(t_sub)),
                "mean": round(float(t_sub.mean()), 2),
                "median": round(float(t_sub.median()), 1),
                "max": int(t_sub.max()),
                "one_season_pct": round(float((t_sub == 1).mean() * 100), 1),
            }
            if len(t_sub) > 0
            else None
        )

        # Representative titles closest to cluster centroid (post-hoc readability only)
        reps = (
            cdf.sort_values("_dist_to_centroid")
            .drop_duplicates(subset=["title"])
            .head(5)
        )
        rep_titles = [
            {
                "show_id": row["show_id"],
                "title": row["title"],
                "type": row["type"],
                "release_year": int(row["release_year"]),
                "rating": row["rating"],
                "duration": row["duration"],
                "listed_in": row["listed_in"],
                "country": row["country"],
            }
            for _, row in reps.iterrows()
        ]

        profiles.append(
            {
                "model": artifact_name,
                "cluster_id": int(cid),
                "size": int(c_size),
                "pct_of_scope": round(c_size / n_total * 100, 2),
                "type_composition": type_comp,
                "top_genres": top_genres,
                "top_ratings": _top_items_pct(cdf["rating"], top_n=4),
                "top_countries": _top_items_pct(cdf["country"], top_n=5),
                "release_year_stats": {
                    "mean": round(float(cdf["release_year"].mean()), 1),
                    "median": int(cdf["release_year"].median()),
                    "min": int(cdf["release_year"].min()),
                    "max": int(cdf["release_year"].max()),
                    "q25": int(cdf["release_year"].quantile(0.25)),
                    "q75": int(cdf["release_year"].quantile(0.75)),
                },
                "movie_duration_min_stats": movie_dur_stats,
                "tv_seasons_stats": tv_season_stats,
                "representative_titles": rep_titles,
            }
        )
    return profiles


def generate_cluster_visualizations(
    results_map: dict[str, dict],
    out_dir: Path,
) -> list[Path]:
    """Generate cluster sizes, composition, profile heatmaps, and 2D SVD projections."""
    saved: list[Path] = []
    primary_keys = ["unified_core_l2_k7", "movie_stratified_k7", "tv_stratified_k5"]

    # 1. Cluster size distributions
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    titles = {
        "unified_core_l2_k7": "Unified Core (L2 Genre, K=7)\nN = 8,790",
        "movie_stratified_k7": "Movie-Stratified Core (K=7)\nN = 6,126",
        "tv_stratified_k5": "TV Show-Stratified Core (K=5)\nN = 2,664",
    }
    colors = ["#E50914", "#221F1F", "#564D4D"]
    for ax, key, col in zip(axes, primary_keys, colors):
        profs = results_map[key]["profiles"]
        cids = [f"C{p['cluster_id']}" for p in profs]
        sizes = [p["size"] for p in profs]
        pcts = [p["pct_of_scope"] for p in profs]
        bars = ax.bar(cids, sizes, color=col, alpha=0.88, edgecolor="black")
        for bar, sz, pct in zip(bars, sizes, pcts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                sz + max(sizes) * 0.02,
                f"{sz:,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_title(titles[key], fontsize=11, fontweight="bold")
        ax.set_ylabel("Title Count")
        ax.set_ylim(0, max(sizes) * 1.18)
    fig.suptitle("Selected Model Cluster-Size Distributions", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    p1 = out_dir / "cluster_size_distributions.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Unified composition (Movie vs TV Show + Top Rating breakdown)
    u_df = results_map["unified_core_l2_k7"]["assignments_df"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    ct_type = pd.crosstab(u_df["cluster"], u_df["type"], normalize="index") * 100
    ct_type.index = [f"C{i}" for i in ct_type.index]
    ct_type.plot(kind="bar", stacked=True, ax=axes[0], color={"Movie": "#E50914", "TV Show": "#221F1F"}, alpha=0.9)
    axes[0].set_title("Unified K=7: Content Type Composition (%)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Share of Cluster (%)")
    axes[0].tick_params(axis="x", rotation=0)

    top_ratings = u_df["rating"].value_counts().head(6).index.tolist()
    r_col = u_df["rating"].where(u_df["rating"].isin(top_ratings), other="Other")
    ct_rat = pd.crosstab(u_df["cluster"], r_col, normalize="index") * 100
    ct_rat.index = [f"C{i}" for i in ct_rat.index]
    ct_rat.plot(kind="bar", stacked=True, ax=axes[1], colormap="tab10", alpha=0.9)
    axes[1].set_title("Unified K=7: Audience Rating Composition (%)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Share of Cluster (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Rating", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    fig.tight_layout()
    p2 = out_dir / "unified_cluster_composition.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Cluster Profile Heatmaps (Top genre prevalence % per cluster for Movie K=7 and TV K=5)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, key, title in [
        (axes[0], "movie_stratified_k7", "Movie-Stratified K=7: Top Genre Prevalence (%)"),
        (axes[1], "tv_stratified_k5", "TV Show-Stratified K=5: Top Genre Prevalence (%)"),
    ]:
        adf = results_map[key]["assignments_df"]
        exp = adf[["cluster", "listed_in"]].copy()
        exp["genre"] = exp["listed_in"].str.split(",")
        exp = exp.explode("genre")
        exp["genre"] = exp["genre"].str.strip()
        top_g = exp["genre"].value_counts().head(12).index.tolist()
        exp = exp[exp["genre"].isin(top_g)]
        counts = pd.crosstab(exp["genre"], exp["cluster"])
        c_sizes = adf["cluster"].value_counts()
        pct_mat = counts.div(c_sizes, axis=1) * 100
        pct_mat.columns = [f"C{c}" for c in pct_mat.columns]
        sns.heatmap(pct_mat, annot=True, fmt=".0f", cmap="Reds", ax=ax, cbar_kws={"label": "% of Cluster"})
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Genre")
    fig.tight_layout()
    p3 = out_dir / "cluster_profiles_heatmap.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Visualization-Only 2D TruncatedSVD Projection (explicitly separated from training features)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    for ax, key, title in [
        (axes[0], "unified_core_l2_k7", "Unified Core (K=7)"),
        (axes[1], "movie_stratified_k7", "Movie-Stratified (K=7)"),
        (axes[2], "tv_stratified_k5", "TV Show-Stratified (K=5)"),
    ]:
        X_csr = results_map[key]["X_csr"]
        labels = results_map[key]["model"].labels_
        svd = TruncatedSVD(n_components=2, random_state=42)
        coords = svd.fit_transform(X_csr)
        var_exp = svd.explained_variance_ratio_.sum() * 100
        scatter = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=labels,
            cmap="tab10",
            s=8,
            alpha=0.55,
            edgecolors="none",
        )
        ax.set_title(f"{title}\n2D SVD Var Explained: {var_exp:.1f}%", fontsize=11, fontweight="bold")
        ax.set_xlabel("SVD Component 1")
        ax.set_ylabel("SVD Component 2")
        handles, _ = scatter.legend_elements()
        ax.legend(handles, [f"C{i}" for i in range(len(handles))], title="Cluster", fontsize=7.5, markerscale=1.8)

    fig.suptitle(
        "Visualization-Only 2D TruncatedSVD Projections (Models Trained in Full Feature Space)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    p4 = out_dir / "cluster_pca_svd_projection.png"
    fig.savefig(p4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved


def main() -> dict:
    """Fit selected final models, persist artifacts, profile clusters, and plot outputs."""
    out_dir = ensure_outputs_dir()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_raw, dataset_path, sha_before = load_dataset_readonly()
    exp_map = {cfg.name: cfg for cfg in get_milestone2_experiments()}

    results_map: dict[str, dict] = {}
    summary_payload: dict = {
        "dataset_sha256": sha_before,
        "selected_models": {},
    }

    for spec in SELECTED_MODEL_SPECS:
        cfg: ExperimentConfig = exp_map[spec["experiment_name"]]
        k = spec["k"]
        art_name = spec["artifact_name"]
        scoped_df = filter_scope_dataframe(df_raw, cfg.scope)

        pipeline = ClusteringFeaturePipeline(cfg)
        X_csr = pipeline.fit_transform(df_raw)
        X_dense = X_csr.toarray()

        model = train_kmeans_model(X_csr, n_clusters=k, random_state=42, n_init=20)
        model_s123 = train_kmeans_model(X_csr, n_clusters=k, random_state=123, n_init=20)
        model_s2026 = train_kmeans_model(X_csr, n_clusters=k, random_state=2026, n_init=20)

        # Full-dataset exact evaluation metrics (no sampling)
        full_sil = float(silhouette_score(X_dense, model.labels_))
        db = float(davies_bouldin_score(X_dense, model.labels_))
        ch = float(calinski_harabasz_score(X_dense, model.labels_))
        ari_123 = float(adjusted_rand_score(model.labels_, model_s123.labels_))
        ari_2026 = float(adjusted_rand_score(model.labels_, model_s2026.labels_))

        profiles = build_cluster_profiles(scoped_df, X_csr, model, art_name)

        assignments_df = scoped_df[["show_id", "type", "title", "country", "release_year", "rating", "duration", "listed_in"]].copy()
        assignments_df["cluster"] = model.labels_
        assign_path = out_dir / f"cluster_assignments_{art_name}.csv"
        assignments_df.to_csv(assign_path, index=False)

        model_meta = {
            "artifact_name": art_name,
            "experiment_name": cfg.name,
            "role": spec["role"],
            "scope": cfg.scope,
            "k": k,
            "n_samples": int(X_csr.shape[0]),
            "n_features": int(X_csr.shape[1]),
            "feature_names": pipeline.feature_names_,
            "block_slices": pipeline.block_slices_,
            "inertia": round(float(model.inertia_), 2),
            "full_dataset_silhouette": round(full_sil, 4),
            "davies_bouldin": round(db, 4),
            "calinski_harabasz": round(ch, 2),
            "seed_ari_42_vs_123": round(ari_123, 4),
            "seed_ari_42_vs_2026": round(ari_2026, 4),
            "dataset_sha256": sha_before,
        }
        model_path = save_clustering_artifact(art_name, pipeline, model, model_meta)

        results_map[art_name] = {
            "X_csr": X_csr,
            "model": model,
            "assignments_df": assignments_df,
            "profiles": profiles,
            "metadata": model_meta,
            "model_path": str(model_path),
            "assignments_path": str(assign_path),
        }
        summary_payload["selected_models"][art_name] = {
            "metadata": model_meta,
            "model_path": str(model_path),
            "assignments_path": str(assign_path),
            "profiles": profiles,
        }

    plots = generate_cluster_visualizations(results_map, out_dir)
    sha_after = compute_file_sha256(dataset_path)
    summary_payload["generated_plots"] = [str(p) for p in plots]
    summary_payload["dataset_integrity_verified"] = sha_before == sha_after

    profiles_path = out_dir / "cluster_profiles_summary.json"
    profiles_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload


if __name__ == "__main__":
    res = main()
    print(f"Cluster profiling complete. Models saved: {list(res['selected_models'].keys())}")
    print(f"SHA256 verified={res['dataset_integrity_verified']}")
    for k_name, info in res["selected_models"].items():
        m = info["metadata"]
        print(
            f"  {k_name:28s} K={m['k']} n={m['n_samples']} d={m['n_features']} "
            f"sil_full={m['full_dataset_silhouette']} db={m['davies_bouldin']} "
            f"ch={m['calinski_harabasz']} ari_min={min(m['seed_ari_42_vs_123'], m['seed_ari_42_vs_2026'])}"
        )
