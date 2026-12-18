"""Milestone 1: Feature Selection & Clustering Preparation Analysis for Task 4.

Evaluates candidate clustering features (type, listed_in, country, rating,
release_year, duration), separately investigates director, verifies strict
exclusion of show_id, title, and date_added from primary features, quantifies
encoding/scaling/sparsity/dimensionality tradeoffs without training K-Means,
and saves ``outputs/feature_selection_summary.png`` and
``outputs/feature_selection_summary.json``.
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
from scipy import sparse
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, RobustScaler, StandardScaler

from data_utils import (
    CANDIDATE_CLUSTERING_FEATURES,
    EXCLUDED_HIGH_CARDINALITY_COLS,
    EXCLUDED_IDENTIFIER_AND_LEAKAGE_COLS,
    EXCLUDED_TEMPORAL_METADATA_COLS,
    compute_file_sha256,
    ensure_outputs_dir,
    load_dataset_readonly,
)
from eda import parse_duration_columns

sns.set_theme(style="whitegrid", context="notebook")

RECOMMENDED_PRIMARY_FEATURES = (
    "type",
    "listed_in",
    "rating",
    "release_year",
    "movie_duration_min",
    "tv_seasons",
)
CONDITIONAL_ABLATION_FEATURES = ("country",)


def validate_feature_policy(selected_features: list[str] | tuple[str, ...]) -> dict:
    """Validate that no excluded identifier, title, temporal, or director field enters primary features."""
    forbidden = set(
        EXCLUDED_IDENTIFIER_AND_LEAKAGE_COLS
        + EXCLUDED_TEMPORAL_METADATA_COLS
        + EXCLUDED_HIGH_CARDINALITY_COLS
    )
    overlap = sorted(forbidden.intersection(selected_features))
    if overlap:
        raise ValueError(f"Forbidden features found in primary feature set: {overlap}")
    return {
        "valid": True,
        "selected_features": list(selected_features),
        "excluded_verified": sorted(forbidden),
        "overlap": overlap,
    }


def analyze_director_feature(df: pd.DataFrame) -> dict:
    """Investigate director cardinality, singleton rate, and structural missingness."""
    is_not_given = df["director"] == "Not Given"
    known_directors = df.loc[~is_not_given, "director"]
    vc = known_directors.value_counts()

    movie_ng = float((df.loc[df["type"] == "Movie", "director"] == "Not Given").mean() * 100)
    tv_ng = float((df.loc[df["type"] == "TV Show", "director"] == "Not Given").mean() * 100)

    return {
        "total_rows": int(len(df)),
        "not_given_count": int(is_not_given.sum()),
        "not_given_pct": round(float(is_not_given.mean() * 100), 2),
        "movie_not_given_pct": round(movie_ng, 2),
        "tv_show_not_given_pct": round(tv_ng, 2),
        "unique_total_values": int(df["director"].nunique()),
        "unique_known_directors": int(len(vc)),
        "singleton_directors": int((vc == 1).sum()),
        "singleton_pct_of_known": round(float((vc == 1).sum() / len(vc) * 100), 2),
        "directors_ge_5_titles": int((vc >= 5).sum()),
        "top_5_known_directors": {k: int(v) for k, v in vc.head(5).items()},
        "decision": "EXCLUDE",
        "rationale": (
            "Structural missingness (90.65% Not Given in TV Shows vs 2.82% in Movies) "
            "plus extreme cardinality (4,527 unique known directors, 80.83% singletons) "
            "would explode Euclidean space and act as a noisy proxy for content type."
        ),
    }


def analyze_genre_type_coupling(df: pd.DataFrame) -> dict:
    """Measure how many individual genres are exclusive to Movies or TV Shows."""
    exploded = df[["type", "listed_in"]].copy()
    exploded["genre"] = exploded["listed_in"].str.split(",")
    exploded = exploded.explode("genre")
    exploded["genre"] = exploded["genre"].str.strip()

    ct = pd.crosstab(exploded["genre"], exploded["type"])
    movie_only = sorted(ct[(ct["Movie"] > 0) & (ct["TV Show"] == 0)].index.tolist())
    tv_only = sorted(ct[(ct["TV Show"] > 0) & (ct["Movie"] == 0)].index.tolist())
    shared = sorted(ct[(ct["Movie"] > 0) & (ct["TV Show"] > 0)].index.tolist())

    vc = exploded["genre"].value_counts()
    return {
        "total_unique_genres": int(len(vc)),
        "movie_only_genres_count": len(movie_only),
        "tv_only_genres_count": len(tv_only),
        "shared_genres_count": len(shared),
        "shared_genres": shared,
        "rare_genres_lt_50": {k: int(v) for k, v in vc[vc < 50].items()},
        "avg_genres_per_title": round(float(len(exploded) / len(df)), 3),
    }


def group_rare_categories(series: pd.Series, min_freq: int, preserve_tokens: tuple[str, ...] = ("Not Given",)) -> pd.Series:
    """Group categories below ``min_freq`` into ``Other`` while preserving explicit missing tokens."""
    vc = series.value_counts()
    keep = set(vc[vc >= min_freq].index.tolist()) | set(preserve_tokens)
    return series.where(series.isin(keep), other="Other")


def compute_within_type_standardized_durations(parsed_df: pd.DataFrame) -> pd.DataFrame:
    """Encode movie minutes and TV seasons as within-type z-scores (0.0 when inapplicable)."""
    out = pd.DataFrame(index=parsed_df.index)
    is_movie = parsed_df["type"] == "Movie"
    is_tv = parsed_df["type"] == "TV Show"

    m_vals = parsed_df.loc[is_movie, "movie_duration_min"]
    m_z = (m_vals - m_vals.mean()) / m_vals.std(ddof=0)
    out["movie_duration_min_z"] = 0.0
    out.loc[is_movie, "movie_duration_min_z"] = m_z

    t_vals = parsed_df.loc[is_tv, "tv_seasons"]
    t_z = (t_vals - t_vals.mean()) / t_vals.std(ddof=0)
    out["tv_seasons_z"] = 0.0
    out.loc[is_tv, "tv_seasons_z"] = t_z
    return out


def evaluate_clustering_representations(df: pd.DataFrame) -> dict:
    """Compare feature matrices, dimensionality, sparsity, scaling, and block variance shares."""
    parsed = parse_duration_columns(df)

    # 1. Continuous block: release_year + type-disjoint duration
    year_std = StandardScaler().fit_transform(parsed[["release_year"]])
    year_rob = RobustScaler().fit_transform(parsed[["release_year"]])
    dur_z = compute_within_type_standardized_durations(parsed).to_numpy()
    cont_block = np.hstack([year_std, dur_z])  # shape (N, 3)

    # 2. Type binary indicator
    type_ohe = OneHotEncoder(drop="if_binary", sparse_output=False).fit_transform(parsed[["type"]])

    # 3. Genre multi-label binarization (all 42 vs >=50 grouped)
    genre_lists = parsed["listed_in"].str.split(",").apply(lambda xs: [x.strip() for x in xs])
    mlb_full = MultiLabelBinarizer(sparse_output=True)
    genre_sparse_full = mlb_full.fit_transform(genre_lists)
    genre_dense_full = genre_sparse_full.toarray().astype(float)

    # 4. Rating OHE (full 14 vs rare < 20 grouped)
    rating_ohe_full = OneHotEncoder(sparse_output=False).fit_transform(parsed[["rating"]])
    rating_grouped = group_rare_categories(parsed["rating"], min_freq=20, preserve_tokens=())
    rating_ohe_grouped = OneHotEncoder(sparse_output=False).fit_transform(rating_grouped.to_frame())

    # 5. Country OHE (full 86 vs rare < 20 grouped vs rare < 50 grouped)
    country_ohe_full = OneHotEncoder(sparse_output=False).fit_transform(parsed[["country"]])
    country_g20 = group_rare_categories(parsed["country"], min_freq=20)
    country_ohe_g20 = OneHotEncoder(sparse_output=False).fit_transform(country_g20.to_frame())
    country_g50 = group_rare_categories(parsed["country"], min_freq=50)
    country_ohe_g50 = OneHotEncoder(sparse_output=False).fit_transform(country_g50.to_frame())

    # 6. Director OHE (to demonstrate why it's catastrophic)
    director_ohe = OneHotEncoder(sparse_output=True).fit_transform(parsed[["director"]])

    # Compute block variance (trace of covariance = sum of column variances)
    def block_var(arr: np.ndarray) -> float:
        return float(np.var(arr, axis=0).sum())

    # Scenario A: Core Baseline (type + genre_42 + rating_14 + year_std + dur_z), unscaled binaries
    blocks_core = {
        "continuous_year_dur (3d)": block_var(cont_block),
        "type_binary (1d)": block_var(type_ohe),
        "genre_multihot (42d)": block_var(genre_dense_full),
        "rating_ohe (14d)": block_var(rating_ohe_full),
    }
    total_core_var = sum(blocks_core.values())
    core_shares = {k: round(v / total_core_var * 100, 2) for k, v in blocks_core.items()}

    # Scenario B: Core + Full Country (86d), unscaled binaries
    blocks_with_country_full = dict(blocks_core)
    blocks_with_country_full["country_ohe_full (86d)"] = block_var(country_ohe_full)
    total_cf_var = sum(blocks_with_country_full.values())
    cf_shares = {k: round(v / total_cf_var * 100, 2) for k, v in blocks_with_country_full.items()}

    # Scenario C: What happens if StandardScaler is blindly applied to sparse/OHE country_full?
    country_full_std = StandardScaler().fit_transform(country_ohe_full)
    genre_full_std = StandardScaler().fit_transform(genre_dense_full)
    rating_full_std = StandardScaler().fit_transform(rating_ohe_full)
    type_std = StandardScaler().fit_transform(type_ohe)
    blocks_all_std = {
        "continuous_year_dur (3d)": block_var(cont_block),
        "type_std (1d)": block_var(type_std),
        "genre_std (42d)": block_var(genre_full_std),
        "rating_std (14d)": block_var(rating_full_std),
        "country_std_full (86d)": block_var(country_full_std),
    }
    total_std_var = sum(blocks_all_std.values())
    all_std_shares = {k: round(v / total_std_var * 100, 2) for k, v in blocks_all_std.items()}

    # Rare category amplification factor check for StandardScaler on singleton country
    p_singleton = 1.0 / len(parsed)
    singleton_z_jump = float(1.0 / np.sqrt(p_singleton * (1.0 - p_singleton)))

    # Sparse vs Dense memory footprint comparison (Core + Country G20 vs Full + Director)
    core_dense = np.hstack([cont_block, type_ohe, genre_dense_full, rating_ohe_grouped])
    core_sparse = sparse.csr_matrix(core_dense)
    full_country_dense = np.hstack([core_dense, country_ohe_g20])
    full_country_sparse = sparse.csr_matrix(full_country_dense)
    director_dense_bytes_est = len(parsed) * director_ohe.shape[1] * 8

    return {
        "dimensionality": {
            "core_baseline_dims": int(core_dense.shape[1]),
            "core_plus_country_g50_dims": int(cont_block.shape[1] + type_ohe.shape[1] + genre_dense_full.shape[1] + rating_ohe_grouped.shape[1] + country_ohe_g50.shape[1]),
            "core_plus_country_g20_dims": int(full_country_dense.shape[1]),
            "core_plus_country_full_dims": int(cont_block.shape[1] + type_ohe.shape[1] + genre_dense_full.shape[1] + rating_ohe_full.shape[1] + country_ohe_full.shape[1]),
            "with_director_dims": int(cont_block.shape[1] + type_ohe.shape[1] + genre_dense_full.shape[1] + rating_ohe_full.shape[1] + country_ohe_full.shape[1] + director_ohe.shape[1]),
        },
        "rarity_grouping": {
            "rating_full_cols": int(rating_ohe_full.shape[1]),
            "rating_grouped_ge20_cols": int(rating_ohe_grouped.shape[1]),
            "country_full_cols": int(country_ohe_full.shape[1]),
            "country_grouped_ge20_cols": int(country_ohe_g20.shape[1]),
            "country_grouped_ge50_cols": int(country_ohe_g50.shape[1]),
        },
        "scaling_comparison": {
            "release_year_standard_scaled_range": [round(float(year_std.min()), 2), round(float(year_std.max()), 2)],
            "release_year_robust_scaled_range": [round(float(year_rob.min()), 2), round(float(year_rob.max()), 2)],
            "singleton_dummy_standard_scaler_spike": round(singleton_z_jump, 2),
        },
        "block_variance_shares_pct": {
            "core_unscaled_binaries": core_shares,
            "core_plus_country_full_unscaled_binaries": cf_shares,
            "all_columns_standard_scaled": all_std_shares,
        },
        "memory_footprint_kb": {
            "core_dense_float64_kb": round(core_dense.nbytes / 1024, 2),
            "core_sparse_csr_kb": round((core_sparse.data.nbytes + core_sparse.indices.nbytes + core_sparse.indptr.nbytes) / 1024, 2),
            "core_sparsity_pct": round(float((core_dense == 0).mean() * 100), 2),
            "core_plus_country_g20_dense_kb": round(full_country_dense.nbytes / 1024, 2),
            "core_plus_country_g20_sparse_kb": round((full_country_sparse.data.nbytes + full_country_sparse.indices.nbytes + full_country_sparse.indptr.nbytes) / 1024, 2),
            "core_plus_country_g20_sparsity_pct": round(float((full_country_dense == 0).mean() * 100), 2),
            "director_dense_only_mb_est": round(director_dense_bytes_est / (1024 * 1024), 2),
            "director_sparse_kb": round((director_ohe.data.nbytes + director_ohe.indices.nbytes + director_ohe.indptr.nbytes) / 1024, 2),
        },
    }


def build_feature_evaluation_table(df: pd.DataFrame) -> list[dict]:
    """Produce structured feature-by-feature evaluation summary."""
    return [
        {
            "feature": "type",
            "raw_dtype": str(df["type"].dtype),
            "cardinality": int(df["type"].nunique()),
            "missing_pct": 0.0,
            "status": "INCLUDE (Core / Stratification Key)",
            "encoding": "Binary indicator (Movie=1, TV Show=0)",
            "risks_and_notes": "Clean binary split (69.7% Movie / 30.3% TV Show); test both unified and type-stratified clustering.",
        },
        {
            "feature": "listed_in",
            "raw_dtype": str(df["listed_in"].dtype),
            "cardinality": 42,
            "missing_pct": 0.0,
            "status": "INCLUDE (Core)",
            "encoding": "MultiLabelBinarizer (42 genres, 1-3 active per row)",
            "risks_and_notes": "Primary thematic signal; some genres are type-exclusive (e.g. TV Dramas vs Dramas). Test genre-only vs full ablation.",
        },
        {
            "feature": "rating",
            "raw_dtype": str(df["rating"].dtype),
            "cardinality": int(df["rating"].nunique()),
            "missing_pct": 0.0,
            "status": "INCLUDE (Core)",
            "encoding": "OneHotEncoder (14 levels, or group rare <20 -> 11 levels)",
            "risks_and_notes": "Captures audience maturity segmentation; rare categories (NC-17=3, UR=3, TV-Y7-FV=6) should be grouped or left unscaled.",
        },
        {
            "feature": "release_year",
            "raw_dtype": str(df["release_year"].dtype),
            "cardinality": int(df["release_year"].nunique()),
            "missing_pct": 0.0,
            "status": "INCLUDE (Core)",
            "encoding": "Numeric (StandardScaler or RobustScaler)",
            "risks_and_notes": "Left-skewed (1925-2021, median 2017); RobustScaler limits leverage of pre-1980 classics (z < -10 under StandardScaler).",
        },
        {
            "feature": "duration",
            "raw_dtype": str(df["duration"].dtype),
            "cardinality": int(df["duration"].nunique()),
            "missing_pct": 0.0,
            "status": "INCLUDE (Engineered Split)",
            "encoding": "Split into movie_duration_min & tv_seasons (within-type z-score, 0 outside type)",
            "risks_and_notes": "MUST NOT combine minutes and seasons into one numeric column; incompatible physical units.",
        },
        {
            "feature": "country",
            "raw_dtype": str(df["country"].dtype),
            "cardinality": int(df["country"].nunique()),
            "missing_pct": round(float((df["country"] == "Not Given").mean() * 100), 2),
            "status": "INCLUDE (Ablation / Rare-Grouped)",
            "encoding": "OneHotEncoder with rare grouping (min_freq=20 -> 39 cols, or min_freq=50 -> 26 cols) + explicit 'Not Given'",
            "risks_and_notes": "86 raw countries with 42 having <10 titles; ungrouped StandardScaler spikes singleton countries ~93.7x. Test +/- country in ablation.",
        },
        {
            "feature": "director",
            "raw_dtype": str(df["director"].dtype),
            "cardinality": int(df["director"].nunique()),
            "missing_pct": round(float((df["director"] == "Not Given").mean() * 100), 2),
            "status": "EXCLUDE",
            "encoding": "N/A (Investigated separately)",
            "risks_and_notes": "4,528 unique values (80.8% singletons) & 90.65% Not Given for TV Shows vs 2.82% for Movies.",
        },
        {
            "feature": "date_added",
            "raw_dtype": str(df["date_added"].dtype),
            "cardinality": int(df["date_added"].nunique()),
            "missing_pct": 0.0,
            "status": "EXCLUDE (Post-hoc Profiling Only)",
            "encoding": "N/A",
            "risks_and_notes": "Reflects Netflix catalog licensing dates rather than intrinsic content traits; 14 rows have date_added < release_year.",
        },
        {
            "feature": "title",
            "raw_dtype": str(df["title"].dtype),
            "cardinality": int(df["title"].nunique()),
            "missing_pct": 0.0,
            "status": "EXCLUDE",
            "encoding": "N/A",
            "risks_and_notes": "Title memorization risk; 8,781 unique normalized strings across 8,790 rows.",
        },
        {
            "feature": "show_id",
            "raw_dtype": str(df["show_id"].dtype),
            "cardinality": int(df["show_id"].nunique()),
            "missing_pct": 0.0,
            "status": "EXCLUDE",
            "encoding": "N/A",
            "risks_and_notes": "Arbitrary catalog identifier; zero semantic clustering signal.",
        },
    ]


def plot_feature_selection_summary(eval_table: list[dict], prep_metrics: dict, out_dir: Path) -> Path:
    """Save 2-panel Feature Selection & Clustering Preparation summary chart."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left panel: Feature cardinality & decision status (log scale for readability)
    df_eval = pd.DataFrame(eval_table).sort_values("cardinality", ascending=True)
    status_colors = []
    for st in df_eval["status"]:
        if "EXCLUDE" in st:
            status_colors.append("#8C8C8C")
        elif "Ablation" in st:
            status_colors.append("#F5C518")
        else:
            status_colors.append("#E50914")

    bars = axes[0].barh(df_eval["feature"], df_eval["cardinality"], color=status_colors, edgecolor="black", alpha=0.9)
    axes[0].set_xscale("log")
    for bar, val, st in zip(bars, df_eval["cardinality"], df_eval["status"]):
        tag = "EXCLUDE" if "EXCLUDE" in st else ("ABLATION" if "Ablation" in st else "INCLUDE")
        axes[0].text(val * 1.15, bar.get_y() + bar.get_height() / 2, f"{val:,} [{tag}]", va="center", fontsize=8.5)
    axes[0].set_title("Raw Cardinality & Feature Selection Decision (Log Scale)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Unique Raw Values (Log Scale)")
    axes[0].set_xlim(1, 65000)

    # Right panel: Euclidean Variance Share (%) comparing scaling/encoding choices
    shares = prep_metrics["block_variance_shares_pct"]
    scenarios = [
        ("Core\n(Unscaled Binaries)", shares["core_unscaled_binaries"]),
        ("Core + Country(86)\n(Unscaled Binaries)", shares["core_plus_country_full_unscaled_binaries"]),
        ("All Cols\nStandardScaled", shares["all_columns_standard_scaled"]),
    ]
    block_groups = ["Continuous (Year+Dur)", "Type", "Genres (42d)", "Rating", "Country"]
    matrix = []
    for _, sdict in scenarios:
        row = [
            sdict.get("continuous_year_dur (3d)", 0.0),
            sdict.get("type_binary (1d)", sdict.get("type_std (1d)", 0.0)),
            sdict.get("genre_multihot (42d)", sdict.get("genre_std (42d)", 0.0)),
            sdict.get("rating_ohe (14d)", sdict.get("rating_std (14d)", 0.0)),
            sdict.get("country_ohe_full (86d)", sdict.get("country_std_full (86d)", 0.0)),
        ]
        matrix.append(row)
    share_df = pd.DataFrame(matrix, index=[s[0] for s in scenarios], columns=block_groups)
    share_df.plot(
        kind="bar",
        stacked=True,
        ax=axes[1],
        color=["#221F1F", "#B8B8B8", "#E50914", "#F5C518", "#4A90E2"],
        alpha=0.92,
    )
    axes[1].set_title("Feature-Block Euclidean Variance Share in K-Means", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Share of Total Feature Variance (%)")
    axes[1].set_ylim(0, 108)
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Feature Block", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)

    fig.tight_layout()
    out_path = out_dir / "feature_selection_summary.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> dict:
    """Run feature selection & clustering preparation analysis and persist artifacts."""
    out_dir = ensure_outputs_dir()
    df, dataset_path, sha_before = load_dataset_readonly()

    policy_check = validate_feature_policy(RECOMMENDED_PRIMARY_FEATURES)
    eval_table = build_feature_evaluation_table(df)
    director_analysis = analyze_director_feature(df)
    genre_coupling = analyze_genre_type_coupling(df)
    prep_metrics = evaluate_clustering_representations(df)
    chart_path = plot_feature_selection_summary(eval_table, prep_metrics, out_dir)

    sha_after = compute_file_sha256(dataset_path)
    summary = {
        "candidate_features_evaluated": list(CANDIDATE_CLUSTERING_FEATURES),
        "recommended_primary_features": list(RECOMMENDED_PRIMARY_FEATURES),
        "conditional_ablation_features": list(CONDITIONAL_ABLATION_FEATURES),
        "policy_validation": policy_check,
        "feature_evaluation_table": eval_table,
        "director_investigation": director_analysis,
        "genre_type_coupling": genre_coupling,
        "clustering_preparation_metrics": prep_metrics,
        "feature_selection_chart": str(chart_path),
        "dataset_sha256": sha_before,
        "dataset_integrity_verified": sha_before == sha_after,
    }
    (out_dir / "feature_selection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    res = main()
    print("Feature selection analysis complete.")
    print(f"Policy valid={res['policy_validation']['valid']}, SHA256 verified={res['dataset_integrity_verified']}")
    print("Recommended primary features:", res["recommended_primary_features"])
    print("Conditional ablation features:", res["conditional_ablation_features"])
