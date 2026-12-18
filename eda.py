"""Milestone 1: Exploratory Data Analysis (EDA) for Netflix Content Segmentation.

Reads the original dataset in read-only mode, inspects schema, distributions,
hidden missing-value placeholders, duplicates, repeated titles, and data-quality
anomalies, generates all EDA charts inside ``outputs/``, and writes
``outputs/eda_summary.json``.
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

from data_utils import (
    compute_file_sha256,
    ensure_outputs_dir,
    is_placeholder_series,
    load_dataset_readonly,
    normalize_text_series,
)

sns.set_theme(style="whitegrid", context="notebook")


def parse_duration_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Parse ``duration`` into separate Movie minutes and TV Show seasons columns."""
    out = df.copy()
    nums = out["duration"].str.extract(r"(\d+)")[0].astype(float)
    is_movie = out["type"] == "Movie"
    is_tv = out["type"] == "TV Show"
    out["movie_duration_min"] = np.where(is_movie, nums, np.nan)
    out["tv_seasons"] = np.where(is_tv, nums, np.nan)
    return out


def compute_eda_summary(df: pd.DataFrame, dataset_path: Path, sha256_before: str) -> dict:
    """Compute structured EDA metrics directly from the loaded DataFrame."""
    n_rows, n_cols = df.shape
    dtypes_map = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Missing & placeholder analysis
    missing_summary = {}
    for col in df.columns:
        na_count = int(df[col].isna().sum())
        if pd.api.types.is_numeric_dtype(df[col]):
            ph_count = 0
            ph_tokens = {}
        else:
            ph_mask = is_placeholder_series(df[col]) & ~df[col].isna()
            # "Unknown" as a real movie title (s1468, 2011) should be noted separately
            if col == "title":
                ph_only_count = 0
                ph_tokens = {
                    k: int(v) for k, v in df.loc[ph_mask, col].value_counts().items()
                }
            else:
                ph_only_count = int(ph_mask.sum())
                ph_tokens = {
                    k: int(v) for k, v in df.loc[ph_mask, col].value_counts().items()
                }
            ph_count = ph_only_count
        total_missing = na_count + ph_count
        missing_summary[col] = {
            "pandas_na_count": na_count,
            "placeholder_count": ph_count,
            "effective_missing_count": total_missing,
            "effective_missing_pct": round(total_missing / n_rows * 100, 2),
            "placeholder_tokens_detected": ph_tokens,
            "nunique_raw": int(df[col].nunique()),
        }

    # Director missingness stratified by content type
    director_by_type = {}
    for ctype, grp in df.groupby("type"):
        ng = int((grp["director"] == "Not Given").sum())
        director_by_type[ctype] = {
            "total": int(len(grp)),
            "not_given_count": ng,
            "not_given_pct": round(ng / len(grp) * 100, 2),
        }

    # Country missingness stratified by content type
    country_by_type = {}
    for ctype, grp in df.groupby("type"):
        ng = int((grp["country"] == "Not Given").sum())
        country_by_type[ctype] = {
            "total": int(len(grp)),
            "not_given_count": ng,
            "not_given_pct": round(ng / len(grp) * 100, 2),
        }

    # Duplicate & repeated title analysis
    exact_row_dups = int(df.duplicated().sum())
    dup_show_id = int(df["show_id"].duplicated().sum())
    dup_title_raw = int(df["title"].duplicated().sum())
    norm_title = normalize_text_series(df["title"]).str.lower()
    dup_title_norm = int(norm_title.duplicated().sum())

    repeated_title_rows = df[norm_title.duplicated(keep=False)].copy()
    repeated_title_rows["norm_title"] = norm_title[norm_title.duplicated(keep=False)]
    repeated_title_groups = []
    for nt, grp in repeated_title_rows.groupby("norm_title"):
        repeated_title_groups.append(
            {
                "normalized_title": nt,
                "count": int(len(grp)),
                "records": grp[
                    ["show_id", "type", "title", "director", "country", "date_added", "release_year", "rating", "duration"]
                ].to_dict(orient="records"),
            }
        )

    # Whitespace / special-character anomalies
    text_anomalies = {}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            s = df[col].astype(str)
            lead_trail = int((s != s.str.strip()).sum())
            nbsp = int(s.str.contains("\xa0", regex=False).sum())
            newline = int(s.str.contains("\n", regex=False).sum())
            if lead_trail or nbsp or newline:
                text_anomalies[col] = {
                    "leading_or_trailing_whitespace": lead_trail,
                    "non_breaking_space_count": nbsp,
                    "embedded_newline_count": newline,
                }

    # Distributions
    type_counts = {k: int(v) for k, v in df["type"].value_counts().items()}
    rating_counts = {k: int(v) for k, v in df["rating"].value_counts().items()}
    country_counts = df["country"].value_counts()
    genre_series = df["listed_in"].str.split(",").explode().str.strip()
    genre_counts = genre_series.value_counts()
    genres_per_title = {
        str(k): int(v)
        for k, v in df["listed_in"].str.split(",").apply(len).value_counts().sort_index().items()
    }

    # Duration & release_year stats
    parsed_df = parse_duration_columns(df)
    m_dur = parsed_df["movie_duration_min"].dropna()
    t_dur = parsed_df["tv_seasons"].dropna()
    parsed_dt = pd.to_datetime(df["date_added"], errors="coerce")
    date_before_release = int((parsed_dt.dt.year < df["release_year"]).sum())

    summary = {
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_before,
        "shape": {"rows": n_rows, "columns": n_cols},
        "dtypes": dtypes_map,
        "missing_and_placeholders": missing_summary,
        "director_missing_by_type": director_by_type,
        "country_missing_by_type": country_by_type,
        "duplicates": {
            "exact_row_duplicates": exact_row_dups,
            "duplicate_show_id": dup_show_id,
            "duplicate_title_raw": dup_title_raw,
            "duplicate_title_normalized": dup_title_norm,
            "repeated_title_groups": repeated_title_groups,
        },
        "text_anomalies": text_anomalies,
        "content_type_distribution": type_counts,
        "rating_distribution": rating_counts,
        "country_summary": {
            "unique_countries": int(df["country"].nunique()),
            "comma_separated_multi_country_rows": int(df["country"].str.contains(",", regex=False).sum()),
            "top_15": {k: int(v) for k, v in country_counts.head(15).items()},
            "countries_ge_50": int((country_counts >= 50).sum()),
            "countries_ge_20": int((country_counts >= 20).sum()),
            "countries_ge_10": int((country_counts >= 10).sum()),
            "countries_lt_10": int((country_counts < 10).sum()),
            "singleton_countries": int((country_counts == 1).sum()),
        },
        "genre_summary": {
            "unique_listed_in_combinations": int(df["listed_in"].nunique()),
            "unique_individual_genres": int(len(genre_counts)),
            "genres_per_title": genres_per_title,
            "top_20_genres": {k: int(v) for k, v in genre_counts.head(20).items()},
            "all_genres": {k: int(v) for k, v in genre_counts.items()},
        },
        "release_year_summary": {
            "min": int(df["release_year"].min()),
            "max": int(df["release_year"].max()),
            "mean": round(float(df["release_year"].mean()), 2),
            "std": round(float(df["release_year"].std()), 2),
            "median": int(df["release_year"].median()),
            "q25": int(df["release_year"].quantile(0.25)),
            "q75": int(df["release_year"].quantile(0.75)),
            "pre_1980_count": int((df["release_year"] < 1980).sum()),
            "2015_to_2021_count": int((df["release_year"] >= 2015).sum()),
            "2015_to_2021_pct": round(float((df["release_year"] >= 2015).mean() * 100), 2),
        },
        "duration_summary": {
            "movie_duration_min": {
                "count": int(m_dur.count()),
                "mean": round(float(m_dur.mean()), 2),
                "std": round(float(m_dur.std()), 2),
                "min": int(m_dur.min()),
                "q25": int(m_dur.quantile(0.25)),
                "median": int(m_dur.median()),
                "q75": int(m_dur.quantile(0.75)),
                "max": int(m_dur.max()),
            },
            "tv_seasons": {
                "count": int(t_dur.count()),
                "mean": round(float(t_dur.mean()), 2),
                "std": round(float(t_dur.std()), 2),
                "min": int(t_dur.min()),
                "q25": int(t_dur.quantile(0.25)),
                "median": int(t_dur.median()),
                "q75": int(t_dur.quantile(0.75)),
                "max": int(t_dur.max()),
                "one_season_pct": round(float((t_dur == 1).mean() * 100), 2),
            },
        },
        "date_added_summary": {
            "unparseable_count": int(parsed_dt.isna().sum()),
            "min_date": str(parsed_dt.min().date()),
            "max_date": str(parsed_dt.max().date()),
            "date_added_year_lt_release_year_count": date_before_release,
        },
    }
    return summary


def plot_content_type_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Save bar + proportion chart of content type distribution."""
    counts = df["type"].value_counts()
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#E50914", "#221F1F"]
    bars = ax.bar(counts.index, counts.values, color=colors, width=0.55, edgecolor="black", alpha=0.9)
    total = len(df)
    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 120,
            f"{val:,}\n({val / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_title("Netflix Content Type Distribution (N = 8,790)", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("Number of Titles")
    ax.set_ylim(0, counts.max() * 1.18)
    fig.tight_layout()
    out_path = out_dir / "content_type_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_genre_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Save top 20 individual genres and genres-per-title breakdown."""
    genres = df["listed_in"].str.split(",").explode().str.strip()
    top_genres = genres.value_counts().head(20).sort_values()
    gpt = df["listed_in"].str.split(",").apply(len).value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0].barh(top_genres.index, top_genres.values, color="#E50914", alpha=0.88)
    for i, val in enumerate(top_genres.values):
        axes[0].text(val + 30, i, f"{val:,}", va="center", fontsize=9)
    axes[0].set_title("Top 20 Individual Genres (Multi-Label Exploded)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Title Count")
    axes[0].set_xlim(0, top_genres.max() * 1.14)

    bars = axes[1].bar([f"{k} Genre(s)" for k in gpt.index], gpt.values, color="#564D4D", width=0.55)
    for bar, val in zip(bars, gpt.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 70,
            f"{val:,}\n({val / len(df) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    axes[1].set_title("Genres Assigned per Title (42 Unique Genres)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Number of Titles")
    axes[1].set_ylim(0, gpt.max() * 1.18)

    fig.tight_layout()
    out_path = out_dir / "genre_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_rating_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Save rating distribution stacked by content type."""
    ct = pd.crosstab(df["rating"], df["type"])
    ct["Total"] = ct.sum(axis=1)
    ct = ct.sort_values("Total", ascending=True).drop(columns="Total")

    fig, ax = plt.subplots(figsize=(10, 6))
    ct.plot(kind="barh", stacked=True, color={"Movie": "#E50914", "TV Show": "#221F1F"}, ax=ax, alpha=0.9)
    totals = ct.sum(axis=1)
    for i, val in enumerate(totals.values):
        ax.text(val + 35, i, f"{val:,} ({val / len(df) * 100:.1f}%)", va="center", fontsize=9)
    ax.set_title("Maturity Rating Distribution by Content Type", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Titles")
    ax.set_ylabel("Rating")
    ax.set_xlim(0, totals.max() * 1.18)
    ax.legend(title="Content Type", loc="lower right")
    fig.tight_layout()
    out_path = out_dir / "rating_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_release_year_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Save release-year distribution by content type (full range + recent zoom)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ctype, color in [("Movie", "#E50914"), ("TV Show", "#221F1F")]:
        sub = df[df["type"] == ctype]["release_year"]
        axes[0].hist(sub, bins=35, alpha=0.6, label=ctype, color=color, edgecolor="white")
    axes[0].set_title("Release Year Distribution (1925–2021)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Release Year")
    axes[0].set_ylabel("Number of Titles")
    axes[0].legend()

    recent = df[df["release_year"] >= 2005]
    yr_ct = pd.crosstab(recent["release_year"], recent["type"])
    yr_ct.plot(kind="bar", ax=axes[1], color={"Movie": "#E50914", "TV Show": "#221F1F"}, alpha=0.88, width=0.8)
    axes[1].set_title("Release Year Distribution (2005–2021 Zoom)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Release Year")
    axes[1].set_ylabel("Number of Titles")
    axes[1].tick_params(axis="x", rotation=45)

    fig.tight_layout()
    out_path = out_dir / "release_year_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_duration_distribution_by_type(df: pd.DataFrame, out_dir: Path) -> Path:
    """Save side-by-side duration distributions showing Movie min vs TV Show seasons."""
    parsed = parse_duration_columns(df)
    m_dur = parsed["movie_duration_min"].dropna()
    t_dur = parsed["tv_seasons"].dropna().astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].hist(m_dur, bins=35, color="#E50914", alpha=0.85, edgecolor="white")
    axes[0].axvline(m_dur.mean(), color="#221F1F", linestyle="--", linewidth=1.6, label=f"Mean: {m_dur.mean():.1f} min")
    axes[0].axvline(m_dur.median(), color="#F5C518", linestyle="-", linewidth=1.8, label=f"Median: {m_dur.median():.0f} min")
    axes[0].set_title("Movie Duration Distribution (Minutes)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Duration (Minutes)")
    axes[0].set_ylabel("Number of Movies")
    axes[0].legend()

    t_vc = t_dur.value_counts().sort_index()
    bars = axes[1].bar(t_vc.index.astype(str), t_vc.values, color="#221F1F", alpha=0.88)
    for bar, val in zip(bars, t_vc.values):
        if val >= 20:
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 25, f"{val:,}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_title("TV Show Duration Distribution (Seasons)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Number of Seasons")
    axes[1].set_ylabel("Number of TV Shows")
    axes[1].set_ylim(0, t_vc.max() * 1.12)

    fig.suptitle(
        "Unit Incompatibility: Movie Runtime (min) vs. TV Show Seasons",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "duration_distribution_by_type.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_missing_value_analysis(df: pd.DataFrame, out_dir: Path) -> Path:
    """Save chart of effective missingness ('Not Given' placeholders) across columns & types."""
    cols = list(df.columns)
    effective_pct = []
    for col in cols:
        if col == "title" or pd.api.types.is_numeric_dtype(df[col]):
            effective_pct.append(float(df[col].isna().mean() * 100))
        else:
            effective_pct.append(float(is_placeholder_series(df[col]).mean() * 100))

    miss_df = pd.DataFrame({"column": cols, "missing_pct": effective_pct}).sort_values("missing_pct", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = ["#E50914" if v > 0 else "#B8B8B8" for v in miss_df["missing_pct"]]
    bars = axes[0].barh(miss_df["column"], miss_df["missing_pct"], color=colors)
    for bar, val in zip(bars, miss_df["missing_pct"]):
        axes[0].text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9.5)
    axes[0].set_title("Hidden Missingness ('Not Given') by Column", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Missing / Placeholder Rate (%)")
    axes[0].set_xlim(0, 36)

    # Right panel: director & country missingness stratified by content type
    strat = pd.DataFrame(
        {
            "director ('Not Given')": [
                (df.loc[df["type"] == "Movie", "director"] == "Not Given").mean() * 100,
                (df.loc[df["type"] == "TV Show", "director"] == "Not Given").mean() * 100,
            ],
            "country ('Not Given')": [
                (df.loc[df["type"] == "Movie", "country"] == "Not Given").mean() * 100,
                (df.loc[df["type"] == "TV Show", "country"] == "Not Given").mean() * 100,
            ],
        },
        index=["Movie", "TV Show"],
    )
    strat.plot(kind="bar", ax=axes[1], color=["#E50914", "#564D4D"], alpha=0.9)
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f%%", padding=3, fontsize=9.5)
    axes[1].set_title("Structural Missingness by Content Type", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Placeholder Rate (%)")
    axes[1].set_ylim(0, 105)
    axes[1].tick_params(axis="x", rotation=0)

    fig.tight_layout()
    out_path = out_dir / "missing_value_analysis.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> dict:
    """Run full Milestone 1 EDA pipeline and persist JSON + PNG artifacts."""
    out_dir = ensure_outputs_dir()
    df, dataset_path, sha_before = load_dataset_readonly()
    summary = compute_eda_summary(df, dataset_path, sha_before)

    generated_plots = [
        str(plot_content_type_distribution(df, out_dir)),
        str(plot_genre_distribution(df, out_dir)),
        str(plot_rating_distribution(df, out_dir)),
        str(plot_release_year_distribution(df, out_dir)),
        str(plot_duration_distribution_by_type(df, out_dir)),
        str(plot_missing_value_analysis(df, out_dir)),
    ]
    summary["generated_plots"] = generated_plots

    sha_after = compute_file_sha256(dataset_path)
    summary["dataset_sha256_after"] = sha_after
    summary["dataset_integrity_verified"] = sha_before == sha_after

    summary_path = out_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = main()
    print(f"EDA complete. Rows={result['shape']['rows']}, Cols={result['shape']['columns']}")
    print(f"SHA256 verified={result['dataset_integrity_verified']} ({result['dataset_sha256']})")
    print(f"Generated {len(result['generated_plots'])} plots in outputs/")
