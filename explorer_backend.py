"""Backend data, model-loading, search, projection, and insight helpers for Task 4 Explorer.

Strictly loads pre-trained Milestone 2 artifacts (models/*.joblib and
outputs/*.csv|json) without retraining models or modifying the original dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from clustering_pipeline import MODELS_DIR, filter_scope_dataframe
from data_utils import OUTPUTS_DIR, TASK_DIR, load_dataset_readonly, normalize_text_series
from eda import parse_duration_columns


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a selectable pre-trained clustering model."""

    key: str
    label: str
    short_label: str
    clustering_mode: str  # "Unified" or "Type-Stratified"
    scope: str            # "unified", "movie", or "tv_show"
    expected_k: int
    is_optional_ablation: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "unified_core_l2_k7": ModelSpec(
        key="unified_core_l2_k7",
        label="Unified Clustering — Core L2 Genres (All Titles, K=7)",
        short_label="Unified Core (K=7)",
        clustering_mode="Unified",
        scope="unified",
        expected_k=7,
    ),
    "movie_stratified_k7": ModelSpec(
        key="movie_stratified_k7",
        label="Movie-Only Clustering — Stratified Core (K=7)",
        short_label="Movie-Only (K=7)",
        clustering_mode="Type-Stratified (Movie-Only)",
        scope="movie",
        expected_k=7,
    ),
    "tv_stratified_k5": ModelSpec(
        key="tv_stratified_k5",
        label="TV Show-Only Clustering — Stratified Core (K=5)",
        short_label="TV Show-Only (K=5)",
        clustering_mode="Type-Stratified (TV Show-Only)",
        scope="tv_show",
        expected_k=5,
    ),
    "unified_core_country_k6": ModelSpec(
        key="unified_core_country_k6",
        label="Comparison: Unified + Rare-Grouped Country (K=6)",
        short_label="Unified + Country (K=6)",
        clustering_mode="Unified (Country Ablation)",
        scope="unified",
        expected_k=6,
        is_optional_ablation=True,
    ),
}

DEFAULT_MODEL_KEY = "unified_core_l2_k7"


def get_model_spec(model_key: str) -> ModelSpec:
    """Return validated ModelSpec or raise KeyError for unknown selections."""
    if model_key not in MODEL_REGISTRY:
        valid = ", ".join(MODEL_REGISTRY.keys())
        raise KeyError(f"Unknown model key {model_key!r}. Valid options: {valid}")
    return MODEL_REGISTRY[model_key]


def load_saved_model_artifact(model_key: str, models_dir: Path | None = None) -> dict:
    """Load a persisted joblib clustering artifact without retraining."""
    spec = get_model_spec(model_key)
    base_dir = models_dir or MODELS_DIR
    artifact_path = base_dir / f"{spec.key}.joblib"
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Saved model artifact not found: {artifact_path}")
    payload = joblib.load(artifact_path)
    required_keys = {"config", "pipeline", "model", "metadata"}
    if not required_keys.issubset(payload.keys()):
        raise ValueError(f"Model artifact {artifact_path} is missing required keys.")
    return payload


def load_saved_assignments(model_key: str, outputs_dir: Path | None = None) -> pd.DataFrame:
    """Load saved cluster assignments CSV for a model and enrich with parsed durations."""
    spec = get_model_spec(model_key)
    out_dir = outputs_dir or OUTPUTS_DIR
    csv_path = out_dir / f"cluster_assignments_{spec.key}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Cluster assignments file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    parsed = parse_duration_columns(df)
    norm_titles = normalize_text_series(parsed["title"]).str.lower()
    title_counts = norm_titles.map(norm_titles.value_counts())
    parsed["has_repeated_title"] = title_counts > 1
    parsed["cluster"] = parsed["cluster"].astype(int)
    return parsed


def load_profiles_summary(outputs_dir: Path | None = None) -> dict:
    """Load saved Milestone 2 cluster profiles JSON."""
    out_dir = outputs_dir or OUTPUTS_DIR
    json_path = out_dir / "cluster_profiles_summary.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"Cluster profiles summary not found: {json_path}")
    return json.loads(json_path.read_text(encoding="utf-8"))


def load_experiment_metrics(outputs_dir: Path | None = None) -> pd.DataFrame:
    """Load saved Milestone 2 K=2..10 experiment evaluation table."""
    out_dir = outputs_dir or OUTPUTS_DIR
    csv_path = out_dir / "clustering_experiment_metrics.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Experiment metrics CSV not found: {csv_path}")
    return pd.read_csv(csv_path)


def get_model_profiles(model_key: str, profiles_summary: dict | None = None) -> list[dict]:
    """Return list of cluster profile dicts for the selected model."""
    spec = get_model_spec(model_key)
    summary = profiles_summary if profiles_summary is not None else load_profiles_summary()
    models_block = summary.get("selected_models", {})
    if spec.key not in models_block:
        raise KeyError(f"No cluster profiles found for model {spec.key!r}.")
    return models_block[spec.key]["profiles"]


def build_factual_cluster_description(profile: dict) -> tuple[str, str]:
    """Derive a concise title and factual interpretation strictly from saved profile data."""
    cid = profile["cluster_id"]
    type_comp = profile.get("type_composition", {})
    if len(type_comp) == 1:
        only_type = next(iter(type_comp.keys()))
        type_phrase = f"{only_type}s"
    else:
        parts = [f"{k} ({v['pct']:.1f}%)" for k, v in type_comp.items()]
        type_phrase = " / ".join(parts)

    top_genres = [g["genre"] for g in profile.get("top_genres", [])[:2]]
    genre_phrase = " & ".join(top_genres) if top_genres else "Mixed Genres"

    top_rat = profile.get("top_ratings", [{}])[0]
    rat_phrase = (
        f"{top_rat.get('name', 'N/A')} ({top_rat.get('pct', 0):.0f}%)"
        if top_rat
        else "Mixed ratings"
    )

    yr = profile.get("release_year_stats", {})
    yr_med = yr.get("median", "N/A")
    yr_min = yr.get("min", "N/A")
    yr_max = yr.get("max", "N/A")

    m_stats = profile.get("movie_duration_min_stats")
    t_stats = profile.get("tv_seasons_stats")
    dur_bits: list[str] = []
    if m_stats is not None:
        dur_bits.append(f"Movie runtime mean {m_stats['mean']} min (median {m_stats['median']} min)")
    if t_stats is not None:
        dur_bits.append(
            f"TV seasons mean {t_stats['mean']} (median {t_stats['median']}, {t_stats['one_season_pct']}% 1-season)"
        )
    dur_phrase = "; ".join(dur_bits) if dur_bits else "N/A"

    top_country = profile.get("top_countries", [{}])[0]
    country_phrase = (
        f"Top country: {top_country.get('name', 'N/A')} ({top_country.get('pct', 0):.1f}%)"
        if top_country
        else ""
    )

    short_name = f"C{cid}: {type_phrase} — {genre_phrase}"
    detail = (
        f"Contains {profile['size']:,} titles ({profile['pct_of_scope']:.2f}% of scope). "
        f"Top genres: {', '.join(g['genre'] + ' (' + str(g['pct_of_cluster']) + '%)' for g in profile.get('top_genres', [])[:3])}. "
        f"Leading rating: {rat_phrase}. Release years: {yr_min}–{yr_max} (median {yr_med}). "
        f"Length profile: {dur_phrase}. {country_phrase}."
    )
    return short_name, detail


def search_and_filter_titles(
    assignments_df: pd.DataFrame,
    title_query: str = "",
    content_type: str = "All",
    cluster_id: int | str = "All",
    ratings: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Filter assigned titles safely using display-only title search and metadata filters."""
    filtered = assignments_df.copy()

    if content_type != "All":
        filtered = filtered[filtered["type"] == content_type]

    if cluster_id != "All":
        filtered = filtered[filtered["cluster"] == int(cluster_id)]

    if ratings:
        filtered = filtered[filtered["rating"].isin(ratings)]

    if year_range is not None:
        y_min, y_max = year_range
        filtered = filtered[(filtered["release_year"] >= y_min) & (filtered["release_year"] <= y_max)]

    q_clean = " ".join(title_query.replace("\xa0", " ").strip().lower().split())
    if q_clean:
        norm_col = normalize_text_series(filtered["title"]).str.lower()
        filtered = filtered[norm_col.str.contains(q_clean, regex=False, na=False)]

    return filtered.reset_index(drop=True)


def compute_visualization_2d_projection(model_key: str) -> tuple[pd.DataFrame, float]:
    """Compute visualization-only 2D TruncatedSVD projection using saved pipeline features."""
    spec = get_model_spec(model_key)
    artifact = load_saved_model_artifact(spec.key)
    assignments_df = load_saved_assignments(spec.key)
    df_raw, _, _ = load_dataset_readonly()
    scoped_df = filter_scope_dataframe(df_raw, spec.scope)

    # Transform with the saved fitted pipeline (zero retraining)
    X_csr = artifact["pipeline"].transform(scoped_df)
    svd = TruncatedSVD(n_components=2, random_state=42)
    coords = svd.fit_transform(X_csr)
    var_pct = round(float(svd.explained_variance_ratio_.sum() * 100), 2)

    proj_df = assignments_df.copy()
    proj_df["svd_1"] = np.round(coords[:, 0], 4)
    proj_df["svd_2"] = np.round(coords[:, 1], 4)
    proj_df["cluster_str"] = "C" + proj_df["cluster"].astype(str)
    return proj_df, var_pct


def generate_factual_insights(model_key: str, profiles: list[dict]) -> list[str]:
    """Generate grounded analytical insights directly from saved cluster profile summaries."""
    spec = get_model_spec(model_key)
    insights: list[str] = []

    # 1. Largest vs smallest cluster
    largest = max(profiles, key=lambda p: p["size"])
    smallest = min(profiles, key=lambda p: p["size"])
    insights.append(
        f"**Cluster Balance ({spec.short_label})**: Cluster sizes range from "
        f"`C{smallest['cluster_id']}` ({smallest['size']:,} titles, {smallest['pct_of_scope']:.2f}%) to "
        f"`C{largest['cluster_id']}` ({largest['size']:,} titles, {largest['pct_of_scope']:.2f}%)."
    )

    # 2. Content-type separation (for unified models)
    if spec.scope == "unified":
        pure_movie = [p["cluster_id"] for p in profiles if list(p["type_composition"].keys()) == ["Movie"]]
        pure_tv = [p["cluster_id"] for p in profiles if list(p["type_composition"].keys()) == ["TV Show"]]
        mixed = [p["cluster_id"] for p in profiles if len(p["type_composition"]) > 1]
        insights.append(
            f"**Format Separation**: In unified clustering, {len(pure_movie)} clusters "
            f"({', '.join(f'C{c}' for c in pure_movie)}) are 100% Movie and {len(pure_tv)} clusters "
            f"({', '.join(f'C{c}' for c in pure_tv)}) are 100% TV Show due to zero cross-type genre overlap "
            f"and orthogonal duration axes, while {len(mixed)} cluster(s) "
            f"({', '.join(f'C{c}' for c in mixed)}) group titles across formats primarily by release era."
        )

    # 3. Most prominent genres across clusters
    top_genre_mentions = []
    for p in profiles:
        if p["top_genres"]:
            g0 = p["top_genres"][0]
            top_genre_mentions.append(f"C{p['cluster_id']}: {g0['genre']} ({g0['pct_of_cluster']:.1f}%)")
    insights.append("**Leading Genre Anchors**: " + " | ".join(top_genre_mentions) + ".")

    # 4. Release-era differentiation
    oldest_c = min(profiles, key=lambda p: p["release_year_stats"]["median"])
    newest_c = max(profiles, key=lambda p: p["release_year_stats"]["median"])
    insights.append(
        f"**Release-Era Span**: `C{oldest_c['cluster_id']}` captures the oldest median release year "
        f"(median `{oldest_c['release_year_stats']['median']}`, range `{oldest_c['release_year_stats']['min']}–{oldest_c['release_year_stats']['max']}`), "
        f"whereas `C{newest_c['cluster_id']}` concentrates the newest catalog wave "
        f"(median `{newest_c['release_year_stats']['median']}`, range `{newest_c['release_year_stats']['min']}–{newest_c['release_year_stats']['max']}`)."
    )

    # 5. Duration / Season differentiation
    movie_clusters = [p for p in profiles if p.get("movie_duration_min_stats") is not None]
    if len(movie_clusters) >= 2:
        short_m = min(movie_clusters, key=lambda p: p["movie_duration_min_stats"]["mean"])
        long_m = max(movie_clusters, key=lambda p: p["movie_duration_min_stats"]["mean"])
        insights.append(
            f"**Movie Runtime Differentiation**: Shortest average runtime appears in `C{short_m['cluster_id']}` "
            f"(mean `{short_m['movie_duration_min_stats']['mean']} min`), while longest average runtime appears in "
            f"`C{long_m['cluster_id']}` (mean `{long_m['movie_duration_min_stats']['mean']} min`)."
        )

    tv_clusters = [p for p in profiles if p.get("tv_seasons_stats") is not None]
    if len(tv_clusters) >= 2:
        short_tv = min(tv_clusters, key=lambda p: p["tv_seasons_stats"]["mean"])
        long_tv = max(tv_clusters, key=lambda p: p["tv_seasons_stats"]["mean"])
        insights.append(
            f"**TV Show Season Differentiation**: `C{short_tv['cluster_id']}` is predominantly single-season "
            f"(mean `{short_tv['tv_seasons_stats']['mean']}` seasons, `{short_tv['tv_seasons_stats']['one_season_pct']}%` 1-season), "
            f"contrasting with `C{long_tv['cluster_id']}` (mean `{long_tv['tv_seasons_stats']['mean']}` seasons, "
            f"max `{long_tv['tv_seasons_stats']['max']}`, `{long_tv['tv_seasons_stats']['one_season_pct']}%` 1-season)."
        )

    return insights


def check_required_assets_exist() -> dict[str, bool]:
    """Verify presence of core saved models, outputs, and static Milestone 1/2 charts."""
    checks = {
        "original_dataset": False,
        "profiles_json": (OUTPUTS_DIR / "cluster_profiles_summary.json").is_file(),
        "metrics_csv": (OUTPUTS_DIR / "clustering_experiment_metrics.csv").is_file(),
    }
    try:
        _, dpath, _ = load_dataset_readonly()
        checks["original_dataset"] = dpath.is_file()
    except FileNotFoundError:
        checks["original_dataset"] = False

    for spec in MODEL_REGISTRY.values():
        checks[f"model_{spec.key}"] = (MODELS_DIR / f"{spec.key}.joblib").is_file()
        checks[f"assign_{spec.key}"] = (OUTPUTS_DIR / f"cluster_assignments_{spec.key}.csv").is_file()
    return checks


def get_report_markdown(filename: str) -> str | None:
    """Safely read a Task 4 Markdown report if available."""
    path = TASK_DIR / filename
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return None
