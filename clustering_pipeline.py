"""Milestone 2: Reusable Feature Construction & K-Means Training Pipeline for Task 4.

Reuses Milestone 1 validated helpers (data_utils, eda, feature_selection),
enforces strict exclusion of prohibited columns (show_id, title, date_added,
director), preserves Movie minutes vs. TV Show seasons separation, and trains
reproducible K-Means models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler, normalize

from data_utils import TASK_DIR, compute_file_sha256, load_dataset_readonly
from eda import parse_duration_columns
from feature_selection import validate_feature_policy

MODELS_DIR = TASK_DIR / "models"


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration defining a clustering experiment's scope and feature blocks."""

    name: str
    description: str
    scope: str = "unified"  # "unified", "movie", or "tv_show"
    include_type: bool = True
    include_genres: bool = True
    genre_l2_normalize: bool = False
    include_rating: bool = True
    rating_min_freq: int | None = 20
    include_release_year: bool = True
    release_year_transform: str = "log_age"  # "log_age" or "standard"
    include_duration: bool = True
    include_country: bool = False
    country_min_freq: int | None = 20

    def source_columns_used(self) -> list[str]:
        """Return raw dataset columns consumed by this configuration."""
        cols: list[str] = []
        if self.include_type and self.scope == "unified":
            cols.append("type")
        if self.include_genres:
            cols.append("listed_in")
        if self.include_rating:
            cols.append("rating")
        if self.include_release_year:
            cols.append("release_year")
        if self.include_duration:
            cols.append("movie_duration_min" if self.scope == "movie" else (
                "tv_seasons" if self.scope == "tv_show" else "duration"
            ))
        if self.include_country:
            cols.append("country")
        return cols


def filter_scope_dataframe(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Filter DataFrame according to experiment scope without altering original data."""
    if scope == "unified":
        return df.copy().reset_index(drop=True)
    if scope == "movie":
        return df[df["type"] == "Movie"].copy().reset_index(drop=True)
    if scope == "tv_show":
        return df[df["type"] == "TV Show"].copy().reset_index(drop=True)
    raise ValueError(f"Unsupported scope: {scope!r}")


class ClusteringFeaturePipeline:
    """Fit/transform feature builder enforcing Milestone 1 feature-selection rules."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.feature_names_: list[str] = []
        self.block_slices_: dict[str, tuple[int, int]] = {}
        self.mlb_: MultiLabelBinarizer | None = None
        self.rating_ohe_: OneHotEncoder | None = None
        self.rating_keep_: set[str] | None = None
        self.country_ohe_: OneHotEncoder | None = None
        self.country_keep_: set[str] | None = None
        self.type_ohe_: OneHotEncoder | None = None
        self.year_scaler_: StandardScaler | None = None
        self.year_ref_max_: int = 2021
        self.movie_dur_stats_: tuple[float, float] | None = None
        self.tv_season_stats_: tuple[float, float] | None = None

    def _validate_policy(self) -> None:
        used = self.config.source_columns_used()
        validate_feature_policy(used)
        if self.config.scope in ("movie", "tv_show") and self.config.include_type:
            raise ValueError("Type-stratified experiments must not include 'type' as a feature.")

    @staticmethod
    def _parse_genres(df: pd.DataFrame) -> list[list[str]]:
        return df["listed_in"].str.split(",").apply(lambda xs: [x.strip() for x in xs]).tolist()

    def _transform_release_year(self, df: pd.DataFrame, fit: bool) -> np.ndarray:
        years = df["release_year"].to_numpy(dtype=float)
        if self.config.release_year_transform == "log_age":
            if fit:
                self.year_ref_max_ = int(np.max(years))
            vals = np.log1p(np.maximum(0.0, self.year_ref_max_ - years)).reshape(-1, 1)
        elif self.config.release_year_transform == "standard":
            vals = years.reshape(-1, 1)
        else:
            raise ValueError(f"Unknown release_year_transform: {self.config.release_year_transform!r}")

        if fit:
            self.year_scaler_ = StandardScaler()
            return self.year_scaler_.fit_transform(vals)
        assert self.year_scaler_ is not None
        return self.year_scaler_.transform(vals)

    def _transform_duration(self, parsed_df: pd.DataFrame, fit: bool) -> tuple[np.ndarray, list[str]]:
        if self.config.scope == "movie":
            vals = parsed_df["movie_duration_min"].to_numpy(dtype=float)
            if fit:
                mu = float(np.mean(vals))
                sigma = float(np.std(vals, ddof=0)) or 1.0
                self.movie_dur_stats_ = (mu, sigma)
            assert self.movie_dur_stats_ is not None
            mu, sigma = self.movie_dur_stats_
            return ((vals - mu) / sigma).reshape(-1, 1), ["movie_duration_min_z"]

        if self.config.scope == "tv_show":
            vals = parsed_df["tv_seasons"].to_numpy(dtype=float)
            if fit:
                mu = float(np.mean(vals))
                sigma = float(np.std(vals, ddof=0)) or 1.0
                self.tv_season_stats_ = (mu, sigma)
            assert self.tv_season_stats_ is not None
            mu, sigma = self.tv_season_stats_
            return ((vals - mu) / sigma).reshape(-1, 1), ["tv_seasons_z"]

        # Unified scope: orthogonal within-type z-scores (0.0 outside applicable type)
        is_movie = (parsed_df["type"] == "Movie").to_numpy()
        is_tv = (parsed_df["type"] == "TV Show").to_numpy()
        m_raw = parsed_df["movie_duration_min"].to_numpy(dtype=float)
        t_raw = parsed_df["tv_seasons"].to_numpy(dtype=float)

        if fit:
            m_mu = float(np.mean(m_raw[is_movie]))
            m_sigma = float(np.std(m_raw[is_movie], ddof=0)) or 1.0
            self.movie_dur_stats_ = (m_mu, m_sigma)

            t_mu = float(np.mean(t_raw[is_tv]))
            t_sigma = float(np.std(t_raw[is_tv], ddof=0)) or 1.0
            self.tv_season_stats_ = (t_mu, t_sigma)

        assert self.movie_dur_stats_ is not None and self.tv_season_stats_ is not None
        m_mu, m_sigma = self.movie_dur_stats_
        t_mu, t_sigma = self.tv_season_stats_

        m_z = np.zeros(len(parsed_df), dtype=float)
        m_z[is_movie] = (m_raw[is_movie] - m_mu) / m_sigma
        t_z = np.zeros(len(parsed_df), dtype=float)
        t_z[is_tv] = (t_raw[is_tv] - t_mu) / t_sigma
        return np.column_stack([m_z, t_z]), ["movie_duration_min_z", "tv_seasons_z"]

    def _fit_or_transform_ohe(
        self,
        series: pd.Series,
        min_freq: int | None,
        preserve_tokens: tuple[str, ...],
        prefix: str,
        fit: bool,
        attr_keep: str,
        attr_ohe: str,
    ) -> tuple[sparse.csr_matrix, list[str]]:
        if fit:
            if min_freq is not None:
                vc = series.value_counts()
                keep = set(vc[vc >= min_freq].index.tolist()) | set(preserve_tokens)
            else:
                keep = set(series.unique().tolist())
            setattr(self, attr_keep, keep)
        keep_set: set[str] = getattr(self, attr_keep)
        grouped = series.where(series.isin(keep_set), other="Other").to_frame()

        if fit:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
            mat = ohe.fit_transform(grouped)
            setattr(self, attr_ohe, ohe)
        else:
            ohe = getattr(self, attr_ohe)
            mat = ohe.transform(grouped)
        names = [f"{prefix}_{cat}" for cat in ohe.categories_[0]]
        return sparse.csr_matrix(mat, dtype=float), names

    def fit_transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        """Fit preprocessing encoders/scalers on scope-filtered data and return CSR matrix."""
        return self._run(df, fit=True)

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        """Transform new records using fitted encoders/scalers."""
        return self._run(df, fit=False)

    def _run(self, df: pd.DataFrame, fit: bool) -> sparse.csr_matrix:
        self._validate_policy()
        scoped_df = filter_scope_dataframe(df, self.config.scope)
        parsed_df = parse_duration_columns(scoped_df)

        blocks: list[sparse.csr_matrix] = []
        names: list[str] = []
        block_slices: dict[str, tuple[int, int]] = {}
        cursor = 0

        def add_block(block_key: str, mat: sparse.csr_matrix | np.ndarray, col_names: list[str]) -> None:
            nonlocal cursor
            csr = sparse.csr_matrix(mat, dtype=float)
            blocks.append(csr)
            names.extend(col_names)
            block_slices[block_key] = (cursor, cursor + csr.shape[1])
            cursor += csr.shape[1]

        if self.config.include_type and self.config.scope == "unified":
            if fit:
                self.type_ohe_ = OneHotEncoder(drop="if_binary", sparse_output=True)
                t_mat = self.type_ohe_.fit_transform(parsed_df[["type"]])
            else:
                assert self.type_ohe_ is not None
                t_mat = self.type_ohe_.transform(parsed_df[["type"]])
            add_block("type", t_mat, ["is_tv_or_movie_binary"])

        if self.config.include_genres:
            genre_lists = self._parse_genres(parsed_df)
            if fit:
                self.mlb_ = MultiLabelBinarizer(sparse_output=True)
                g_mat = self.mlb_.fit_transform(genre_lists).astype(float)
            else:
                assert self.mlb_ is not None
                known = set(self.mlb_.classes_)
                filtered = [[g for g in gs if g in known] for gs in genre_lists]
                g_mat = self.mlb_.transform(filtered).astype(float)
            if self.config.genre_l2_normalize:
                g_mat = normalize(g_mat, norm="l2", axis=1)
            add_block("genres", g_mat, [f"genre_{c}" for c in self.mlb_.classes_])

        if self.config.include_rating:
            r_mat, r_names = self._fit_or_transform_ohe(
                parsed_df["rating"],
                min_freq=self.config.rating_min_freq,
                preserve_tokens=(),
                prefix="rating",
                fit=fit,
                attr_keep="rating_keep_",
                attr_ohe="rating_ohe_",
            )
            add_block("rating", r_mat, r_names)

        if self.config.include_release_year:
            y_mat = self._transform_release_year(parsed_df, fit=fit)
            add_block("release_year", y_mat, [f"release_year_{self.config.release_year_transform}"])

        if self.config.include_duration:
            d_mat, d_names = self._transform_duration(parsed_df, fit=fit)
            add_block("duration", d_mat, d_names)

        if self.config.include_country:
            c_mat, c_names = self._fit_or_transform_ohe(
                parsed_df["country"],
                min_freq=self.config.country_min_freq,
                preserve_tokens=("Not Given",),
                prefix="country",
                fit=fit,
                attr_keep="country_keep_",
                attr_ohe="country_ohe_",
            )
            add_block("country", c_mat, c_names)

        if fit:
            self.feature_names_ = names
            self.block_slices_ = block_slices

        return sparse.hstack(blocks, format="csr")


def get_milestone2_experiments() -> list[ExperimentConfig]:
    """Define the full set of required unified, stratified, and representation ablation experiments."""
    return [
        # A. Unified clustering experiments
        ExperimentConfig(
            name="A1_unified_genre_only_raw",
            description="Unified clustering using multi-label genres only (unnormalized).",
            scope="unified",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=False,
            include_release_year=False,
            include_duration=False,
            include_country=False,
        ),
        ExperimentConfig(
            name="A2_unified_genre_rating",
            description="Unified clustering using genres (raw) + rare-grouped rating.",
            scope="unified",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=False,
            include_duration=False,
            include_country=False,
        ),
        ExperimentConfig(
            name="A3_unified_core",
            description="Unified Core: type + genres (raw) + rating (grouped) + log_age year + within-type duration z-scores.",
            scope="unified",
            include_type=True,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="A4_unified_core_country_g20",
            description="Unified Core + rare-grouped country (min_freq=20).",
            scope="unified",
            include_type=True,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=True,
            country_min_freq=20,
        ),
        # B. Type-stratified clustering experiments (type strictly omitted)
        ExperimentConfig(
            name="B1_movie_stratified_core",
            description="Movie-only clustering: genres (L2-norm) + rating (grouped) + log_age year + movie minutes.",
            scope="movie",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=True,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="B1b_movie_stratified_raw_genre",
            description="Movie-only clustering: genres (raw) + rating (grouped) + log_age year + movie minutes.",
            scope="movie",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="B1c_movie_stratified_core_country_g20",
            description="Movie-only clustering + rare-grouped country (min_freq=20).",
            scope="movie",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=True,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=True,
            country_min_freq=20,
        ),
        ExperimentConfig(
            name="B2_tv_stratified_core",
            description="TV Show-only clustering: genres (L2-norm) + rating (grouped) + log_age year + TV seasons.",
            scope="tv_show",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=True,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="B2b_tv_stratified_raw_genre",
            description="TV Show-only clustering: genres (raw) + rating (grouped) + log_age year + TV seasons.",
            scope="tv_show",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="B2c_tv_stratified_core_country_g20",
            description="TV Show-only clustering + rare-grouped country (min_freq=20).",
            scope="tv_show",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=True,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=True,
            country_min_freq=20,
        ),
        # C. Additional feature representation ablations on unified scope
        ExperimentConfig(
            name="C1_unified_genre_only_l2",
            description="Unified Genre-only with row-wise L2 normalization.",
            scope="unified",
            include_type=False,
            include_genres=True,
            genre_l2_normalize=True,
            include_rating=False,
            include_release_year=False,
            include_duration=False,
            include_country=False,
        ),
        ExperimentConfig(
            name="C2_unified_core_l2_genre",
            description="Unified Core with row-wise L2 normalized genres.",
            scope="unified",
            include_type=True,
            include_genres=True,
            genre_l2_normalize=True,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="C3_unified_core_rating_raw14",
            description="Unified Core with all 14 rating categories retained (no rare grouping).",
            scope="unified",
            include_type=True,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=None,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="C4_unified_core_year_standard",
            description="Unified Core with linear StandardScaler on release_year instead of log_age.",
            scope="unified",
            include_type=True,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="standard",
            include_duration=True,
            include_country=False,
        ),
        ExperimentConfig(
            name="C5_unified_core_country_g50",
            description="Unified Core + rare-grouped country (min_freq=50).",
            scope="unified",
            include_type=True,
            include_genres=True,
            genre_l2_normalize=False,
            include_rating=True,
            rating_min_freq=20,
            include_release_year=True,
            release_year_transform="log_age",
            include_duration=True,
            include_country=True,
            country_min_freq=50,
        ),
    ]


def train_kmeans_model(
    X: sparse.csr_matrix | np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    n_init: int = 20,
) -> KMeans:
    """Train a reproducible K-Means model with fixed random seed and high n_init."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=300,
        random_state=random_state,
    )
    model.fit(X)
    return model


def save_clustering_artifact(
    artifact_name: str,
    pipeline: ClusteringFeaturePipeline,
    model: KMeans,
    metadata: dict,
    models_dir: Path | None = None,
) -> Path:
    """Persist fitted feature pipeline, KMeans model, and metadata using joblib."""
    target_dir = models_dir or MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(pipeline.config),
        "pipeline": pipeline,
        "model": model,
        "metadata": metadata,
    }
    out_path = target_dir / f"{artifact_name}.joblib"
    joblib.dump(payload, out_path)
    return out_path


def load_clustering_artifact(artifact_path: Path) -> dict:
    """Load a persisted clustering artifact from disk."""
    return joblib.load(artifact_path)


if __name__ == "__main__":
    df_raw, dpath, sha = load_dataset_readonly()
    exps = get_milestone2_experiments()
    print(f"Loaded {len(df_raw)} rows (SHA256={sha[:12]}...) and {len(exps)} experiment configs.")
    for cfg in exps:
        pipe = ClusteringFeaturePipeline(cfg)
        X_mat = pipe.fit_transform(df_raw)
        print(f"  {cfg.name:40s} shape={X_mat.shape} sparsity={(1 - X_mat.nnz / (X_mat.shape[0]*X_mat.shape[1]))*100:.1f}%")
    assert compute_file_sha256(dpath) == sha
