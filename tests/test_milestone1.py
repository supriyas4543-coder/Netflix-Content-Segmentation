"""Unit tests for Task 4 Milestone 1: Dataset inspection, feature selection & integrity."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from data_utils import (  # noqa: E402
    OUTPUTS_DIR,
    compute_file_sha256,
    is_placeholder_series,
    load_dataset_readonly,
)
from eda import compute_eda_summary, parse_duration_columns  # noqa: E402
from feature_selection import (  # noqa: E402
    CONDITIONAL_ABLATION_FEATURES,
    RECOMMENDED_PRIMARY_FEATURES,
    analyze_director_feature,
    analyze_genre_type_coupling,
    compute_within_type_standardized_durations,
    group_rare_categories,
    validate_feature_policy,
)

EXPECTED_DATASET_SHA256 = "90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3"


class TestDatasetAndIntegrity(unittest.TestCase):
    """Verify read-only dataset loading, checksum, and placeholder detection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df, cls.dataset_path, cls.sha256 = load_dataset_readonly()

    def test_dataset_sha256_unchanged(self) -> None:
        self.assertEqual(self.sha256, EXPECTED_DATASET_SHA256)
        self.assertEqual(compute_file_sha256(self.dataset_path), EXPECTED_DATASET_SHA256)

    def test_dataset_dimensions_and_schema(self) -> None:
        self.assertEqual(self.df.shape, (8790, 10))
        expected_cols = [
            "show_id",
            "type",
            "title",
            "director",
            "country",
            "date_added",
            "release_year",
            "rating",
            "duration",
            "listed_in",
        ]
        self.assertEqual(list(self.df.columns), expected_cols)

    def test_hidden_placeholders_detected(self) -> None:
        director_ph = is_placeholder_series(self.df["director"])
        country_ph = is_placeholder_series(self.df["country"])
        self.assertEqual(int(director_ph.sum()), 2588)
        self.assertEqual(int(country_ph.sum()), 287)

    def test_eda_summary_counts_42_genres(self) -> None:
        summary = compute_eda_summary(self.df, self.dataset_path, self.sha256)
        self.assertEqual(summary["genre_summary"]["unique_individual_genres"], 42)
        self.assertEqual(summary["missing_and_placeholders"]["title"]["effective_missing_count"], 0)
        self.assertEqual(summary["duplicates"]["exact_row_duplicates"], 0)
        self.assertEqual(summary["duplicates"]["duplicate_title_normalized"], 9)


class TestFeatureEngineeringAndSelection(unittest.TestCase):
    """Verify duration separation, feature policy, rare grouping, and director exclusion."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df, _, _ = load_dataset_readonly()

    def test_movie_duration_and_tv_seasons_never_conflated(self) -> None:
        parsed = parse_duration_columns(self.df)
        movies = parsed[parsed["type"] == "Movie"]
        tv_shows = parsed[parsed["type"] == "TV Show"]

        self.assertFalse(movies["movie_duration_min"].isna().any())
        self.assertTrue(movies["tv_seasons"].isna().all())
        self.assertFalse(tv_shows["tv_seasons"].isna().any())
        self.assertTrue(tv_shows["movie_duration_min"].isna().all())

    def test_within_type_standardized_durations(self) -> None:
        parsed = parse_duration_columns(self.df)
        z_df = compute_within_type_standardized_durations(parsed)
        is_movie = parsed["type"] == "Movie"
        is_tv = parsed["type"] == "TV Show"

        self.assertTrue((z_df.loc[is_tv, "movie_duration_min_z"] == 0.0).all())
        self.assertTrue((z_df.loc[is_movie, "tv_seasons_z"] == 0.0).all())
        self.assertAlmostEqual(float(z_df.loc[is_movie, "movie_duration_min_z"].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(z_df.loc[is_movie, "movie_duration_min_z"].std(ddof=0)), 1.0, places=6)
        self.assertAlmostEqual(float(z_df.loc[is_tv, "tv_seasons_z"].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(z_df.loc[is_tv, "tv_seasons_z"].std(ddof=0)), 1.0, places=6)

    def test_feature_policy_blocks_identifiers_title_date_director(self) -> None:
        res = validate_feature_policy(RECOMMENDED_PRIMARY_FEATURES + CONDITIONAL_ABLATION_FEATURES)
        self.assertTrue(res["valid"])
        self.assertEqual(res["overlap"], [])

        for forbidden in ("show_id", "title", "date_added", "director"):
            with self.assertRaises(ValueError):
                validate_feature_policy(list(RECOMMENDED_PRIMARY_FEATURES) + [forbidden])

    def test_director_investigation_recommends_exclusion(self) -> None:
        info = analyze_director_feature(self.df)
        self.assertEqual(info["decision"], "EXCLUDE")
        self.assertGreater(info["tv_show_not_given_pct"], 90.0)
        self.assertGreater(info["singleton_pct_of_known"], 80.0)

    def test_genre_type_coupling_has_zero_overlap(self) -> None:
        coupling = analyze_genre_type_coupling(self.df)
        self.assertEqual(coupling["total_unique_genres"], 42)
        self.assertEqual(coupling["shared_genres_count"], 0)
        self.assertEqual(coupling["movie_only_genres_count"] + coupling["tv_only_genres_count"], 42)

    def test_rare_category_grouping_preserves_not_given(self) -> None:
        s = pd.Series(["United States"] * 30 + ["Not Given"] * 5 + ["Cyprus", "Iran"])
        grouped = group_rare_categories(s, min_freq=20, preserve_tokens=("Not Given",))
        self.assertEqual(set(grouped.unique()), {"United States", "Not Given", "Other"})
        self.assertEqual(int((grouped == "Other").sum()), 2)
        self.assertEqual(int((grouped == "Not Given").sum()), 5)


class TestMilestone1Artifacts(unittest.TestCase):
    """Verify all required charts, JSON summaries, and Markdown reports exist."""

    def test_outputs_and_reports_exist(self) -> None:
        expected_plots = [
            "content_type_distribution.png",
            "genre_distribution.png",
            "rating_distribution.png",
            "release_year_distribution.png",
            "duration_distribution_by_type.png",
            "missing_value_analysis.png",
            "feature_selection_summary.png",
        ]
        for fname in expected_plots:
            fpath = OUTPUTS_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing plot: {fpath}")
            self.assertGreater(fpath.stat().st_size, 5000, f"Empty/corrupt plot: {fpath}")

        for rname in ("EDA_Report.md", "FEATURE_SELECTION_Report.md", "CLUSTERING_STRATEGY_Report.md"):
            rpath = TASK_DIR / rname
            self.assertTrue(rpath.is_file(), f"Missing report: {rpath}")
            self.assertGreater(rpath.stat().st_size, 1000)

        eda_json = json.loads((OUTPUTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(eda_json["dataset_integrity_verified"])
        self.assertEqual(eda_json["genre_summary"]["unique_individual_genres"], 42)

        fs_json = json.loads((OUTPUTS_DIR / "feature_selection_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(fs_json["dataset_integrity_verified"])
        self.assertTrue(fs_json["policy_validation"]["valid"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
