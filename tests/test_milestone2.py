"""Automated unit & integration tests for Task 4 Milestone 2 clustering pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from clustering_pipeline import (  # noqa: E402
    MODELS_DIR,
    ClusteringFeaturePipeline,
    ExperimentConfig,
    get_milestone2_experiments,
    load_clustering_artifact,
    save_clustering_artifact,
    train_kmeans_model,
)
from data_utils import OUTPUTS_DIR, compute_file_sha256, load_dataset_readonly  # noqa: E402

EXPECTED_DATASET_SHA256 = "90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3"


class TestClusteringPipelineAndSafeguards(unittest.TestCase):
    """Verify feature policy, duration separation, encoding dimensions, and non-leakage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df, cls.dataset_path, cls.sha256 = load_dataset_readonly()
        cls.exps = {cfg.name: cfg for cfg in get_milestone2_experiments()}

    def test_dataset_sha256_integrity(self) -> None:
        self.assertEqual(self.sha256, EXPECTED_DATASET_SHA256)
        self.assertEqual(compute_file_sha256(self.dataset_path), EXPECTED_DATASET_SHA256)

    def test_feature_policy_and_stratified_type_exclusion(self) -> None:
        for cfg in self.exps.values():
            used = cfg.source_columns_used()
            for forbidden in ("show_id", "title", "date_added", "director"):
                self.assertNotIn(forbidden, used)
            if cfg.scope in ("movie", "tv_show"):
                self.assertFalse(cfg.include_type)
                self.assertNotIn("type", used)

        bad_cfg = ExperimentConfig(name="bad_strat", description="invalid", scope="movie", include_type=True)
        with self.assertRaises(ValueError):
            ClusteringFeaturePipeline(bad_cfg).fit_transform(self.df)

    def test_titles_and_identifiers_have_zero_effect_on_feature_matrix(self) -> None:
        cfg = self.exps["C2_unified_core_l2_genre"]
        pipe = ClusteringFeaturePipeline(cfg)
        X_orig = pipe.fit_transform(self.df)

        # Ensure no title or show_id strings appear in feature names
        for fname in pipe.feature_names_:
            self.assertNotIn("show_id", fname)
            self.assertNotIn("title", fname)
            self.assertNotIn("director", fname)
            self.assertNotIn("date_added", fname)

        # Perturb show_id, title, director, date_added; transformed matrix must be identical
        perturbed = self.df.copy()
        perturbed["show_id"] = "perturbed_" + perturbed["show_id"]
        perturbed["title"] = "Fake Title " + perturbed.index.astype(str)
        perturbed["director"] = "Fake Director"
        perturbed["date_added"] = "1/1/2000"
        X_pert = pipe.transform(perturbed)
        self.assertEqual((X_orig - X_pert).nnz, 0)

    def test_movie_and_tv_duration_separation_and_bounds(self) -> None:
        # Unified scope: orthogonal within-type duration axes
        u_pipe = ClusteringFeaturePipeline(self.exps["C2_unified_core_l2_genre"])
        X_u = u_pipe.fit_transform(self.df).toarray()
        d_start, d_end = u_pipe.block_slices_["duration"]
        self.assertEqual(d_end - d_start, 2)
        is_movie = (self.df["type"] == "Movie").to_numpy()
        is_tv = (self.df["type"] == "TV Show").to_numpy()
        self.assertTrue(np.all(X_u[is_tv, d_start] == 0.0))
        self.assertTrue(np.all(X_u[is_movie, d_start + 1] == 0.0))

        # Movie-stratified: 1 duration col; TV-stratified: 1 duration col
        m_pipe = ClusteringFeaturePipeline(self.exps["B1_movie_stratified_core"])
        X_m = m_pipe.fit_transform(self.df)
        self.assertEqual(X_m.shape, (6126, 34))
        self.assertIn("movie_duration_min_z", m_pipe.feature_names_)
        self.assertNotIn("tv_seasons_z", m_pipe.feature_names_)

        t_pipe = ClusteringFeaturePipeline(self.exps["B2_tv_stratified_core"])
        X_t = t_pipe.fit_transform(self.df)
        self.assertEqual(X_t.shape, (2664, 31))
        self.assertIn("tv_seasons_z", t_pipe.feature_names_)
        self.assertNotIn("movie_duration_min_z", t_pipe.feature_names_)

    def test_binary_and_onehot_columns_remain_unscaled_0_to_1(self) -> None:
        pipe = ClusteringFeaturePipeline(self.exps["A4_unified_core_country_g20"])
        X = pipe.fit_transform(self.df).toarray()
        for block_key in ("type", "genres", "rating", "country"):
            s, e = pipe.block_slices_[block_key]
            block = X[:, s:e]
            self.assertGreaterEqual(float(block.min()), 0.0)
            self.assertLessEqual(float(block.max()), 1.0)


class TestReproducibilityAndModelPersistence(unittest.TestCase):
    """Verify K-Means determinism, valid labels, and model save/load round-trip."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df, _, _ = load_dataset_readonly()
        cls.cfg = next(c for c in get_milestone2_experiments() if c.name == "B2_tv_stratified_core")

    def test_fixed_seed_reproducibility_and_valid_labels(self) -> None:
        pipe = ClusteringFeaturePipeline(self.cfg)
        X = pipe.fit_transform(self.df)
        m1 = train_kmeans_model(X, n_clusters=5, random_state=42, n_init=20)
        m2 = train_kmeans_model(X, n_clusters=5, random_state=42, n_init=20)

        self.assertTrue(np.array_equal(m1.labels_, m2.labels_))
        self.assertEqual(set(np.unique(m1.labels_)), {0, 1, 2, 3, 4})
        self.assertEqual(len(m1.labels_), 2664)

    def test_save_and_load_clustering_artifact_roundtrip(self) -> None:
        pipe = ClusteringFeaturePipeline(self.cfg)
        X = pipe.fit_transform(self.df)
        model = train_kmeans_model(X, n_clusters=5, random_state=42, n_init=10)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = save_clustering_artifact(
                "tmp_tv_test",
                pipe,
                model,
                {"k": 5},
                models_dir=Path(tmpdir),
            )
            loaded = load_clustering_artifact(saved_path)
            sample_tv = self.df[self.df["type"] == "TV Show"].head(10)
            X_sample = loaded["pipeline"].transform(sample_tv)
            preds = loaded["model"].predict(X_sample)
            self.assertEqual(len(preds), 10)
            self.assertTrue(np.array_equal(preds, model.labels_[:10]))


class TestMilestone2OutputsAndScope(unittest.TestCase):
    """Verify saved models, metric tables, profiles, charts, and scope constraints."""

    def test_saved_models_and_outputs_exist(self) -> None:
        expected_models = [
            "unified_core_l2_k7.joblib",
            "movie_stratified_k7.joblib",
            "tv_stratified_k5.joblib",
            "unified_core_country_k6.joblib",
        ]
        for mname in expected_models:
            mpath = MODELS_DIR / mname
            self.assertTrue(mpath.is_file(), f"Missing model artifact: {mpath}")
            loaded = load_clustering_artifact(mpath)
            self.assertIn("model", loaded)
            self.assertIn("pipeline", loaded)
            self.assertIn("metadata", loaded)

        metrics_df = pd.read_csv(OUTPUTS_DIR / "clustering_experiment_metrics.csv")
        self.assertEqual(len(metrics_df), 135)

        profiles_json = json.loads((OUTPUTS_DIR / "cluster_profiles_summary.json").read_text(encoding="utf-8"))
        self.assertTrue(profiles_json["dataset_integrity_verified"])
        self.assertEqual(profiles_json["dataset_sha256"], EXPECTED_DATASET_SHA256)
        self.assertEqual(len(profiles_json["selected_models"]), 4)

        expected_plots = [
            "unified_elbow_and_metrics.png",
            "stratified_elbow_and_metrics.png",
            "representation_ablation_comparison.png",
            "cluster_size_distributions.png",
            "unified_cluster_composition.png",
            "cluster_profiles_heatmap.png",
            "cluster_pca_svd_projection.png",
        ]
        for pname in expected_plots:
            ppath = OUTPUTS_DIR / pname
            self.assertTrue(ppath.is_file(), f"Missing plot: {ppath}")
            self.assertGreater(ppath.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
