"""Automated tests for Task 4 Milestone 3: Streamlit Content Segmentation Explorer."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

TASK_DIR = Path(__file__).resolve().parents[1]
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

from data_utils import compute_file_sha256, load_dataset_readonly  # noqa: E402
from explorer_backend import (  # noqa: E402
    DEFAULT_MODEL_KEY,
    MODEL_REGISTRY,
    build_factual_cluster_description,
    check_required_assets_exist,
    compute_visualization_2d_projection,
    generate_factual_insights,
    get_model_profiles,
    get_model_spec,
    load_profiles_summary,
    load_saved_assignments,
    load_saved_model_artifact,
    search_and_filter_titles,
)

EXPECTED_DATASET_SHA256 = "90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3"


class TestExplorerBackendAndModels(unittest.TestCase):
    """Verify saved artifacts, model switching, profiles, search, and error handling."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.profiles_summary = load_profiles_summary()

    def test_default_model_and_all_saved_artifacts_load(self) -> None:
        self.assertEqual(DEFAULT_MODEL_KEY, "unified_core_l2_k7")
        checks = check_required_assets_exist()
        self.assertTrue(all(checks.values()), f"Missing assets: {checks}")

        for key, spec in MODEL_REGISTRY.items():
            art = load_saved_model_artifact(key)
            self.assertEqual(art["metadata"]["k"], spec.expected_k)
            df = load_saved_assignments(key)
            self.assertEqual(len(df), art["metadata"]["n_samples"])
            self.assertEqual(sorted(df["cluster"].unique().tolist()), list(range(spec.expected_k)))

    def test_model_switching_enforces_scope_and_matching_profiles(self) -> None:
        df_u = load_saved_assignments("unified_core_l2_k7")
        df_m = load_saved_assignments("movie_stratified_k7")
        df_t = load_saved_assignments("tv_stratified_k5")

        self.assertEqual(set(df_u["type"].unique()), {"Movie", "TV Show"})
        self.assertEqual(set(df_m["type"].unique()), {"Movie"})
        self.assertEqual(set(df_t["type"].unique()), {"TV Show"})

        for key, spec in MODEL_REGISTRY.items():
            profiles = get_model_profiles(key, self.profiles_summary)
            self.assertEqual(len(profiles), spec.expected_k)
            for p in profiles:
                short_name, detail = build_factual_cluster_description(p)
                self.assertIn(f"C{p['cluster_id']}", short_name)
                self.assertGreater(len(detail), 30)
            insights = generate_factual_insights(key, profiles)
            self.assertGreaterEqual(len(insights), 3)

    def test_repeated_titles_handled_safely_with_show_id(self) -> None:
        df_u = load_saved_assignments("unified_core_l2_k7")

        # Death Note has both a Movie (2017) and a TV Show (2006)
        dn = search_and_filter_titles(df_u, title_query="Death Note")
        self.assertEqual(len(dn), 2)
        self.assertTrue(dn["has_repeated_title"].all())
        self.assertEqual(set(dn["type"]), {"Movie", "TV Show"})
        self.assertEqual(dn["show_id"].nunique(), 2)

        # Consequences has a trailing NBSP variant (s3372 and s6530)
        cons = search_and_filter_titles(df_u, title_query="Consequences")
        self.assertEqual(len(cons), 2)
        self.assertEqual(set(cons["show_id"]), {"s3372", "s6530"})

    def test_search_and_filters_and_empty_results(self) -> None:
        df_u = load_saved_assignments("unified_core_l2_k7")

        res = search_and_filter_titles(
            df_u,
            content_type="Movie",
            cluster_id=2,
            ratings=["TV-14"],
            year_range=(2010, 2015),
        )
        self.assertGreater(len(res), 0)
        self.assertTrue((res["type"] == "Movie").all())
        self.assertTrue((res["cluster"] == 2).all())
        self.assertTrue((res["rating"] == "TV-14").all())
        self.assertTrue(((res["release_year"] >= 2010) & (res["release_year"] <= 2015)).all())

        empty = search_and_filter_titles(df_u, title_query="nonexistent_title_xyz_9999")
        self.assertTrue(empty.empty)

    def test_invalid_model_and_missing_files_handled_gracefully(self) -> None:
        with self.assertRaises(KeyError):
            get_model_spec("nonexistent_model")
        with self.assertRaises(KeyError):
            load_saved_model_artifact("nonexistent_model")
        with self.assertRaises(KeyError):
            load_saved_assignments("nonexistent_model")

        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                load_saved_model_artifact("unified_core_l2_k7", models_dir=Path(tmpdir))
            with self.assertRaises(FileNotFoundError):
                load_saved_assignments("unified_core_l2_k7", outputs_dir=Path(tmpdir))

    def test_2d_projection_and_dataset_sha256_integrity(self) -> None:
        proj_df, var_pct = compute_visualization_2d_projection("tv_stratified_k5")
        self.assertEqual(len(proj_df), 2664)
        self.assertIn("svd_1", proj_df.columns)
        self.assertIn("svd_2", proj_df.columns)
        self.assertGreater(var_pct, 0.0)

        _, dpath, sha = load_dataset_readonly()
        self.assertEqual(sha, EXPECTED_DATASET_SHA256)
        self.assertEqual(compute_file_sha256(dpath), EXPECTED_DATASET_SHA256)


class TestStreamlitAppSmoke(unittest.TestCase):
    """Smoke-test Streamlit app rendering and model switching via AppTest."""

    def test_app_renders_and_switches_models(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(TASK_DIR / "app.py"), default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"App raised exception on initial load: {at.exception}")
        self.assertEqual(len(at.error), 0)

        # Verify default unified model title & metrics render
        self.assertTrue(any("Netflix Content Segmentation Explorer" in t.value for t in at.title))

        # Switch model across all three primary models and verify zero errors
        for model_key in ("movie_stratified_k7", "tv_stratified_k5", "unified_core_l2_k7"):
            at.sidebar.selectbox[0].select(model_key).run()
            self.assertFalse(at.exception, f"Exception switching to {model_key}: {at.exception}")
            self.assertEqual(len(at.error), 0)

        # Exercise all navigation pages
        for page in ("Cluster Explorer", "Title Explorer", "Visual Analytics", "Methodology"):
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception, f"Exception on page {page}: {at.exception}")
            self.assertEqual(len(at.error), 0)

        # Search repeated title in Title Explorer
        at.sidebar.radio[0].set_value("Title Explorer").run()
        at.text_input[0].set_value("Death Note").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)

    def test_dark_theme_config_and_contrast_safeguards(self) -> None:
        config_path = TASK_DIR / ".streamlit" / "config.toml"
        self.assertTrue(config_path.is_file(), "Missing .streamlit/config.toml")
        config_text = config_path.read_text(encoding="utf-8")
        self.assertIn('base = "dark"', config_text)
        self.assertIn('backgroundColor = "#0E1117"', config_text)

        app_source = (TASK_DIR / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("#f8f9fb", app_source.lower())
        self.assertNotIn("#221f1f", app_source.lower())
        self.assertIn("#161B22", app_source)
        self.assertIn("_style_dark_chart", app_source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
