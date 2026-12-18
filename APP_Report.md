# Application Report — Task 4: Netflix Content Segmentation Explorer

## 1. Architecture Overview
The Milestone 3 Streamlit application separates pure data/model/query logic from UI rendering:
- **`explorer_backend.py`**: Read-only artifact loader, `MODEL_REGISTRY`, factual cluster description builder, title search/filtering with repeated-title disambiguation, visualization-only 2D `TruncatedSVD` projection, and automated profile insight generator.
- **`app.py`**: Responsive Streamlit dashboard with sidebar model/navigation controls, `@st.cache_resource` model caching, and `@st.cache_data` artifact caching.

Zero model training occurs at application startup or during user interactions; all predictions, assignments, and profiles come strictly from pre-trained Milestone 2 artifacts (`models/*.joblib`, `outputs/cluster_assignments_*.csv`, `outputs/cluster_profiles_summary.json`, and `outputs/clustering_experiment_metrics.csv`).

---

## 2. Selectable Pre-Trained Models
Users switch cleanly between models in the sidebar without mixing cluster IDs across scopes:
1. **`unified_core_l2_k7`** *(Default)* — Unified Clustering across all `8,790` titles (`58` features, `K = 7`, full silhouette `0.1464`, min seed ARI `0.9959`).
2. **`movie_stratified_k7`** — Movie-Only Type-Stratified Clustering (`6,126` Movies, `34` features, `K = 7`, full silhouette `0.1632`, min seed ARI `0.9920`).
3. **`tv_stratified_k5`** — TV Show-Only Type-Stratified Clustering (`2,664` TV Shows, `31` features, `K = 5`, full silhouette `0.1857`, min seed ARI `0.9985`).
4. **`unified_core_country_k6`** *(Optional Comparison)* — Unified + Rare-Grouped Country Ablation (`8,790` titles, `97` features, `K = 6`, full silhouette `0.1174`).

---

## 3. Dashboard Views & Implemented Features
1. **Overview**:
   - Metric cards showing scoped title count, cluster count (`K`), Movie/TV Show breakdown, full-dataset silhouette score, and minimum multi-seed ARI.
   - Interactive Altair cluster-size bar chart, factual methodology summary, cluster summary directory table, and automated insights derived directly from `cluster_profiles_summary.json`.
2. **Cluster Explorer**:
   - Interactive cluster selector (`C0..C{K-1}`) displaying factual profile summaries, size/share/year/duration metrics, dominant genres, audience ratings, country distribution (marked post-hoc when excluded from model inputs), Movie/TV composition (unified models), centroid-nearest representative titles, and an expandable table of cluster members.
3. **Title Explorer**:
   - Case-insensitive, whitespace-normalized `title` search paired with content-type filtering (locked automatically for stratified models), cluster filter, rating multiselect, and release-year range slider.
   - Safely flags repeated/near-duplicate titles (e.g., `Death Note` vs `DEATH NOTE`, `Consequences` vs `Consequences\xa0`, `Esperando la carroza`) and displays `show_id` for disambiguation without ever exposing `title` or `show_id` to model feature pipelines.
   - Gracefully reports empty matches and includes a single-title inspector linking each title to its assigned cluster description.
4. **Visual Analytics**:
   - Interactive Altair charts for cluster sizes, Movie vs. TV Show composition, genre prevalence heatmap, audience rating distribution, release-year boxplots, and type-separated duration boxplots (Movie minutes vs. TV Show seasons).
   - Interactive 2D `TruncatedSVD` scatter projection with rich hover tooltips, explicitly labeled as **visualization-only** (not used for training).
   - Expandable static gallery reusing Milestone 1 & 2 PNG charts.
5. **Methodology**:
   - Documents strict exclusions (`show_id`, `title`, `date_added`, `director`), duration unit separation, unscaled binary/one-hot protection, selected-model comparison metrics, full `K = 2..10` experiment grid, honest methodological limitations, and an inline Markdown report viewer.

---

## 4. Technical Safeguards & Error Handling
- Missing model artifacts, missing CSV/JSON outputs, or invalid `model_key` selections raise explicit errors caught cleanly in the UI (`st.error`) and verified in `tests/test_milestone3.py`.
- Read-only original dataset integrity (`../dataset/Dataset.csv`, SHA-256 `90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3`) is preserved and verified across tests.
