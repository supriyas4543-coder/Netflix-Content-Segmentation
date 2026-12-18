# Netflix-Content-Segmentation

Unsupervised K-Means clustering analysis and interactive Streamlit Explorer for segmenting the Netflix catalog (`8,790` titles across `6,126` Movies and `2,664` TV Shows) using leakage-free structured metadata and type-aware feature engineering.

---

## 1. Project Overview & Objectives

- **Objective**: Segment Netflix catalog titles into interpretable, reproducible clusters using K-Means without supervised targets, identifier leakage, or title memorization.
- **Milestones Implemented**:
  1. **Exploratory Data Analysis & Feature Selection**: Schema/missingness audit, duplicate/repeated-title inspection, genre-type coupling check, and scaling analysis (`eda.py`, `feature_selection.py`).
  2. **Unsupervised K-Means Modeling & Ablation Evaluation**: `15` feature-representation experiments evaluated across `K = 2..10` (`135` runs) and `3` random seeds (`42`, `123`, `2026`), saving `4` compact `.joblib` pipelines (`clustering_pipeline.py`, `evaluate_clustering.py`, `cluster_analysis.py`).
  3. **Interactive Streamlit Explorer**: Multi-page dark-themed dashboard for inspecting clusters, searching/disambiguating titles, and visualizing 2D `TruncatedSVD` projections (`app.py`, `explorer_backend.py`).

---

## 2. Key Features

- **Strict Anti-Leakage Governance**: `validate_feature_policy()` blocks `show_id`, `title`, `date_added`, and `director` from all clustering feature matrices (`title` and `country`, when excluded from model inputs, are used strictly post-hoc for human-readable summaries).
- **Physical Duration Separation**: Movies (`3–312 min`) and TV Shows (`1–17 Seasons`) are never merged onto one raw axis. Stratified models standardize `movie_duration_min` or `tv_seasons` within scope; unified models use orthogonal within-type z-scores (`0.0` outside the applicable type).
- **Unscaled Binary/One-Hot Protection**: `StandardScaler` is applied only to continuous variables (`release_year_log_age`, within-type durations), preventing variance explosion on rare categories.
- **Interactive Streamlit Explorer (`app.py`)**:
  - Switch cleanly across `unified_core_l2_k7` (default), `movie_stratified_k7`, `tv_stratified_k5`, and `unified_core_country_k6`.
  - **Overview**, **Cluster Explorer**, **Title Explorer** (with repeated-title `show_id` disambiguation), **Visual Analytics** (Altair charts + visualization-only 2D `TruncatedSVD` scatter), and **Methodology** tabs.

---

## 3. K-Means Methodology & Feature Engineering

- **Dataset**: `8,790` rows × `10` columns (`0` explicit `NaN`s; hidden `"Not Given"` placeholders in `director` `29.44%` and `country` `3.27%`).
- **Approved Feature Blocks**:
  - `listed_in`: `MultiLabelBinarizer` across `42` unique genres (`20` Movie-only, `22` TV-only, zero cross-type overlap), using **row-wise L2 normalization** in primary models so multi-genre titles do not dominate Euclidean distance.
  - `rating`: `OneHotEncoder` with rare-category grouping (`min_freq=20` → `12` columns, folding `TV-Y7-FV` [6], `NC-17` [3], and `UR` [3] into `"Other"`).
  - `release_year`: `log1p(2021 - release_year)` + `StandardScaler` (`log_age`) so pre-1980 classics do not create extreme linear z-score outliers (`z = -10.11` for `1925`).
  - `duration`: Type-separated `movie_duration_min_z` and `tv_seasons_z`.
  - `type`: Binary indicator in unified models; excluded in type-stratified models.
  - `country`: Excluded from primary models after ablation showed consistent metric degradation; retained as a rare-grouped (`min_freq=20`) comparison model (`unified_core_country_k6`) and for post-hoc geographic profiling.
- **Training Configuration**: `KMeans(init="k-means++", n_init=20, max_iter=300, random_state=42)`.

---

## 4. Saved Model Configurations & Evaluation Results

All four selected `.joblib` pipelines (`16 KB`–`48 KB` each) live in `models/` and are loaded read-only by the Streamlit Explorer:

| Saved Model Artifact | Experiment | Scope (`N`) | Dims | `K` | Inertia | Full Silhouette | Davies-Bouldin | Calinski-Harabasz | Min Seed ARI | Cluster Size Range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `unified_core_l2_k7.joblib` | `C2_unified_core_l2_genre` | Unified (`8,790`) | 58 | **7** | 18,999.77 | **0.1464** | **1.7513** | 1,152.61 | **0.9959** | `233` (2.65%) – `2,643` (30.07%) |
| `movie_stratified_k7.joblib` | `B1_movie_stratified_core` | Movie (`6,126`) | 34 | **7** | 11,248.64 | **0.1632** | **1.8219** | 964.20 | **0.9920** | `575` (9.39%) – `1,296` (21.16%) |
| `tv_stratified_k5.joblib` | `B2_tv_stratified_core` | TV Show (`2,664`) | 31 | **5** | 5,009.20 | **0.1857** | **1.6793** | 572.82 | **0.9985** | `227` (8.52%) – `707` (26.54%) |
| `unified_core_country_k6.joblib` | `A4_unified_core_country_g20` | Unified + Country (`8,790`) | 97 | **6** | 34,396.22 | **0.1174** | **2.0757** | 809.34 | **0.9488** | `245` (2.79%) – `2,292` (26.08%) |

---

## 5. Setup, Dataset Placement & Execution

### Standalone Workflow (From a Fresh Clone)
Because raw dataset rows and title-level assignment CSVs (`outputs/cluster_assignments_*.csv`) are intentionally excluded from Git, follow these steps after cloning:

1. **Clone the repository and enter the project directory**:
   ```bash
   git clone <your-repo-url>
   cd Netflix-Content-Segmentation
   ```
2. **Create a Python 3.14.2 virtual environment and install dependencies from `requirements.txt`**:
   ```bash
   python -m venv .venv

   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. **Download the original Netflix dataset and place it at `dataset/Dataset.csv`**:
   Download the Netflix Movies and TV Shows dataset (`8,790` rows × `10` columns) and save it inside a project-local `dataset/` folder (git-ignored):
   ```text
   Netflix-Content-Segmentation/
   └── dataset/
       └── Dataset.csv
   ```
   (`data_utils.py` checks `../../dataset/Dataset.csv`, `../dataset/Dataset.csv`, and `./dataset/Dataset.csv` automatically in read-only mode.)

   Verify the file's SHA-256 checksum before running:
   ```powershell
   # Windows PowerShell
   (Get-FileHash .\dataset\Dataset.csv -Algorithm SHA256).Hash
   # Expected: 90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3
   ```
   ```bash
   # Linux / macOS
   sha256sum ./dataset/Dataset.csv
   # Expected: 90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3
   ```
4. **Generate the local cluster assignment CSVs**:
   ```bash
   python cluster_analysis.py
   ```
   `outputs/cluster_assignments_*.csv` contain title-level catalog fields (`show_id`, `title`, etc.) and are generated locally rather than tracked in Git. Running `cluster_analysis.py` regenerates all four assignment CSVs (`cluster_assignments_unified_core_l2_k7.csv`, `cluster_assignments_movie_stratified_k7.csv`, `cluster_assignments_tv_stratified_k5.csv`, `cluster_assignments_unified_core_country_k6.csv`) along with `outputs/cluster_profiles_summary.json` (also required at runtime by the app), the four cluster PNG charts, and deterministic `models/*.joblib` artifacts (re-fitting K-Means with `random_state=42, n_init=20`).
5. **Launch the Streamlit Explorer**:
   ```bash
   streamlit run app.py
   ```

### Run Automated Tests (`27` Tests)
*(Requires `dataset/Dataset.csv` and the locally generated `outputs/cluster_assignments_*.csv` files from Step 4.)*
```bash
python -m unittest discover -s tests -v
```

### Re-run Remaining Analysis & Grid-Search Pipelines (Optional)
```bash
python eda.py
python feature_selection.py
python evaluate_clustering.py
```

---

## 6. Project Structure

```text
.
├── .gitignore
├── .streamlit/
│   └── config.toml                        # Dark theme configuration
├── requirements.txt                       # Pinned Python 3.14.2 dependencies
├── README.md
├── app.py                                 # Streamlit Content Segmentation Explorer
├── explorer_backend.py                    # Read-only artifact loading, search & SVD projection
├── data_utils.py                          # Portable read-only dataset loader & SHA-256 check
├── eda.py                                 # Milestone 1 EDA script
├── feature_selection.py                   # Milestone 1 feature policy & scaling analysis
├── clustering_pipeline.py                 # Milestone 2 feature builder & K-Means trainer
├── evaluate_clustering.py                 # Milestone 2 K=2..10 & multi-seed stability grid
├── cluster_analysis.py                    # Milestone 2 model persistence, profiling & plots
├── models/
│   ├── unified_core_l2_k7.joblib
│   ├── movie_stratified_k7.joblib
│   ├── tv_stratified_k5.joblib
│   └── unified_core_country_k6.joblib
├── outputs/                               # PNG plots, metrics CSV/JSON & profiles (cluster_assignments_*.csv git-ignored)
├── tests/
│   ├── test_milestone1.py                 # 11 tests (dataset integrity, duration split, policy)
│   ├── test_milestone2.py                 # 8 tests (pipeline, determinism, saved models)
│   └── test_milestone3.py                 # 8 tests (backend, search, AppTest UI & theme checks)
└── *_Report.md                            # EDA, Feature Selection, Strategy, Model, Eval, Interp, App reports
```

---

## 7. Limitations & Reproducibility

- **Geometric Partitions, Not Ground-Truth Categories**: Cluster assignments reflect Euclidean distance over the selected catalog attributes (`listed_in`, `rating`, `release_year`, `duration`) rather than definitive editorial genres, audience preference, or business success.
- **Modest Silhouette Scores (`0.146–0.186`)**: Expected in sparse multi-label genre and one-hot rating spaces where titles overlap across multiple categories.
- **Mixed-Feature Euclidean Influence**: One-hot `rating` vectors and standardized `release_year_log_age` create strong rating-pure and release-era boundaries alongside genre themes.
- **Duplicate Titles**: `7` confirmed duplicate/re-ingested titles remain in the catalog data (`< 0.1%` weight) and are surfaced explicitly with `show_id` in the Title Explorer rather than silently dropped.
- **Deterministic Reproducibility**: All K-Means runs use `random_state=42` (`n_init=20`), `TruncatedSVD` projections use `random_state=42`, and `test_milestone1.py`–`test_milestone3.py` verify end-to-end determinism and SHA-256 dataset integrity.
