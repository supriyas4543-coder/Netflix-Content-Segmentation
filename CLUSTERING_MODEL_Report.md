# Clustering Model Development Report — Task 4: Netflix Content Segmentation

## 1. Objective & Scope
Develop and train reproducible unsupervised K-Means models to segment the Netflix catalog (`8,790` titles) into interpretable content groups using [clustering_pipeline.py](clustering_pipeline.py).

- **Read-only Data Source**: `../dataset/Dataset.csv` (`8,790 × 10`, SHA-256: `90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3`).
- **Policy Enforcement**: `validate_feature_policy()` strictly blocks `show_id`, `title`, `date_added`, and `director` from entering any model feature matrix. `title` and `country` (when excluded from features) are used strictly post-hoc for human-readable interpretation.
- **No Supervised Targets**: Zero supervised labels, target encodings, or cluster-derived inputs are used.

---

## 2. Feature Engineering & Safeguards

### 2.1 Feature Blocks & Scaling Rules
1. **`listed_in` (Multi-Label Genres)**: Encoded via `MultiLabelBinarizer` into `42` binary indicators (`20` Movie-only genres, `22` TV Show-only genres; zero cross-type overlap). Tested both raw (`[0, 1]`) and **row-wise L2-normalized** (so 3-genre titles have unit norm `1.0` instead of $\sqrt{3}$).
2. **`rating` (Audience Maturity)**: Encoded via `OneHotEncoder(handle_unknown="ignore")`, comparing all `14` levels vs. rare-category grouping (`min_freq=20` → `12` levels, collapsing `TV-Y7-FV` [6], `NC-17` [3], and `UR` [3] into `"Other"`).
3. **`release_year` (Recency)**: Evaluated `log1p(2021 - release_year)` + `StandardScaler` (`log_age`, range `[-1.96, 3.41]`) versus raw linear `StandardScaler` (`[-10.11, 0.77]`).
4. **`duration` (Type-Separated Numerical Measurements)**:
   - **Type-Stratified Models**: `movie_duration_min` scaled with `StandardScaler` for Movies (`n = 6,126`); `tv_seasons` scaled with `StandardScaler` for TV Shows (`n = 2,664`). `type` is excluded from stratified matrices.
   - **Unified Models**: Split into orthogonal `movie_duration_min_z` (within-Movie z-score, `0.0` for TV Shows) and `tv_seasons_z` (within-TV Show z-score, `0.0` for Movies).
   - **Distance Effect of `0.0` Outside Applicable Type**: Any Movie–Movie pair differs only on `movie_duration_min_z` (zero contribution from `tv_seasons_z`), any TV–TV pair differs only on `tv_seasons_z`, and any Movie–TV pair receives squared duration separation $z_{\text{movie}}^2 + z_{\text{tv}}^2$ without ever equating `90 min` with `2 Seasons`.
5. **`country` (Ablation Block)**: Optional `OneHotEncoder` with `"Not Given"` preserved explicitly and rare countries grouped into `"Other"` (`min_freq=20` → `39` cols; `min_freq=50` → `26` cols).
6. **Binary/One-Hot Scale Safeguard**: Individual binary and one-hot columns are **never** passed through `StandardScaler`, preventing rare categories from inflating Euclidean distances (`93.76×` spike observed in Milestone 1).

---

## 3. Experiments Implemented (15 Configurations × K = 2..10)

| Group | Experiment ID | Scope | Features Included | Dimensions |
|---|---|---|---:|---:|
| **A. Unified** | `A1_unified_genre_only_raw` | Unified (`8,790`) | Genres (raw) | 42 |
| **A. Unified** | `A2_unified_genre_rating` | Unified (`8,790`) | Genres (raw) + Rating (`min_freq=20`) | 54 |
| **A. Unified** | `A3_unified_core` | Unified (`8,790`) | `type` + Genres (raw) + Rating (`g20`) + `log_age` + Duration (`z`) | 58 |
| **A. Unified** | `A4_unified_core_country_g20` | Unified (`8,790`) | Core + `country` (`min_freq=20`) | 97 |
| **B. Stratified** | `B1_movie_stratified_core` | Movie (`6,126`) | Genres (L2) + Rating (`g20`) + `log_age` + Movie minutes (`z`) | 34 |
| **B. Stratified** | `B1b_movie_stratified_raw_genre` | Movie (`6,126`) | Genres (raw) + Rating (`g20`) + `log_age` + Movie minutes (`z`) | 34 |
| **B. Stratified** | `B1c_movie_stratified_core_country_g20` | Movie (`6,126`) | `B1` + `country` (`min_freq=20`) | 64 |
| **B. Stratified** | `B2_tv_stratified_core` | TV Show (`2,664`) | Genres (L2) + Rating (`g20`) + `log_age` + TV seasons (`z`) | 31 |
| **B. Stratified** | `B2b_tv_stratified_raw_genre` | TV Show (`2,664`) | Genres (raw) + Rating (`g20`) + `log_age` + TV seasons (`z`) | 31 |
| **B. Stratified** | `B2c_tv_stratified_core_country_g20` | TV Show (`2,664`) | `B2` + `country` (`min_freq=20`) | 52 |
| **C. Ablations** | `C1_unified_genre_only_l2` | Unified (`8,790`) | Genres (L2-normalized) | 42 |
| **C. Ablations** | `C2_unified_core_l2_genre` | Unified (`8,790`) | `type` + Genres (L2) + Rating (`g20`) + `log_age` + Duration (`z`) | 58 |
| **C. Ablations** | `C3_unified_core_rating_raw14` | Unified (`8,790`) | `A3` with all 14 ungrouped ratings | 60 |
| **C. Ablations** | `C4_unified_core_year_standard` | Unified (`8,790`) | `A3` with linear `StandardScaler` on `release_year` | 58 |
| **C. Ablations** | `C5_unified_core_country_g50` | Unified (`8,790`) | `A3` + `country` (`min_freq=50`) | 84 |

---

## 4. Saved Reusable Models (`models/`)
All selected final models were trained with `KMeans(init="k-means++", n_init=20, max_iter=300, random_state=42)` and saved alongside their fitted `ClusteringFeaturePipeline` and metadata:
- [unified_core_l2_k7.joblib](models/unified_core_l2_k7.joblib) — Primary Unified Model (`C2_unified_core_l2_genre`, `K = 7`)
- [movie_stratified_k7.joblib](models/movie_stratified_k7.joblib) — Primary Movie-Stratified Model (`B1_movie_stratified_core`, `K = 7`)
- [tv_stratified_k5.joblib](models/tv_stratified_k5.joblib) — Primary TV Show-Stratified Model (`B2_tv_stratified_core`, `K = 5`)
- [unified_core_country_k6.joblib](models/unified_core_country_k6.joblib) — Country-Ablation Comparison Model (`A4_unified_core_country_g20`, `K = 6`)
