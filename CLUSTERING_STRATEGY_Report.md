# Clustering Preparation & Strategy Report — Task 4: Netflix Content Segmentation

## 1. Recommended Feature Matrix & Preprocessing Pipeline
Based on Milestone 1 inspection and quantitative representation analysis (without fitting clustering models yet), the recommended preprocessing architecture uses a **ColumnTransformer** over the validated primary feature set:

1. **Continuous Features (`3` dims)**:
   - `release_year`: Scaled numeric feature (see Section 2 on handling pre-1980 skew).
   - `movie_duration_min_z`: Within-Movie z-score of runtime in minutes (`0.0` for TV Shows).
   - `tv_seasons_z`: Within-TV-Show z-score of season count (`0.0` for Movies).
2. **Content Type (`1` dim)**:
   - `type`: Binary indicator (`Movie=1`, `TV Show=0`).
3. **Multi-Label Genres (`42` dims)**:
   - `listed_in`: `MultiLabelBinarizer` across the 42 individual genres (average 2.195 active genres per title).
4. **Maturity Rating (`12`–`14` dims)**:
   - `rating`: `OneHotEncoder(handle_unknown="ignore")` after optional rare grouping (`min_freq=20` → 12 columns).
5. **Country (`26`–`39` dims, Ablation Candidate)**:
   - `country`: `OneHotEncoder` with `"Not Given"` preserved explicitly and rare countries grouped into `"Other"` (`min_freq=20` → 39 cols, or `min_freq=50` → 26 cols).

---

## 2. Scaling Evaluation (`StandardScaler` vs `RobustScaler` vs Binary Scaling)

### 2.1 Never Apply `StandardScaler` to Sparse / Rare One-Hot Columns
In K-Means, squared Euclidean distance weights each feature by its empirical variance. Quantitative measurement on this dataset shows what happens if `StandardScaler` is blindly applied across all columns (including full `country`):
- **Variance Explosion on Rare Categories**: Standardizing a binary indicator with prevalence $p$ divides by $\sqrt{p(1-p)}$. For a singleton country ($n = 1 / 8,790$), a single occurrence jumps from `1.0` to **`93.76`**!
- **Feature-Block Dominance Shift**:
  - *With unscaled binaries + standardized continuous features (Core)*: Continuous Year+Duration = **40.98%** of total variance, Genres (42d) = **38.69%**, Rating (14d) = **16.01%**, Type (1d) = **4.33%**.
  - *With unscaled binaries + full Country (86d)*: Continuous = **34.99%**, Genres = **33.03%**, Country = **14.62%**, Rating = **13.67%**, Type = **3.69%**.
  - *With `StandardScaler` applied to ALL columns (including full Country)*: **Country explodes to 59.31%**, while Continuous Year+Duration collapses to **1.38%** and Type collapses to **0.69%**!
- **Recommendation**: Scale **only continuous numerical features** (`release_year`, `movie_duration_min`, `tv_seasons`). Keep binary/one-hot/multi-hot features in `[0, 1]` (or apply explicit block-level L2 normalization / scaling weights so each conceptual block—genres, metadata, country—has controlled influence).

### 2.2 `StandardScaler` vs `RobustScaler` on `release_year`
- `release_year` spans `1925–2021` with `median = 2017` and a narrow `IQR = 6` (`2013–2019`).
- Under `StandardScaler` ($\mu = 2014.18, \sigma = 8.83$), `1925` maps to **`-10.11`** (`[ -10.11, 0.77 ]`).
- Under `RobustScaler` (dividing by `IQR = 6`), `1925` maps even further to **`-15.33`** (`[ -15.33, 0.67 ]`) because the IQR is unusually tight!
- **Recommendation**: Use `StandardScaler` as the baseline for continuous features, and evaluate **age-compression (`log1p(2021 - release_year)`) + `StandardScaler`** (which compresses the standardized range to `[-1.96, 3.41]`) or lower-tail winsorization (e.g., clipping at `1980`) in Milestone 2 to prevent 1925–1979 titles from acting as extreme Euclidean outliers.

---

## 3. Sparse vs. Dense Representations & Dimensionality Risks

| Feature Configuration | Dimensions | Matrix Sparsity | Dense `float64` Size | Sparse CSR Size | Recommendation |
|---|---:|---:|---:|---:|---|
| Core Baseline (`type` + `genres_42` + `rating_12` + `cont_3`) | **58** | 90.52% | 3,982.97 KB (~3.9 MB) | 600.68 KB | Dense or Sparse both fast (`< 4 MB`) |
| Core + `country` (`min_freq=50`) | **84** | — | ~5.6 MB | ~680 KB | Dense or Sparse |
| Core + `country` (`min_freq=20`) | **97** | 93.30% | 6,661.17 KB (~6.5 MB) | 703.69 KB | **CSR Sparse preferred** (9.5× smaller) |
| Core + Full `country` (86) | **146** | >95% | ~9.8 MB | ~750 KB | Avoid ungrouped; high rare-category risk |
| Core + Full `country` + `director` | **4,674** | >99% | >315 MB | ~890 KB | **Rejected** (curse of dimensionality) |

- **High-Dimensional Feature Risks in K-Means**:
  - Even at 58–97 dimensions, >90% of entries are zero. In high-dimensional sparse binary spaces, Euclidean distances concentrate (curse of dimensionality), making cluster boundaries fuzzy if uninformative rare indicators are included.
  - Scikit-learn's `KMeans` supports `scipy.sparse.csr_matrix` directly (reducing memory by ~6.6×–9.5×), while dense arrays (~4–6.5 MB) remain small enough for SVD/PCA dimensionality reduction or silhouette evaluation if needed.
  - **Recommended Mitigation**: Keep dimensionality compact (`58`–`97` dims via rare-category grouping), avoid `director`, and test **TruncatedSVD / PCA** only as an experimental comparison against the interpretable unreduced feature space.

---

## 4. Recommended Ablation Experiments for Milestone 2

Because **Movies (20 genres)** and **TV Shows (22 genres)** share **0 genres**, have **incompatible duration units**, and largely separate on **MPAA vs TV ratings**, a unified K-Means model will naturally gravitate toward splitting Movies vs TV Shows first. Milestone 2 should therefore evaluate structured ablations:

1. **Ablation 1 — Unified vs. Type-Stratified Clustering**:
   - *Unified K-Means* across all 8,790 titles (`type` + `listed_in` + `rating` + `release_year` + `movie_duration_min_z` + `tv_seasons_z`).
   - *Stratified K-Means*: Separate models for **Movies (6,126)** (using `movie_duration_min`, 20 Movie genres, Movie ratings) and **TV Shows (2,664)** (using `tv_seasons`, 22 TV genres, TV ratings). This eliminates structural type dominance and allows finer segmentation within Movies and within TV Shows.
2. **Ablation 2 — Feature-Group Contribution (`genre` vs `rating` vs `country` vs `metadata`)**:
   - *Config A*: Genre-only (`listed_in`, 42d) — tests pure thematic segmentation.
   - *Config B*: Genre + Maturity (`listed_in` + `rating`) — tests thematic + audience-tier segmentation.
   - *Config C*: Core (`type` + `listed_in` + `rating` + `release_year` + split `duration`) — primary recommended feature set.
   - *Config D*: Core + Rare-Grouped `country` (`min_freq=20` or `50`) — tests whether regional production hubs form meaningful segments without overwhelming genres.
3. **Ablation 3 — Block Weighting / Scaling**:
   - Compare unscaled binary blocks (`[0, 1]`) vs L2-normalized blocks (`genre` L2-normalized per row so 3-genre titles do not have $3\times$ larger squared norm than 1-genre titles!) vs `log1p(age)` release-year transform.

---

## 5. Key Limitations & Risks
1. **Multi-label Norm Bias**: Titles with 3 genres have squared Euclidean norm `3.0` in the genre block vs `1.0` for 1-genre titles; row-wise L2 normalization of the genre block should be tested in Milestone 2.
2. **Duplicate & Re-ingested Titles**: The 4 exact/whitespace duplicates (`15-Aug`, `22-Jul`, `9-Feb`, `Consequences`) and 3 near-duplicate re-ingestions (`Love in a Puff`, `Sin senos sí hay paraíso`, `Esperando la carroza`) slightly double-weight those 7 works unless deduplicated in preprocessing.
3. **Euclidean Assumption on Mixed Data**: K-Means assumes spherical, equal-variance clusters under Euclidean distance; mixed continuous + binary/one-hot features may exhibit elongated or overlapping clusters, making Silhouette Score, Calinski-Harabasz, Davies-Bouldin, and cluster stability checks essential in Milestone 2.
4. **Excluded Context**: `date_added` and `director` are excluded from clustering inputs to prevent platform-schedule artifacts and structural missingness leakage, so clusters reflect intrinsic catalog content attributes rather than release rollout timing or director filmography.
