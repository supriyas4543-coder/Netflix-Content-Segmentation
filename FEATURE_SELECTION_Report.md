# Feature Selection Report — Task 4: Netflix Content Segmentation

## 1. Objective & Governance Policy
Identify meaningful, non-leaking numerical and categorical features for unsupervised K-Means content segmentation without using supervised target labels or classification outputs.

- **Strict Exclusions Enforced**: `show_id`, `title`, `date_added`, `director`
- **Primary Clustering Feature Set**: `type`, `listed_in`, `rating`, `release_year`, `movie_duration_min`, `tv_seasons`
- **Conditional / Ablation Feature**: `country` (rare-grouped)

![Feature Selection Summary](outputs/feature_selection_summary.png)

---

## 2. Candidate Feature Evaluation

| Feature | Raw Type | Cardinality | Missing / Placeholder | Decision | Planned Transformation | Key Finding / Risk |
|---|---|---:|---:|---|---|---|
| `type` | `str` | 2 | 0.00% | **INCLUDE (Core / Stratification Key)** | Binary indicator (`Movie=1`, `TV Show=0`) | Deterministic boundary with duration & genres |
| `listed_in` | `str` | 42 genres (513 combos) | 0.00% | **INCLUDE (Core)** | `MultiLabelBinarizer` (42 binary cols) | Zero overlap between Movie (20) & TV (22) genres |
| `rating` | `str` | 14 | 0.00% | **INCLUDE (Core)** | `OneHotEncoder` (14 levels, or group `<20` → 12 levels) | Captures audience maturity; 3 rare levels (`NC-17`, `UR`, `TV-Y7-FV`) |
| `release_year` | `int64` | 74 (1925–2021) | 0.00% | **INCLUDE (Core)** | Scaled numeric (`StandardScaler` / winsorized or log-age) | Left-skewed; 1925 hits `z = -10.11` under `StandardScaler` |
| `duration` | `str` | 220 | 0.00% | **INCLUDE (Split Engineered)** | Split into `movie_duration_min` & `tv_seasons` (within-type z-score, `0.0` outside type) | **Never** merge minutes and seasons into one column |
| `country` | `str` | 86 | 3.27% (`Not Given`) | **INCLUDE (Ablation / Rare-Grouped)** | `OneHotEncoder` with rare grouping (`min_freq=20` → 39 cols, or `min_freq=50` → 26 cols) | 42 countries have `<10` titles; 18 singletons; test +/- in ablation |

---

## 3. Separate Investigation of `director`
`director` was evaluated independently due to extreme cardinality and missingness:
- **High Missingness**: **2,588 / 8,790 (29.44%)** rows contain `"Not Given"`.
- **Structural Bias (NMAR)**: Missingness is **90.65%** for TV Shows (`2,415 / 2,664`) versus only **2.82%** for Movies (`173 / 6,126`). Including a `"Not Given"` indicator or one-hot encoding `director` leaks `type` rather than measuring director style.
- **Extreme Cardinality & Long Tail**: **4,528** unique values (**4,527** known directors), of whom **3,659 (80.83%)** appear on only **1** title and only **96** directors appear on `>= 5` titles.
- **Dimensionality & Memory Impact**: Adding `director` expands the feature matrix to **4,674** dimensions (~**303.66 MB** dense `float64` for `director` alone) where 80.83% of director columns are singletons that isolate single titles into noise clusters.
- **Decision**: **EXCLUDE** `director` from clustering. It may optionally be inspected post-hoc when profiling clusters.

---

## 4. Excluded Fields Verification

| Column | Exclusion Reason | Quantitative Justification |
|---|---|---|
| `show_id` | **Identifier** | 8,790 unique arbitrary IDs (`s1`..`s8807`); carries zero intrinsic content semantics. |
| `title` | **Memorization Risk** | 8,781 unique normalized strings across 8,790 rows; text/OHE memorizes individual titles and creates duplicate-driven artifacts. |
| `date_added` | **Platform Metadata** | Reflects catalog licensing/upload dates (`2008-01-01` to `2021-09-25`), not intrinsic content characteristics; 14 titles have `date_added` year earlier than `release_year`. Reserved for post-hoc cluster interpretation. |

---

## 5. Feature Engineering Strategy Details

### 5.1 Separating Movie Duration and TV Show Seasons
Combining `90 min` and `2 Seasons` into a single `duration_num` column is physically invalid because minutes (`3–312`, mean `99.58`) and seasons (`1–17`, mean `1.75`) measure unrelated quantities on incompatible scales.
- **Recommended Engineering**:
  1. Parse `movie_duration_min` (numeric for Movies, `NaN` for TV Shows) and `tv_seasons` (numeric for TV Shows, `NaN` for Movies).
  2. Standardize each within its applicable content type:
     - `movie_duration_min_z = (minutes - 99.58) / 28.28` for Movies, **`0.0`** for TV Shows.
     - `tv_seasons_z = (seasons - 1.75) / 1.55` for TV Shows, **`0.0`** for Movies.
  3. **Why within-type z-score + `0.0` out-of-type works better than global median imputation**: Global median imputation assigns every TV Show a fake `98 min` runtime and every Movie a fake `1 Season` length, inflating cross-type constants and distorting within-type variance. Within-type standardization keeps `0.0` neutral outside the applicable type while preserving exact relative length differences within Movies and within TV Shows.

### 5.2 Multi-Label Genre Encoding (`listed_in`)
- Split on `,` and strip whitespace → `MultiLabelBinarizer` produces **42** binary columns (1–3 active per title, average `2.195`).
- Rare genres `< 50` (`Classic & Cult TV`: 26, `TV Shows`: 16) are few enough that keeping all 42 or folding `< 20` (`TV Shows`) into `Other_TV` are both viable; keeping all 42 preserves interpretable thematic tags without high-dimensional explosion.
- **Critical Structural Insight**: Because the **20** Movie genres and **22** TV Show genres have **0 overlap**, `listed_in` alone deterministically separates Movies from TV Shows.

### 5.3 Categorical Encoding & Rare-Category Treatment (`type`, `rating`, `country`)
- **`type`**: Single binary column (`Movie = 1`, `TV Show = 0`).
- **`rating`**: 14 raw categories. Grouping rare labels `< 20` (`TV-Y7-FV`: 6, `NC-17`: 3, `UR`: 3) into `"Other_Rating"` reduces `rating` from 14 to **12** columns (or merging `UR`/`NC-17` with `NR`/`R` semantically if desired) while avoiding tiny isolated buckets.
- **`country`**: Keep `"Not Given"` (287 rows) as an explicit category rather than imputing the mode (`United States`), which would falsely label international/unknown productions as US content. Group rare countries below `min_freq = 20` (**39** columns, **97.49%** coverage) or `min_freq = 50` (**26** columns, **93.38%** coverage) into `"Other"` to eliminate the 42 `< 10`-title tail and 18 singletons.
