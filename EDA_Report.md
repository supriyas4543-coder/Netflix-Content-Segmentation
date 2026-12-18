# Exploratory Data Analysis (EDA) Report — Task 4: Netflix Content Segmentation

## 1. Executive Summary & Dataset Integrity
- **Source Dataset**: `../dataset/Dataset.csv` (resolved read-only via workspace or project-local dataset path)
- **Dataset SHA-256**: `90b02beeb554921f81d3b9a774d0f7766f6a65240162565f6b4082165dc2a1d3` (verified unchanged before and after execution)
- **Dimensions**: **8,790 rows × 10 columns**
- **Standard Missing Values (`NaN`)**: **0** across all 10 columns (missing metadata was pre-encoded as `"Not Given"` string placeholders).
- **Hidden Missingness (`"Not Given"`)**: **2,588** rows in `director` (**29.44%**) and **287** rows in `country` (**3.27%**).
- **Duplicate / Repeated Titles**: **0** exact full-row duplicates and **0** duplicate `show_id` values, but **3** exact raw title duplicates (6 rows) and **9** normalized repeated-title pairs (18 rows), including 4 exact/whitespace-variant duplicates, 3 re-ingestions with changed `date_added`/`rating`, and 2 distinct adaptations sharing a name.

---

## 2. Schema, Data Types & Missing-Value Analysis

| Column | Raw Dtype | Non-Null Count | Unique Values | Hidden Placeholder (`"Not Given"`) | Effective Missing Rate | Notes |
|---|---|---:|---:|---:|---:|---|
| `show_id` | `str` | 8,790 | 8,790 | 0 | 0.00% | Unique catalog ID (`s1`..`s8807`) |
| `type` | `str` | 8,790 | 2 | 0 | 0.00% | `Movie` (6,126), `TV Show` (2,664) |
| `title` | `str` | 8,790 | 8,787 | 0* | 0.00% | 1 real film titled `"Unknown"` (`s1468`, 2011) |
| `director` | `str` | 8,790 | 4,528 | 2,588 | **29.44%** | 90.65% missing in TV Shows vs 2.82% in Movies |
| `country` | `str` | 8,790 | 86 | 287 | **3.27%** | 4.20% missing in Movies vs 1.13% in TV Shows |
| `date_added` | `str` | 8,790 | 1,713 | 0 | 0.00% | Parseable dates `2008-01-01` to `2021-09-25` |
| `release_year` | `int64` | 8,790 | 74 | 0 | 0.00% | Integer range `1925`–`2021` |
| `rating` | `str` | 8,790 | 14 | 0 | 0.00% | 14 MPAA/TV maturity categories |
| `duration` | `str` | 8,790 | 220 | 0 | 0.00% | Mixed units (`X min` vs `Y Season(s)`) |
| `listed_in` | `str` | 8,790 | 513 | 0 | 0.00% | Comma-separated multi-label genres (42 unique) |

*Note on `title`:* Row `s1468` (`Unknown`, 2011 Movie directed by Jaume Collet-Serra) is an actual film title and is not treated as a missing placeholder.

### Structural Missingness by Content Type
- **`director` is structurally missing (Not Missing At Random)**:
  - **Movies**: 173 of 6,126 (`2.82%`) are `"Not Given"`.
  - **TV Shows**: 2,415 of 2,664 (`90.65%`) are `"Not Given"`.
- **`country` missingness**:
  - **Movies**: 257 of 6,126 (`4.20%`) are `"Not Given"`.
  - **TV Shows**: 30 of 2,664 (`1.13%`) are `"Not Given"`.

![Missing Value Analysis](outputs/missing_value_analysis.png)

---

## 3. Core Feature Distributions

### 3.1 Content Type Distribution
- **Movie**: **6,126** titles (**69.69%**)
- **TV Show**: **2,664** titles (**30.31%**)

![Content Type Distribution](outputs/content_type_distribution.png)

### 3.2 Genre (`listed_in`) Distribution
- **513** unique comma-separated genre strings map to **42** unique individual genres.
- **Genres per title**: 1 genre = **2,012** (22.89%), 2 genres = **3,052** (34.72%), 3 genres = **3,726** (42.39%); average **2.195** genres/title.
- **Top 10 Individual Genres**:
  1. `International Movies`: 2,752
  2. `Dramas`: 2,426
  3. `Comedies`: 1,674
  4. `International TV Shows`: 1,349
  5. `Documentaries`: 869
  6. `Action & Adventure`: 859
  7. `TV Dramas`: 762
  8. `Independent Movies`: 756
  9. `Children & Family Movies`: 641
  10. `Romantic Movies`: 616
- **Rare Genres (< 50 titles)**: `Classic & Cult TV` (26), `TV Shows` (16).
- **Zero Cross-Type Genre Overlap**: All **42** genres are 100% partitioned between Movies (20 Movie-only genres) and TV Shows (22 TV-only genres), with **0** shared genres.

![Genre Distribution](outputs/genre_distribution.png)

### 3.3 Country Distribution
- **86** unique country strings (including `"Not Given"`), with **0** comma-separated multi-country strings (single primary country per row).
- **Top 10 Countries**: `United States` (3,240), `India` (1,057), `United Kingdom` (638), `Pakistan` (421), `Not Given` (287), `Canada` (271), `Japan` (259), `South Korea` (214), `France` (213), `Spain` (182).
- **Long Tail**: **42** of 86 countries have `< 10` titles, and **18** countries appear only **once** (e.g., `Cameroon`, `Cyprus`, `Greece`, `Iran`, `Jamaica`, `Soviet Union`, `West Germany`). Grouping countries with `< 20` titles retains **38** countries + `"Other"` + `"Not Given"` (or 39 total columns) covering **97.49%** of titles.

### 3.4 Rating Distribution
- **14** distinct maturity rating labels:
  - Dominated by `TV-MA` (**3,205**, 36.46%), `TV-14` (**2,157**, 24.54%), `TV-PG` (**861**, 9.79%), `R` (**799**, 9.09%), and `PG-13` (**490**, 5.57%).
  - Mid-frequency: `TV-Y7` (333), `TV-Y` (306), `PG` (287), `TV-G` (220), `NR` (79), `G` (41).
  - Ultra-rare (< 10 titles): `TV-Y7-FV` (6), `NC-17` (3), `UR` (3).
- MPAA theatrical ratings (`G`, `PG`, `PG-13`, `NC-17`, `UR`) occur 100% on Movies, and `R` is 99.75% Movies (797 Movies vs 2 TV Shows).

![Rating Distribution](outputs/rating_distribution.png)

### 3.5 Release Year Distribution
- Range: **1925–2021** (mean **2014.18**, std **8.83**, median **2017**, IQR **2013–2019**).
- Strong recency skew: **6,207** titles (**70.61%**) were released between **2015 and 2021**, while **122** titles predate **1980** (extending back to 1925 archival documentaries/films).

![Release Year Distribution](outputs/release_year_distribution.png)

### 3.6 Duration Distribution by Content Type
- **Movie Duration (`min`, n = 6,126)**: Range **3–312 min**, mean **99.58 min**, std **28.28 min**, median **98 min** (IQR **87–114 min**). Includes short films (`3–13 min`) and long features/specials (`224–312 min`).
- **TV Show Seasons (`Season(s)`, n = 2,664)**: Range **1–17 Seasons**, mean **1.75**, std **1.55**, median **1** (IQR **1–2**). **1,791** TV Shows (**67.23%**) have only **1 Season**.

![Duration Distribution by Type](outputs/duration_distribution_by_type.png)

---

## 4. Duplicate Records, Repeated Titles & Data-Quality Issues

1. **Exact Content Duplicates (Identical except `show_id`)**:
   - `15-Aug` (`s3963` & `s5967`): Movie, India, 2019, 124 min.
   - `22-Jul` (`s4523` & `s5966`): Movie, Norway, 2018, 144 min.
   - `9-Feb` (`s3997` & `s5965`): TV Show, Pakistan, 2018, 1 Season.
   - `Consequences` (`s3372`) vs `Consequences\xa0` (`s6530`): identical Turkey 2014 Movie differing only by a trailing non-breaking space (`\xa0`).
   - *Note*: `15-Aug`, `22-Jul`, and `9-Feb` match common spreadsheet date-autoformat patterns from upstream CSV ingestion.
2. **Near-Duplicate Catalog Re-ingestions (Same work, different `date_added` / casing / rating)**:
   - `Love In A Puff` (`s7346`, `8/1/2018`) vs `Love in a Puff` (`s160`, `9/1/2021`).
   - `Sin Senos sí Hay Paraíso` (`s8023`, `1/11/2019`) vs `Sin senos sí hay paraíso` (`s1271`, `2/25/2021`).
   - `Esperando La Carroza` (`s6706`, `7/15/2018`, `NR`) vs `Esperando la carroza` (`s304`, `8/5/2021`, `TV-MA`).
3. **Legitimate Distinct Works Sharing a Normalized Title**:
   - `DEATH NOTE` (`s5752`, 2006 Japanese TV Show) vs `Death Note` (`s5319`, 2017 US Movie).
   - `Fullmetal Alchemist` (`s5096`, 2003 Japanese TV Show) vs `FullMetal Alchemist` (`s5034`, 2017 Japanese Movie).
4. **String & Temporal Anomalies**:
   - `title` contains **5** non-breaking spaces (`\xa0`), **1** leading/trailing whitespace, and **1** embedded newline (`\n` in `s8420`).
   - **14** titles have `date_added` year earlier than `release_year` (primarily multi-season TV Shows where `release_year` reflects a newer season while `date_added` reflects initial catalog addition).
   - `duration` encodes two physically incompatible quantities (`min` vs `Seasons`) in a single text field.
