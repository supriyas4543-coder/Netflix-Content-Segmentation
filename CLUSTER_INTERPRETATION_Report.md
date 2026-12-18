# Cluster Interpretation Report — Task 4: Netflix Content Segmentation

## 1. Overview & Visualization Notes
All cluster profiles below come directly from [cluster_profiles_summary.json](outputs/cluster_profiles_summary.json). `title` and `country` (for models excluding `country`) are used **strictly post-hoc** for interpretation and representative-title selection (centroid-nearest titles).

The 2D `TruncatedSVD` plots below are **for visualization only** (`19%–29%` variance explained); all models were trained in the full unreduced feature space.

![Cluster Size Distributions](outputs/cluster_size_distributions.png)
![Unified Cluster Composition](outputs/unified_cluster_composition.png)
![Cluster Profiles Heatmap](outputs/cluster_profiles_heatmap.png)
![Cluster 2D SVD Projection](outputs/cluster_pca_svd_projection.png)

---

## 2. Primary Unified Model (`unified_core_l2_k7`, N = 8,790)

In unified clustering, **5 of 7 clusters are 100% pure** `Movie` or `TV Show` (driven by zero cross-type genre overlap and orthogonal duration features), while **2 clusters (`C5`, `C6`) span both types** along `release_year` eras.

| Cluster | Size (%) | Type Mix | Dominant Genres | Top Ratings | Year (Med / Range) | Duration / Seasons | Observed Interpretation & Representative Titles |
|---|---:|---|---|---|---|---|---|
| **C0** | 1,639 (18.65%) | 100% TV Show | `International TV Shows` (56.6%), `TV Dramas` (28.9%), `TV Comedies` (19.1%) | `TV-MA` (40.3%), `TV-14` (28.9%) | 2017 (2005–2019) | Mean `1.33` seasons (`75.2%` 1-season) | **Short-Run International & Drama TV Series (Pre-2020)**: *A Boy Name Flora A*, *Tokyo Trial*, *AMO* |
| **C1** | 233 (2.65%) | 100% TV Show | `TV Dramas` (37.3%), `TV Comedies` (36.5%), `Kids' TV` (21.0%) | `TV-14` (35.2%), `TV-MA` (34.3%) | 2018 (1967–2021) | Mean **`5.82`** seasons (med `5.0`, max `17`) | **Long-Running Multi-Season TV Series (`63.1%` US)**: *Father Brown*, *Longmire*, *Glee*, *House of Cards*, *Community* |
| **C2** | 892 (10.15%) | 100% Movie | `International Movies` (79.9%), `Dramas` (70.6%), `Comedies` (31.4%) | `TV-14` (55.6%), `TV-MA` (14.5%) | 2013 (1959–2021) | Mean **`142.6 min`** (med `137`) | **Long-Runtime International & Indian Cinema (`60.0%` India)**: *Barfi!*, *Gori Tere Pyaar Mein*, *The Dirty Picture*, *ABCD* |
| **C3** | 876 (9.97%) | 100% Movie | `Stand-Up Comedy` (32.2%), `Documentaries` (30.0%), `Children & Family` (25.7%) | `TV-MA` (39.2%), `TV-PG` (14.4%) | 2017 (1990–2021) | Mean **`55.0 min`** (med `59`) | **Short-Format Specials, Stand-Up & Family Shorts (`52.4%` US)**: *Yoo Byung Jae: Discomfort Zone*, *Demetri Martin: The Overthinker* |
| **C4** | 2,643 (30.07%) | 100% Movie | `International Movies` (48.7%), `Dramas` (43.9%), `Comedies` (26.7%) | `TV-MA` (45.5%), `TV-14` (20.5%) | 2017 (2010–2019) | Mean `98.7 min` (med `97`) | **Contemporary Standard-Length International/Indie Features (2010–2019)**: *Slam*, *Thi Mai*, *Potato Potahto*, *Handsome Devil* |
| **C5** | 1,176 (13.38%) | 92.35% Movie / 7.65% TV | `Comedies` (36.7%), `Dramas` (28.7%), `Action & Adventure` (23.6%) | `R` (25.1%), `PG-13` (21.0%) | **2005** (1925–2014) | `100.1 min` / `1.46` seasons | **Catalog Classics & Pre-2015 Legacy Titles (`60.5%` US)**: *About a Boy*, *The Whole Nine Yards*, *American Psycho*, *Kung Fu Hustle* |
| **C6** | 1,331 (15.14%) | 52.74% TV / 47.26% Movie | `Int'l Movies` (26.3%), `Int'l TV` (26.2%), `Dramas` (20.1%) | `TV-MA` (49.8%), `TV-14` (21.3%) | **2020** (2019–2021) | `103.7 min` / `1.43` seasons | **Newest Pandemic-Era Releases (2019–2021)**: *Live Twice, Love Once*, *All My Friends Are Dead*, *Mama Drama*, *Mosul* |

---

## 3. Primary Movie-Stratified Model (`movie_stratified_k7`, N = 6,126)

| Cluster | Size (%) | Dominant Genres | Top Ratings | Year (Med / Range) | Runtime (Mean / Med) | Observed Interpretation & Representative Titles |
|---|---:|---|---|---|---|---|
| **C0** | 884 (14.43%) | `Comedies` (39.8%), `Dramas` (30.5%), `Action & Adventure` (26.9%) | `PG-13` (25.6%), `R` (25.6%), `PG` (15.3%) | **2003** (1942–2012) | `100.1 / 100.0 min` | **Pre-2012 Legacy & Theatrical Movies (`65.3%` US)**: *About a Boy*, *28 Days*, *The Whole Nine Yards*, *Charlie's Angels* |
| **C1** | 831 (13.57%) | `Stand-Up Comedy` (32.9%), `Documentaries` (28.0%), `Children & Family` (26.8%) | `TV-MA` (38.5%), `TV-PG` (15.0%), `TV-Y` (13.7%) | 2018 (1990–2021) | **`53.8 / 59.0 min`** | **Short-Runtime Stand-Up, Docs & Kids Specials (`52.2%` US)**: *Yoo Byung Jae: Discomfort Zone*, *Demetri Martin: The Overthinker* |
| **C2** | 798 (13.03%) | `International Movies` (74.6%), `Dramas` (48.0%), `Comedies` (32.7%) | **`TV-14` (100.0%)** | 2017 (2007–2019) | `104.4 / 103.0 min` | **Contemporary `TV-14` International Features (`31.5%` India)**: *The Bros*, *The Wedding Party*, *Bareilly Ki Barfi* |
| **C3** | 648 (10.58%) | `International Movies` (56.5%), `Dramas` (43.1%), `Comedies` (28.4%) | `TV-MA` (42.3%), `TV-14` (21.9%) | **2020** (2019–2021) | `104.4 / 102.0 min` | **Newest Movie Releases (2019–2021)**: *Live Twice, Love Once*, *AK vs AK*, *Mama Drama*, *Òlòtūré* |
| **C4** | 1,296 (21.16%) | `International Movies` (59.7%), `Dramas` (45.1%), `Independent Movies` (21.8%) | **`TV-MA` (100.0%)** | 2017 (2008–2019) | `99.8 / 98.0 min` | **Contemporary `TV-MA` International & Indie Cinema**: *Slam*, *Thi Mai*, *Retablo*, *No One Will Ever Know* |
| **C5** | 575 (9.39%) | `International Movies` (77.6%), `Dramas` (70.3%), `Comedies` (30.6%), `Musicals` (15.0%) | `TV-14` (52.5%), `TV-MA` (13.4%) | 2009 (1959–2021) | **`150.8 / 146.0 min`** | **Long-Runtime Epic & Indian Cinema (`62.6%` India)**: *Kismat Konnection*, *Zindagi Na Milegi Dobara*, *The Dirty Picture* |
| **C6** | 1,094 (17.86%) | `Dramas` (43.5%), `Comedies` (27.7%), `International` (23.9%), `Independent` (18.9%) | `R` (41.0%), `TV-PG` (21.1%), `PG-13` (16.3%) | 2016 (2010–2019) | `100.4 / 97.0 min` | **2010s MPAA-Rated (`R`/`PG-13`) US & UK Movies (`52.7%` US, `10.8%` UK)**: *Swiss Army Man*, *The Lovers*, *The Edge of Seventeen* |

---

## 4. Primary TV Show-Stratified Model (`tv_stratified_k5`, N = 2,664)

| Cluster | Size (%) | Dominant Genres | Top Ratings | Year (Med / Range) | Seasons (Mean / Med) | Observed Interpretation & Representative Titles |
|---|---:|---|---|---|---|---|
| **C0** | 227 (8.52%) | `TV Comedies` (37.9%), `TV Dramas` (36.1%), `Kids' TV` (20.7%) | `TV-14` (37.0%), `TV-MA` (32.6%) | 2017 (1967–2021) | **`5.87 / 5.0`** (`0%` 1-season, max `17`) | **Long-Running Multi-Season Series (`64.3%` US, `10.6%` UK)**: *Father Brown*, *Glee*, *Longmire*, *Community* |
| **C1** | 557 (20.91%) | `Kids' TV` (54.9%), `International TV` (24.4%), `TV Comedies` (18.7%) | `TV-PG` (43.5%), `TV-Y7` (23.7%), `TV-Y` (21.5%) | 2016 (1945–2019) | `1.41 / 1.0` (`68.9%` 1-season) | **Kids, Family & All-Ages Series (Pre-2020)**: *Minecraft: Story Mode*, *Rimba Racer*, *Sam & Cat* |
| **C2** | 674 (25.30%) | `International TV` (66.5%), `TV Dramas` (37.4%), `Crime TV` (32.9%) | **`TV-MA` (100.0%)** | 2018 (1999–2019) | `1.37 / 1.0` (`72.7%` 1-season) | **Mature (`TV-MA`) International & Crime Dramas (Pre-2020)**: *Revenge*, *Unit 42*, *Borderliner*, *Alias Grace* |
| **C3** | 499 (18.73%) | `International TV` (72.6%), `TV Dramas` (36.7%), `Romantic TV` (29.9%) | **`TV-14` (100.0%)** | 2016 (1925–2019) | `1.20 / 1.0` (`84.6%` 1-season) | **`TV-14` International Romance & Drama Miniseries (Pre-2020)**: *Kiss The Series*, *The Princess Weiyoung*, *Secret of the Nile* |
| **C4** | 707 (26.54%) | `International TV` (50.4%), `TV Dramas` (28.0%), `TV Comedies` (22.5%), `Docuseries` (18.1%) | `TV-MA` (55.2%), `TV-14` (20.8%) | **2020** (2019–2021) | `1.45 / 1.0` (`70.0%` 1-season) | **Newest TV Releases (2019–2021)**: *The Last Word*, *Masaba Masaba*, *How To Ruin Christmas*, *Family Business* |

---

## 5. Key Insights & Methodological Limitations
1. **Stratification Unlocks Finer Content Granularity**: In the unified model, `type` + zero-overlap genres + orthogonal durations automatically partition `5` of `7` clusters by Movie vs TV Show. Stratifying Movies (`K = 7`) and TV Shows (`K = 5`) reveals actionable within-format segments (e.g., `53.8 min` stand-up/doc shorts vs `150.8 min` Bollywood epics; `5.87`-season series vs Kids/Family TV vs `TV-MA` Crime Dramas).
2. **Rating & Era Dominance**: One-hot `rating` vectors (`TV-MA` vs `TV-14`) and `release_year_log_age` strongly anchor cluster centroids, creating rating-pure (`C2`/`C4` in Movies; `C2`/`C3` in TV) and `2019–2021` release-wave clusters (`C6` Unified, `C3` Movie, `C4` TV).
3. **Not Ground-Truth Categories**: K-Means partitions reflect Euclidean distance geometry over our chosen feature encoding (`listed_in`, `rating`, `release_year`, `duration`), not definitive editorial taxonomy.
4. **Duplicate Weighting**: As documented in Milestone 1, `7` duplicate/re-ingested titles remain in the dataset (not silently dropped), contributing negligible weight (`< 0.1%`).
