# Clustering Evaluation & Model Selection Report — Task 4: Netflix Content Segmentation

## 1. Evaluation Methodology
All `15` experiments were evaluated across `K = 2..10` (`135` total configurations) in [evaluate_clustering.py](evaluate_clustering.py) using `n_init = 20`:
- **Internal Separation & Compactness**: Inertia, Silhouette Score, Davies–Bouldin Index (DB), and Calinski–Harabasz Score (CH).
- **Silhouette Sampling Protocol**: During the `135`-run grid search, `silhouette_score` used a reproducible `3,000`-sample subset (`random_state=42`) when `N > 3,000` (`unified`, `movie`), and exact full-dataset computation for `tv_show` (`N = 2,664`). Exact **full-dataset** silhouette scores were then computed for all 4 selected final models in [cluster_analysis.py](cluster_analysis.py).
- **Seed Stability**: Adjusted Rand Index (ARI) comparing `random_state = 42` against `123` and `2026`.
- **Cluster Balance**: Flagged any cluster `< 2%` of scope or `< 50` titles.

![Unified Elbow and Metrics](outputs/unified_elbow_and_metrics.png)
![Stratified Elbow and Metrics](outputs/stratified_elbow_and_metrics.png)
![Representation Ablation Comparison](outputs/representation_ablation_comparison.png)

---

## 2. Feature Representation Ablation Findings

1. **Row-Wise L2 Genre Normalization (`C1` vs `A1`, `C2` vs `A3`, `B1` vs `B1b`, `B2` vs `B2b`)**:
   - L2-normalizing the multi-hot genre vector consistently improved clustering compactness, separation, and stability:
     - *Movie Stratified (`K = 7`)*: Silhouette `0.1643` (L2) vs `0.1225` (raw), DB `1.8219` vs `2.1081`, CH `964.20` vs `713.64`.
     - *TV Stratified (`K = 5`)*: Silhouette `0.1857` (L2) vs `0.1421` (raw), DB `1.6793` vs `1.9260`, CH `572.82` vs `407.08`.
     - *Unified Core (`K = 7`)*: Silhouette `0.1432` (L2) vs `0.1267` (raw), DB `1.7513` vs `1.9094`, CH `1,152.61` vs `904.40`.
   - **Conclusion**: Row-wise L2 genre normalization removes multi-label count bias (3-genre vs 1-genre titles) and is adopted for all primary models.
2. **Rating Rare-Category Grouping (`A3` vs `C3`)**:
   - Grouping `< 20` ratings (`TV-Y7-FV`, `NC-17`, `UR` — 12 titles total) reduced rating dimensions from `14` to `12` with virtually identical metrics (`A3` vs `C3` at `K=5`: silhouette `0.1337` vs `0.1337`, inertia `29,242.84` vs `29,242.85`), eliminating ultra-rare sparse columns cleanly.
3. **`release_year` Transformation (`A3` `log_age` vs `C4` linear `StandardScaler`)**:
   - Linear `StandardScaler` produced a misleading silhouette spike at `K = 2` (`0.3059`) by splitting off an `834`-title pre-2005 tail from `7,956` newer titles. Using `log1p(2021 - release_year)` + `StandardScaler` prevented pre-1980 outliers (`z = -10.11`) from dominating `K = 2..4` and yielded balanced segments.
4. **Country Inclusion Ablation (`A4` & `C5` vs `A3`, `B1c` vs `B1`, `B2c` vs `B2`)**:
   - Including `country` (even rare-grouped at `min_freq = 20` or `50`) degraded silhouette, DB, and CH across **every** scope:
     - Unified `K = 7`: `A3` (no country) `sil=0.1267, DB=1.9094` vs `A4` (`g20`) `sil=0.1121, DB=2.1041` and `C5` (`g50`) `sil=0.1124, DB=2.1015`.
     - Movie `K = 6`: `B1` `sil=0.1490, DB=1.8178` vs `B1c` `sil=0.1181, DB=2.1244`.
     - TV Show `K = 5`: `B2` `sil=0.1857, DB=1.6793` vs `B2c` `sil=0.1310, DB=2.0751`.
   - **Conclusion**: Exclude `country` from primary clustering inputs and retain it for post-hoc geographic profiling.

---

## 3. Selected Models & K-Selection Rationale

We did **not** select $K$ solely by maximum silhouette score (for example, `B2` at $K=2$ achieves silhouette `0.3826` only by peeling `254` long-running series away from `2,410` other TV Shows `[9.5% / 90.5%]`, and `C1` genre-only hits `0.3201` at $K=10$ with lower stability `ARI = 0.7599`). Instead, we balanced elbow curvature, DB, CH, multi-seed ARI stability (`> 0.99`), and cluster balance (`no tiny clusters < 2%`):

| Selected Model | Experiment | K | N | Dims | Inertia | Full Silhouette | Davies-Bouldin | Calinski-Harabasz | Min Seed ARI | Cluster Size Range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `unified_core_l2_k7` | `C2_unified_core_l2_genre` | **7** | 8,790 | 58 | 18,999.77 | **0.1464** | **1.7513** | 1,152.61 | **0.9959** | `233` (2.65%) – `2,643` (30.07%) |
| `movie_stratified_k7` | `B1_movie_stratified_core` | **7** | 6,126 | 34 | 11,248.64 | **0.1632** | **1.8219** | 964.20 | **0.9920** | `575` (9.39%) – `1,296` (21.16%) |
| `tv_stratified_k5` | `B2_tv_stratified_core` | **5** | 2,664 | 31 | 5,009.20 | **0.1857** | **1.6793** | 572.82 | **0.9985** | `227` (8.52%) – `707` (26.54%) |
| `unified_core_country_k6` | `A4_unified_core_country_g20` | **6** | 8,790 | 97 | 34,396.22 | **0.1174** | **2.0757** | 809.34 | **0.9488** | `245` (2.79%) – `2,292` (26.08%) |

- **Why `K = 7` for `unified_core_l2`**: Achieves the lowest Davies–Bouldin (`1.7513`) across `K = 2..10`, near-perfect stability (`ARI = 0.9959`), and cleanly surfaces distinct format/duration/era segments while avoiding the instability drop at `K = 5` (`ARI = 0.4402`) and `K = 6` (`ARI = 0.7487`).
- **Why `K = 7` for `movie_stratified`**: Achieves a clear post-`K=2` silhouette peak (`0.1632` full, `0.1643` sampled), balanced clusters (`9.39%`–`21.16%`), and `0.9920` minimum ARI across 3 seeds.
- **Why `K = 5` for `tv_stratified`**: Combines high stability (`ARI = 0.9985`), balanced cluster sizes (`8.52%`–`26.54%`, vs `3.27%` smallest cluster at `K = 6` and `ARI = 0.7441` instability at `K = 8`), and strong CH (`572.82`).

---

## 4. Limitations of Evaluation
- **Modest Silhouette Values (`0.146–0.186`)**: Expected in mixed high-dimensional sparse genre + one-hot rating + continuous spaces where titles overlap across multiple genres rather than forming isolated hyperspheres.
- **No Ground-Truth Validation**: Internal metrics measure Euclidean geometric compactness, not real-world business or recommendation utility.
- **Mixed-Feature Euclidean Bias**: One-hot `rating` indicators (`[0, 1]`) and standardized `release_year_log_age` create strong rating-pure and era-pure boundaries alongside genre distinctions.
