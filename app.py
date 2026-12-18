"""Task 4 – Milestone 3: Netflix Content Segmentation Explorer (Streamlit App).

Interactive analytics dashboard powered by pre-trained K-Means artifacts and
saved cluster profiles/assignments from Milestones 1 & 2. Never retrains
models or modifies the read-only original dataset.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from data_utils import OUTPUTS_DIR
from explorer_backend import (
    DEFAULT_MODEL_KEY,
    MODEL_REGISTRY,
    build_factual_cluster_description,
    check_required_assets_exist,
    compute_visualization_2d_projection,
    generate_factual_insights,
    get_model_profiles,
    get_model_spec,
    get_report_markdown,
    load_experiment_metrics,
    load_profiles_summary,
    load_saved_assignments,
    load_saved_model_artifact,
    search_and_filter_titles,
)

st.set_page_config(
    page_title="Netflix Content Segmentation Explorer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def cached_model_artifact(model_key: str) -> dict:
    """Cache loaded joblib model artifact across user interactions."""
    return load_saved_model_artifact(model_key)


@st.cache_data(show_spinner=False)
def cached_assignments(model_key: str) -> pd.DataFrame:
    """Cache saved cluster assignments DataFrame for a given model."""
    return load_saved_assignments(model_key)


@st.cache_data(show_spinner=False)
def cached_profiles_summary() -> dict:
    """Cache saved cluster profiles JSON."""
    return load_profiles_summary()


@st.cache_data(show_spinner=False)
def cached_experiment_metrics() -> pd.DataFrame:
    """Cache saved K=2..10 experiment evaluation CSV."""
    return load_experiment_metrics()


@st.cache_data(show_spinner=False)
def cached_2d_projection(model_key: str) -> tuple[pd.DataFrame, float]:
    """Cache visualization-only 2D TruncatedSVD coordinates."""
    return compute_visualization_2d_projection(model_key)


def _apply_custom_styling() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0E1117;
            color: #F3F4F6;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.25rem;
        }
        section[data-testid="stSidebar"] {
            background-color: #11161E;
            border-right: 1px solid #262C36;
        }
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #E5E7EB !important;
        }
        div[data-testid="stMetric"] {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
        }
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] p {
            color: #CBD5E1 !important;
            font-weight: 500 !important;
        }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] div {
            color: #F9FAFB !important;
            font-weight: 700 !important;
        }
        div[data-testid="stMetricDelta"],
        div[data-testid="stMetricDelta"] div {
            color: #D1D5DB !important;
            font-weight: 500 !important;
        }
        .stCaption,
        [data-testid="stCaptionContainer"] p {
            color: #CBD5E1 !important;
        }
        code {
            background-color: #1F242D !important;
            color: #F9FAFB !important;
            border: 1px solid #30363D;
            border-radius: 4px;
            padding: 0.1rem 0.35rem;
        }
        .mode-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: #3A1419;
            color: #FF8A90;
            border: 1px solid #E5091488;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_dark_chart(chart: alt.Chart) -> alt.Chart:
    """Apply consistent high-contrast dark-theme styling to Altair charts."""
    return (
        chart.configure(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#E5E7EB",
            titleColor="#F9FAFB",
            gridColor="#2A313C",
            domainColor="#3D4654",
            tickColor="#3D4654",
        )
        .configure_title(color="#F9FAFB", fontSize=14, anchor="start")
        .configure_legend(labelColor="#E5E7EB", titleColor="#F9FAFB")
    )


def _render_cluster_size_chart(profiles: list[dict], title: str) -> alt.Chart:
    df_sizes = pd.DataFrame(
        [
            {
                "Cluster": f"C{p['cluster_id']}",
                "Titles": p["size"],
                "Share (%)": p["pct_of_scope"],
                "Label": build_factual_cluster_description(p)[0],
            }
            for p in profiles
        ]
    )
    chart = (
        alt.Chart(df_sizes)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#E50914")
        .encode(
            x=alt.X("Cluster:N", sort=None, title="Cluster ID"),
            y=alt.Y("Titles:Q", title="Number of Titles"),
            tooltip=["Cluster", "Titles", "Share (%)", "Label"],
        )
        .properties(title=title, height=340)
    )
    return _style_dark_chart(chart)


def render_overview(
    model_key: str,
    artifact: dict,
    assignments_df: pd.DataFrame,
    profiles: list[dict],
) -> None:
    """Render Landing Overview dashboard."""
    spec = get_model_spec(model_key)
    meta = artifact["metadata"]

    st.title("Netflix Content Segmentation Explorer")
    st.markdown(
        f"<span class='mode-badge'>{spec.clustering_mode}</span> "
        f"&nbsp; **Active Model:** `{spec.label}`",
        unsafe_allow_html=True,
    )
    st.caption(
        "Explore unsupervised K-Means content segments built from intrinsic catalog metadata "
        "(multi-label genres, audience rating, transformed release year, and type-separated duration)."
    )

    n_total = len(assignments_df)
    n_movies = int((assignments_df["type"] == "Movie").sum())
    n_tv = int((assignments_df["type"] == "TV Show").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Titles in Scope", f"{n_total:,}", help="Records evaluated by the active model.")
    c2.metric("Clusters (K)", f"{meta['k']}", help="Number of K-Means segments in this model.")
    c3.metric("Movies", f"{n_movies:,}", f"{n_movies / n_total * 100:.1f}%", delta_color="off")
    c4.metric("TV Shows", f"{n_tv:,}", f"{n_tv / n_total * 100:.1f}%", delta_color="off")
    c5.metric(
        "Silhouette / Seed ARI",
        f"{meta['full_dataset_silhouette']:.4f}",
        f"Min ARI {min(meta['seed_ari_42_vs_123'], meta['seed_ari_42_vs_2026']):.4f}",
        delta_color="off",
        help="Exact full-dataset silhouette score and minimum multi-seed Adjusted Rand Index.",
    )

    st.divider()
    left, right = st.columns([1.25, 1])

    with left:
        st.subheader("Cluster Size Overview")
        st.altair_chart(
            _render_cluster_size_chart(profiles, f"{spec.short_label} — Cluster Distribution"),
            width="stretch",
        )

    with right:
        st.subheader("Methodology & Key Evaluation Findings")
        st.markdown(
            """
            - **Feature Safeguards**: Excludes `show_id`, `title`, `date_added`, and `director` (`90.65%` missing in TV Shows) from all model inputs.
            - **Unit Separation**: Movie runtimes (`min`) and TV Show lengths (`Seasons`) are never combined into a single numeric variable.
            - **Genre Normalization**: Row-wise L2 normalization on the `42` multi-label genres improved separation and cluster balance across all primary models.
            - **Stratification Insight**: Movie genres (`20`) and TV genres (`22`) share zero overlap, so unified clustering separates formats first while Movie-only (`K=7`) and TV-only (`K=5`) models reveal finer within-format structure.
            - **Country Ablation**: Adding rare-grouped `country` reduced silhouette and increased Davies–Bouldin across scopes, so `country` is excluded from primary models and profiled post-hoc.
            """
        )

    st.subheader("Cluster Summary Directory")
    rows = []
    for p in profiles:
        short_name, _ = build_factual_cluster_description(p)
        top_g = ", ".join(f"{g['genre']} ({g['pct_of_cluster']:.0f}%)" for g in p["top_genres"][:3])
        top_r = p["top_ratings"][0]["name"] if p["top_ratings"] else "N/A"
        length_str = (
            f"{p['movie_duration_min_stats']['mean']} min (med {p['movie_duration_min_stats']['median']})"
            if p.get("movie_duration_min_stats") and p.get("tv_seasons_stats") is None
            else (
                f"{p['tv_seasons_stats']['mean']} seasons ({p['tv_seasons_stats']['one_season_pct']}% 1-season)"
                if p.get("tv_seasons_stats") and p.get("movie_duration_min_stats") is None
                else f"Movie {p['movie_duration_min_stats']['mean']}m / TV {p['tv_seasons_stats']['mean']}s"
            )
        )
        rows.append(
            {
                "Cluster": f"C{p['cluster_id']}",
                "Profile Summary": short_name,
                "Titles": p["size"],
                "Share (%)": p["pct_of_scope"],
                "Top Genres": top_g,
                "Top Rating": top_r,
                "Median Year": p["release_year_stats"]["median"],
                "Length Profile": length_str,
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Automated Insights from Cluster Profiles")
    for insight in generate_factual_insights(model_key, profiles):
        st.markdown(f"- {insight}")


def render_cluster_explorer(
    model_key: str,
    assignments_df: pd.DataFrame,
    profiles: list[dict],
) -> None:
    """Render interactive Cluster Explorer for a selected cluster."""
    spec = get_model_spec(model_key)
    st.title("Cluster Explorer")
    st.caption(f"Inspecting saved cluster profiles for **{spec.label}** ({spec.clustering_mode}).")

    cluster_options = [p["cluster_id"] for p in profiles]
    label_map = {p["cluster_id"]: build_factual_cluster_description(p)[0] for p in profiles}
    selected_cid = st.selectbox(
        "Select a Cluster",
        options=cluster_options,
        format_func=lambda cid: label_map[cid],
        key=f"cluster_select_{model_key}",
    )

    profile = next(p for p in profiles if p["cluster_id"] == selected_cid)
    short_name, detail_text = build_factual_cluster_description(profile)

    st.subheader(short_name)
    st.info(detail_text)

    # Metric cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Titles in Cluster", f"{profile['size']:,}")
    m2.metric("Share of Scope", f"{profile['pct_of_scope']:.2f}%")
    yr = profile["release_year_stats"]
    m3.metric("Release Year (Median)", f"{yr['median']}", f"Range {yr['min']}–{yr['max']}", delta_color="off")

    if profile.get("movie_duration_min_stats") and not profile.get("tv_seasons_stats"):
        ms = profile["movie_duration_min_stats"]
        m4.metric("Movie Duration (Mean)", f"{ms['mean']} min", f"Median {ms['median']} min", delta_color="off")
    elif profile.get("tv_seasons_stats") and not profile.get("movie_duration_min_stats"):
        ts = profile["tv_seasons_stats"]
        m4.metric("TV Seasons (Mean)", f"{ts['mean']}", f"{ts['one_season_pct']}% 1-season (max {ts['max']})", delta_color="off")
    else:
        ms = profile.get("movie_duration_min_stats")
        ts = profile.get("tv_seasons_stats")
        m4.metric(
            "Length (Movie / TV)",
            f"{ms['mean']}m / {ts['mean']}s" if ms and ts else "N/A",
            "Separated by content type",
            delta_color="off",
        )

    # Charts row: Genres, Ratings, Countries
    col_g, col_r, col_c = st.columns(3)
    with col_g:
        st.markdown("**Dominant Genres**")
        gdf = pd.DataFrame(profile["top_genres"])
        if not gdf.empty:
            chart_g = _style_dark_chart(
                alt.Chart(gdf)
                .mark_bar(color="#E50914", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("pct_of_cluster:Q", title="% of Cluster"),
                    y=alt.Y("genre:N", sort="-x", title=None),
                    tooltip=["genre", "count", "pct_of_cluster"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_g, width="stretch")

    with col_r:
        st.markdown("**Audience Ratings**")
        rdf = pd.DataFrame(profile["top_ratings"])
        if not rdf.empty:
            chart_r = _style_dark_chart(
                alt.Chart(rdf)
                .mark_bar(color="#F59E0B", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("pct:Q", title="% of Cluster"),
                    y=alt.Y("name:N", sort="-x", title=None),
                    tooltip=["name", "count", "pct"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_r, width="stretch")

    with col_c:
        country_note = " (Model Input)" if spec.key == "unified_core_country_k6" else " (Post-Hoc Profile)"
        st.markdown(f"**Top Countries{country_note}**")
        cdf = pd.DataFrame(profile["top_countries"])
        if not cdf.empty:
            chart_c = _style_dark_chart(
                alt.Chart(cdf)
                .mark_bar(color="#38BDF8", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("pct:Q", title="% of Cluster"),
                    y=alt.Y("name:N", sort="-x", title=None),
                    tooltip=["name", "count", "pct"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart_c, width="stretch")

    if spec.scope == "unified":
        st.markdown("**Content-Type Composition**")
        tc_rows = [
            {"Type": k, "Titles": v["count"], "Share (%)": v["pct"]}
            for k, v in profile["type_composition"].items()
        ]
        st.dataframe(pd.DataFrame(tc_rows), hide_index=True, width="stretch")

    st.subheader("Representative Titles (Closest to Cluster Centroid)")
    st.caption("`title` and `show_id` are displayed strictly for interpretation and disambiguation.")
    reps_df = pd.DataFrame(profile["representative_titles"])
    st.dataframe(reps_df, hide_index=True, width="stretch")

    with st.expander(f"Browse All {profile['size']:,} Titles Assigned to Cluster C{selected_cid}"):
        sub_assign = assignments_df[assignments_df["cluster"] == selected_cid][
            ["show_id", "title", "type", "rating", "release_year", "duration", "country", "listed_in"]
        ]
        st.dataframe(sub_assign.head(500), hide_index=True, width="stretch")
        if len(sub_assign) > 500:
            st.caption(f"Showing first 500 of {len(sub_assign):,} titles. Use Title Explorer to search all titles.")


def render_title_explorer(
    model_key: str,
    assignments_df: pd.DataFrame,
    profiles: list[dict],
) -> None:
    """Render searchable Title Explorer with safe repeated-title disambiguation."""
    spec = get_model_spec(model_key)
    st.title("Title Explorer")
    st.caption(
        f"Search and filter titles in **{spec.label}**. "
        "`title` and `show_id` are never used as clustering model inputs."
    )

    f1, f2, f3, f4 = st.columns([2.2, 1.2, 1.2, 1.4])
    with f1:
        query = st.text_input(
            "Search by Title",
            placeholder="e.g., Death Note, Barfi, Stranger Things, Love in a Puff...",
            help="Case-insensitive substring search with whitespace normalization.",
        )
    with f2:
        if spec.scope == "unified":
            type_filter = st.selectbox("Content Type", ["All", "Movie", "TV Show"])
        else:
            locked_type = "Movie" if spec.scope == "movie" else "TV Show"
            type_filter = locked_type
            st.selectbox("Content Type (Stratified Scope)", [locked_type], disabled=True)
    with f3:
        cluster_choices = ["All"] + [str(p["cluster_id"]) for p in profiles]
        cluster_sel = st.selectbox(
            "Cluster",
            cluster_choices,
            format_func=lambda x: "All Clusters" if x == "All" else f"Cluster C{x}",
        )
    with f4:
        all_ratings = sorted(assignments_df["rating"].dropna().unique().tolist())
        rating_sel = st.multiselect("Audience Rating", options=all_ratings, default=[])

    yr_min_all = int(assignments_df["release_year"].min())
    yr_max_all = int(assignments_df["release_year"].max())
    yr_range = st.slider(
        "Release Year Range",
        min_value=yr_min_all,
        max_value=yr_max_all,
        value=(yr_min_all, yr_max_all),
    )

    results = search_and_filter_titles(
        assignments_df,
        title_query=query,
        content_type=type_filter,
        cluster_id=cluster_sel,
        ratings=rating_sel,
        year_range=yr_range,
    )

    st.markdown(f"**Matching Titles:** `{len(results):,}` of `{len(assignments_df):,}`")
    if results.empty:
        st.warning("No titles matched your search and filter criteria. Try broadening the query or year range.")
        return

    if results["has_repeated_title"].any():
        st.info(
            "Repeated or near-duplicate titles appear in the matches below. "
            "Use `show_id`, `type`, `release_year`, `rating`, and `duration` to disambiguate them."
        )

    display_cols = [
        "show_id",
        "title",
        "cluster",
        "type",
        "rating",
        "release_year",
        "duration",
        "country",
        "listed_in",
    ]
    st.dataframe(results[display_cols].head(500), hide_index=True, width="stretch")
    if len(results) > 500:
        st.caption(f"Displaying top 500 of {len(results):,} matching rows.")

    st.subheader("Inspect Assigned Cluster for a Matching Title")
    pick_options = results.head(200).index.tolist()
    picked_idx = st.selectbox(
        "Select a matched title (with `show_id` disambiguation)",
        options=pick_options,
        format_func=lambda i: (
            f"{results.loc[i, 'title']} [{results.loc[i, 'show_id']}] — "
            f"{results.loc[i, 'type']}, {results.loc[i, 'release_year']}, "
            f"{results.loc[i, 'rating']} → Cluster C{results.loc[i, 'cluster']}"
        ),
    )
    row = results.loc[picked_idx]
    assigned_cid = int(row["cluster"])
    prof = next(p for p in profiles if p["cluster_id"] == assigned_cid)
    short_name, detail_text = build_factual_cluster_description(prof)

    c_left, c_right = st.columns([1, 1.5])
    with c_left:
        st.markdown("**Selected Title Metadata**")
        st.write(
            {
                "show_id": row["show_id"],
                "title": row["title"],
                "type": row["type"],
                "release_year": int(row["release_year"]),
                "rating": row["rating"],
                "duration": row["duration"],
                "country": row["country"],
                "listed_in": row["listed_in"],
                "assigned_cluster": f"C{assigned_cid}",
            }
        )
    with c_right:
        st.markdown(f"**Assigned Cluster: {short_name}**")
        st.success(detail_text)


def render_visual_analytics(
    model_key: str,
    assignments_df: pd.DataFrame,
    profiles: list[dict],
) -> None:
    """Render interactive Altair visual analytics + visualization-only 2D SVD plot."""
    spec = get_model_spec(model_key)
    st.title("Visual Analytics")
    st.caption(f"Interactive visual breakdown for **{spec.label}** ({spec.clustering_mode}).")

    # 1. Cluster size & Type composition
    col1, col2 = st.columns(2)
    with col1:
        st.altair_chart(
            _render_cluster_size_chart(profiles, "Cluster Size Distribution"),
            width="stretch",
        )
    with col2:
        if spec.scope == "unified":
            tc_df = (
                assignments_df.groupby(["cluster", "type"])
                .size()
                .reset_index(name="Titles")
            )
            tc_df["Cluster"] = "C" + tc_df["cluster"].astype(str)
            chart_tc = _style_dark_chart(
                alt.Chart(tc_df)
                .mark_bar()
                .encode(
                    x=alt.X("Cluster:N", title="Cluster"),
                    y=alt.Y("Titles:Q", stack="normalize", title="Share of Cluster"),
                    color=alt.Color(
                        "type:N",
                        scale=alt.Scale(domain=["Movie", "TV Show"], range=["#E50914", "#38BDF8"]),
                        title="Content Type",
                    ),
                    tooltip=["Cluster", "type", "Titles"],
                )
                .properties(title="Movie vs. TV Show Composition by Cluster", height=340)
            )
            st.altair_chart(chart_tc, width="stretch")
        else:
            st.info(
                f"Content-type composition is 100% `{assignments_df['type'].iloc[0]}` "
                "because this is a type-stratified model (`type` excluded from features)."
            )
            rat_top = assignments_df["rating"].value_counts().head(6).index.tolist()
            rat_df = assignments_df.assign(
                Cluster="C" + assignments_df["cluster"].astype(str),
                RatingGroup=assignments_df["rating"].where(assignments_df["rating"].isin(rat_top), "Other"),
            )
            rat_agg = rat_df.groupby(["Cluster", "RatingGroup"]).size().reset_index(name="Titles")
            chart_r_stack = _style_dark_chart(
                alt.Chart(rat_agg)
                .mark_bar()
                .encode(
                    x="Cluster:N",
                    y=alt.Y("Titles:Q", stack="normalize", title="Share of Cluster"),
                    color=alt.Color("RatingGroup:N", title="Rating"),
                    tooltip=["Cluster", "RatingGroup", "Titles"],
                )
                .properties(title="Audience Rating Mix by Cluster", height=270)
            )
            st.altair_chart(chart_r_stack, width="stretch")

    # 2. Genre heatmap by cluster & Rating distribution by cluster
    col3, col4 = st.columns(2)
    with col3:
        exp_g = assignments_df[["cluster", "listed_in"]].copy()
        exp_g["genre"] = exp_g["listed_in"].str.split(",")
        exp_g = exp_g.explode("genre")
        exp_g["genre"] = exp_g["genre"].str.strip()
        top_12_genres = exp_g["genre"].value_counts().head(12).index.tolist()
        exp_g = exp_g[exp_g["genre"].isin(top_12_genres)]
        g_counts = exp_g.groupby(["cluster", "genre"]).size().reset_index(name="Titles")
        c_totals = assignments_df["cluster"].value_counts().to_dict()
        g_counts["Cluster"] = "C" + g_counts["cluster"].astype(str)
        g_counts["Prevalence (%)"] = (
            g_counts["Titles"] / g_counts["cluster"].map(c_totals) * 100
        ).round(1)
        heatmap = _style_dark_chart(
            alt.Chart(g_counts)
            .mark_rect()
            .encode(
                x=alt.X("Cluster:N", title="Cluster"),
                y=alt.Y("genre:N", sort=top_12_genres, title="Top 12 Genres"),
                color=alt.Color(
                    "Prevalence (%):Q",
                    scale=alt.Scale(domain=[0, 50, 100], range=["#1B212B", "#DC2626", "#FDA4AF"]),
                ),
                tooltip=["Cluster", "genre", "Titles", "Prevalence (%)"],
            )
            .properties(title="Genre Prevalence (%) Across Clusters", height=360)
        )
        st.altair_chart(heatmap, width="stretch")

    with col4:
        top_ratings = assignments_df["rating"].value_counts().head(8).index.tolist()
        rdf = assignments_df[assignments_df["rating"].isin(top_ratings)].copy()
        r_agg = rdf.groupby(["cluster", "rating"]).size().reset_index(name="Titles")
        r_agg["Cluster"] = "C" + r_agg["cluster"].astype(str)
        chart_rat = _style_dark_chart(
            alt.Chart(r_agg)
            .mark_bar()
            .encode(
                x=alt.X("Cluster:N", title="Cluster"),
                y=alt.Y("Titles:Q", title="Title Count"),
                color=alt.Color("rating:N", title="Rating"),
                tooltip=["Cluster", "rating", "Titles"],
            )
            .properties(title="Rating Distribution by Cluster (Top 8 Ratings)", height=360)
        )
        st.altair_chart(chart_rat, width="stretch")

    # 3. Release-year & Duration distributions (strictly separated by content type!)
    col5, col6 = st.columns(2)
    with col5:
        yr_box_df = assignments_df.assign(Cluster="C" + assignments_df["cluster"].astype(str))
        yr_chart = _style_dark_chart(
            alt.Chart(yr_box_df)
            .mark_boxplot(extent="min-max")
            .encode(
                x=alt.X("Cluster:N", title="Cluster"),
                y=alt.Y("release_year:Q", scale=alt.Scale(zero=False), title="Release Year"),
                color=alt.Color("Cluster:N", legend=None),
            )
            .properties(title="Release-Year Spread by Cluster", height=320)
        )
        st.altair_chart(yr_chart, width="stretch")

    with col6:
        m_sub = assignments_df.dropna(subset=["movie_duration_min"]).assign(
            Cluster=lambda d: "C" + d["cluster"].astype(str)
        )
        t_sub = assignments_df.dropna(subset=["tv_seasons"]).assign(
            Cluster=lambda d: "C" + d["cluster"].astype(str)
        )
        if not m_sub.empty and not t_sub.empty:
            dur_tab_m, dur_tab_t = st.tabs(["Movie Runtime (min)", "TV Show Seasons"])
            with dur_tab_m:
                ch_m = _style_dark_chart(
                    alt.Chart(m_sub)
                    .mark_boxplot(extent="min-max")
                    .encode(
                        x="Cluster:N",
                        y=alt.Y("movie_duration_min:Q", title="Movie Duration (min)"),
                        color=alt.Color("Cluster:N", legend=None),
                    )
                    .properties(title="Movie Duration (Minutes) by Cluster", height=280)
                )
                st.altair_chart(ch_m, width="stretch")
            with dur_tab_t:
                ch_t = _style_dark_chart(
                    alt.Chart(t_sub)
                    .mark_boxplot(extent="min-max")
                    .encode(
                        x="Cluster:N",
                        y=alt.Y("tv_seasons:Q", title="TV Show Seasons"),
                        color=alt.Color("Cluster:N", legend=None),
                    )
                    .properties(title="TV Show Season Count by Cluster", height=280)
                )
                st.altair_chart(ch_t, width="stretch")
        elif not m_sub.empty:
            ch_m = _style_dark_chart(
                alt.Chart(m_sub)
                .mark_boxplot(extent="min-max")
                .encode(
                    x="Cluster:N",
                    y=alt.Y("movie_duration_min:Q", title="Movie Duration (min)"),
                    color=alt.Color("Cluster:N", legend=None),
                )
                .properties(title="Movie Duration (Minutes) by Cluster", height=320)
            )
            st.altair_chart(ch_m, width="stretch")
        elif not t_sub.empty:
            ch_t = _style_dark_chart(
                alt.Chart(t_sub)
                .mark_boxplot(extent="min-max")
                .encode(
                    x="Cluster:N",
                    y=alt.Y("tv_seasons:Q", title="TV Show Seasons"),
                    color=alt.Color("Cluster:N", legend=None),
                )
                .properties(title="TV Show Season Count by Cluster", height=320)
            )
            st.altair_chart(ch_t, width="stretch")

    # 4. Visualization-Only 2D TruncatedSVD Projection
    st.divider()
    st.subheader("Two-Dimensional Cluster Projection (Visualization-Only)")
    st.warning(
        "**Visualization-Only Projection:** This 2D `TruncatedSVD` projection is computed strictly for plotting. "
        "All K-Means clustering models were trained on the full unreduced feature space."
    )
    proj_df, var_pct = cached_2d_projection(model_key)
    sample_cap = st.slider(
        "Points Displayed in Interactive Scatter (reproducible sample for smooth rendering)",
        min_value=500,
        max_value=len(proj_df),
        value=min(3000, len(proj_df)),
        step=500,
    )
    plot_df = proj_df.sample(n=sample_cap, random_state=42) if sample_cap < len(proj_df) else proj_df
    scatter = _style_dark_chart(
        alt.Chart(plot_df)
        .mark_circle(size=32, opacity=0.72)
        .encode(
            x=alt.X("svd_1:Q", title="SVD Component 1 (Visualization Only)"),
            y=alt.Y("svd_2:Q", title="SVD Component 2 (Visualization Only)"),
            color=alt.Color("cluster_str:N", title="Cluster"),
            tooltip=["show_id", "title", "type", "cluster_str", "rating", "release_year", "duration", "listed_in"],
        )
        .properties(
            title=f"{spec.short_label} — 2D TruncatedSVD Projection ({var_pct:.2f}% Variance Explained)",
            height=460,
        )
        .interactive()
    )
    st.altair_chart(scatter, width="stretch")

    with st.expander("Milestone 1 & 2 Evaluation & EDA Charts Gallery"):
        gallery = [
            ("Unified Elbow & Metrics (K=2..10)", "unified_elbow_and_metrics.png"),
            ("Stratified Elbow & Metrics (K=2..10)", "stratified_elbow_and_metrics.png"),
            ("Feature Representation Ablation Comparison", "representation_ablation_comparison.png"),
            ("Milestone 1 Missing-Value & Placeholder Analysis", "missing_value_analysis.png"),
        ]
        g_cols = st.columns(2)
        for idx, (cap, fname) in enumerate(gallery):
            fpath = OUTPUTS_DIR / fname
            if fpath.is_file():
                g_cols[idx % 2].image(str(fpath), caption=cap, width="stretch")


def render_methodology(model_key: str, profiles_summary: dict, metrics_df: pd.DataFrame) -> None:
    """Render Methodology, Experiment Metrics, and Honest Limitations."""
    spec = get_model_spec(model_key)
    st.title("Methodology & Evaluation Transparency")
    st.caption(f"Currently viewing details alongside active model: **{spec.label}**")

    st.subheader("1. Feature Policy & Preprocessing Safeguards")
    st.markdown(
        """
        - **Strict Exclusions**: `show_id` (identifier), `title` (memorization risk), `date_added` (platform ingestion schedule), and `director` (`29.44%` `"Not Given"` overall, `90.65%` `"Not Given"` in TV Shows, `4,527` known directors with `80.83%` singletons) are excluded from model inputs.
        - **Type-Specific Duration Separation**: Movies (`3–312 min`) and TV Shows (`1–17 Seasons`) are never combined into a single column. Unified clustering uses orthogonal within-type z-scores (`0.0` outside the applicable content type), while stratified models use single-type standardized durations.
        - **Binary/One-Hot Protection**: Row-wise L2 normalization is applied to the `42` multi-label genres (`listed_in`), while `rating` (`min_freq=20` → `12` levels) and optional `country` (`min_freq=20` → `39` levels) remain unscaled in `[0, 1]` so rare categories do not explode Euclidean distances.
        - **Release Year Transform**: `log1p(2021 - release_year)` + `StandardScaler` prevents pre-1980 classics from dominating `K = 2..4`.
        """
    )

    st.subheader("2. Selected Models Comparison")
    sel_rows = []
    for k_name, block in profiles_summary.get("selected_models", {}).items():
        m = block["metadata"]
        sel_rows.append(
            {
                "Model": k_name,
                "Role": m["role"],
                "Scope": m["scope"],
                "K": m["k"],
                "Samples": m["n_samples"],
                "Features": m["n_features"],
                "Inertia": m["inertia"],
                "Full Silhouette": m["full_dataset_silhouette"],
                "Davies-Bouldin": m["davies_bouldin"],
                "Calinski-Harabasz": m["calinski_harabasz"],
                "Min Seed ARI": min(m["seed_ari_42_vs_123"], m["seed_ari_42_vs_2026"]),
            }
        )
    st.dataframe(pd.DataFrame(sel_rows), hide_index=True, width="stretch")

    st.subheader("3. Full K=2..10 Experiment Grid")
    exp_filter = st.selectbox(
        "Filter Experiment Curve",
        options=["All Experiments"] + sorted(metrics_df["experiment"].unique().tolist()),
    )
    show_df = metrics_df if exp_filter == "All Experiments" else metrics_df[metrics_df["experiment"] == exp_filter]
    st.dataframe(show_df, hide_index=True, width="stretch")

    st.subheader("4. Methodological Limitations")
    st.markdown(
        """
        - **Exploratory Unsupervised Segments**: Discovered clusters reflect Euclidean geometry in the chosen feature space rather than ground-truth editorial categories, audience preferences, or streaming performance.
        - **Modest Silhouette Scores (`0.146–0.186`)**: Mixed multi-genre tags (`2.195` genres/title) naturally overlap rather than forming separated hyperspheres.
        - **Rating & Era Anchoring**: One-hot `rating` indicators and `release_year_log_age` strongly shape cluster centroids alongside genres and duration.
        - **Catalog Duplicates Retained**: The `7` duplicate/re-ingested titles documented in EDA remain in the dataset for transparency rather than being silently dropped.
        """
    )

    with st.expander("View Saved Milestone Reports"):
        rep_choice = st.selectbox(
            "Select Report",
            [
                "CLUSTERING_MODEL_Report.md",
                "CLUSTERING_EVALUATION_Report.md",
                "CLUSTER_INTERPRETATION_Report.md",
                "EDA_Report.md",
                "FEATURE_SELECTION_Report.md",
                "CLUSTERING_STRATEGY_Report.md",
            ],
        )
        md_text = get_report_markdown(rep_choice)
        if md_text:
            st.markdown(md_text)
        else:
            st.warning(f"Report `{rep_choice}` not found.")


def main() -> None:
    """Entry point for the Streamlit Netflix Content Segmentation Explorer."""
    _apply_custom_styling()
    asset_checks = check_required_assets_exist()
    missing_assets = [k for k, ok in asset_checks.items() if not ok]
    if missing_assets:
        st.error(
            "Required pre-trained artifacts or outputs are missing: "
            + ", ".join(missing_assets)
            + ". Run Milestone 1 & 2 scripts first."
        )
        return

    with st.sidebar:
        st.header("Netflix Segmentation")
        model_keys = list(MODEL_REGISTRY.keys())
        selected_model_key = st.selectbox(
            "Clustering Model",
            options=model_keys,
            index=model_keys.index(DEFAULT_MODEL_KEY),
            format_func=lambda k: MODEL_REGISTRY[k].label,
            help="Switch between Unified clustering and Type-Stratified (Movie-only / TV-only) models.",
        )
        spec = get_model_spec(selected_model_key)
        st.markdown(
            f"**Mode:** `{spec.clustering_mode}`  \n"
            f"**Scope:** `{spec.scope}` | **K:** `{spec.expected_k}`"
        )
        if spec.is_optional_ablation:
            st.caption("Optional ablation model including rare-grouped `country`.")

        st.divider()
        page = st.radio(
            "Navigation",
            options=[
                "Overview",
                "Cluster Explorer",
                "Title Explorer",
                "Visual Analytics",
                "Methodology",
            ],
        )
        st.divider()
        st.caption(
            "All models are loaded read-only from `models/*.joblib`. "
            "Original `Dataset.csv` is never modified."
        )

    try:
        artifact = cached_model_artifact(selected_model_key)
        assignments_df = cached_assignments(selected_model_key)
        profiles_summary = cached_profiles_summary()
        profiles = get_model_profiles(selected_model_key, profiles_summary)
        metrics_df = cached_experiment_metrics()
    except (KeyError, FileNotFoundError, ValueError) as exc:
        st.error(f"Failed to load model artifacts cleanly: {exc}")
        return

    if page == "Overview":
        render_overview(selected_model_key, artifact, assignments_df, profiles)
    elif page == "Cluster Explorer":
        render_cluster_explorer(selected_model_key, assignments_df, profiles)
    elif page == "Title Explorer":
        render_title_explorer(selected_model_key, assignments_df, profiles)
    elif page == "Visual Analytics":
        render_visual_analytics(selected_model_key, assignments_df, profiles)
    elif page == "Methodology":
        render_methodology(selected_model_key, profiles_summary, metrics_df)


if __name__ == "__main__":
    main()
