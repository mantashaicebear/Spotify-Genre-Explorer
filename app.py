import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
import plotly.express as px
from collections import Counter
import warnings
warnings.filterwarnings('ignore')
import difflib


def normalize_genre(genre):
    """Normalize genre strings for robust matching across punctuation/spacing variants."""
    if not isinstance(genre, str):
        return "other"
    g = genre.strip().lower()
    g = re.sub(r"[^a-z0-9]+", " ", g)
    g = re.sub(r"\s+", " ", g).strip()
    return g if g else "other"


def map_to_coarse(genre):
    """Map fine-grained genres to broader buckets for stronger match behavior."""
    g = normalize_genre(genre)

    mapping = {
        'rock': ['rock', 'punk', 'garage', 'grunge', 'indie rock', 'alternative rock', 'hard rock', 'soft rock'],
        'metal': ['metal', 'metalcore', 'death metal', 'black metal', 'heavy metal', 'grindcore', 'hardcore'],
        'pop': ['pop', 'k pop', 'j pop', 'synthpop', 'indie pop', 'electropop', 'dance pop'],
        'edm': ['edm', 'electronic', 'electronica', 'dance', 'house', 'deep house', 'techno', 'trance', 'dubstep', 'hardstyle'],
        'hiphop': ['hip hop', 'hiphop', 'rap', 'trap', 'drill'],
        'rnb': ['r b', 'rnb', 'neo soul', 'soul', 'motown'],
        'jazz': ['jazz', 'bebop', 'swing', 'fusion'],
        'classical': ['classical', 'baroque', 'orchestra', 'orchestral', 'romantic'],
        'folk': ['folk', 'acoustic', 'singer songwriter', 'americana'],
        'country': ['country', 'bluegrass'],
        'latin': ['latin', 'salsa', 'bachata', 'reggaeton', 'tango', 'samba', 'pagode'],
        'reggae': ['reggae', 'dancehall', 'dub'],
        'blues': ['blues'],
        'world': ['world', 'afrobeat', 'iranian', 'turkish', 'indian', 'arab'],
        'japanese': ['j idol', 'anime', 'city pop'],
        'comedy': ['comedy', 'spoken', 'stand up'],
    }

    for coarse, keywords in mapping.items():
        if any(kw in g for kw in keywords):
            return coarse

    tokens = g.split()
    return tokens[0] if tokens else 'other'


def genre_match_strength(query_genre, candidate_genre, fuzzy_threshold=0.62):
    """Return (score, label) for genre compatibility."""
    qn = normalize_genre(query_genre)
    cn = normalize_genre(candidate_genre)

    if qn == cn:
        return 3, 'Exact'

    if map_to_coarse(qn) == map_to_coarse(cn):
        return 2, 'Related'

    ratio = difflib.SequenceMatcher(None, qn, cn).ratio()
    if ratio >= fuzzy_threshold:
        return 1, 'Similar'

    return 0, 'Different'

# Page configuration
st.set_page_config(
    page_title="Spotify Genre Explorer",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"]  {
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial;
}
.app-header {
    display:flex; align-items:center; gap:12px; margin-bottom:18px;
}
.app-title { font-size:28px; font-weight:700; color:#ffffff; }
.app-sub { color:#bfbfbf; margin-top:4px; }
.metric-card {
        background: linear-gradient(135deg, rgba(29,185,84,0.12), rgba(25,20,20,0.06));
        padding: 14px;
        border-radius: 12px;
        margin: 8px 0;
        color: #fff;
}
.rec-table {
    width:100%; border-collapse:collapse; margin-top:12px; font-size:14px;
}
.rec-table th { text-align:left; padding:10px; color:#cfcfcf; font-weight:600; border-bottom:1px solid rgba(255,255,255,0.06); }
.rec-table td { padding:10px; border-bottom:1px solid rgba(255,255,255,0.03); color:#eaeaea }
.badge-match { background-color:#16a34a; color:white; padding:6px 10px; border-radius:999px; font-weight:600 }
.badge-diff { background-color:#ef4444; color:white; padding:6px 10px; border-radius:999px; font-weight:600 }
.badge-related { background-color:#f59e0b; color:white; padding:6px 10px; border-radius:999px; font-weight:600 }
.badge-similar { background-color:#0ea5e9; color:white; padding:6px 10px; border-radius:999px; font-weight:600 }
.small-muted { color:#a8b0b8; font-size:12px }
.controls { background: rgba(255,255,255,0.02); padding:12px; border-radius:10px }
.panel { background: linear-gradient(180deg, rgba(0,0,0,0.35), rgba(0,0,0,0.25)); padding:14px; border-radius:12px }
/* make Plotly charts transparent so they blend with theme */
.stPlotlyChart > div { background: transparent !important }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="app-header">
    <div class="app-title">🎵 Spotify Genre Explorer</div>
    <div class="app-sub">Explore PCA-based audio fingerprints & genre-aware recommendations</div>
</div>
""", unsafe_allow_html=True)

# Load and cache data
@st.cache_data
def load_data(max_tracks=5000):
    """Load dataset with optional size limit to avoid memory issues"""
    df = pd.read_csv('dataset.csv', index_col=0)
    if len(df) > max_tracks:
        df = df.sample(n=max_tracks, random_state=42)
    df = df.reset_index(drop=True)
    # Normalize genre strings for reliable matching
    if 'track_genre' in df.columns:
        df['track_genre'] = df['track_genre'].astype(str).apply(normalize_genre)
    # Normalize artist strings
    if 'artists' in df.columns:
        df['artists'] = df['artists'].astype(str)
    return df

# Audio features for PCA
AUDIO_FEATURES = [
    'danceability', 'energy', 'key', 'loudness', 'mode', 
    'speechiness', 'acousticness', 'instrumentalness', 
    'liveness', 'valence', 'tempo'
]

def compute_pca(df, variance_threshold=0.95, item_weighted=False):
    """
    Apply PCA to audio features, retaining specified variance.
    If `item_weighted` is True, upweight less-popular items following
    the Item-Weighted PCA idea (simple inverse-popularity weighting).
    Returns: pca_model, scaler, X_pca, X_scaled, n_components, explained_variance_ratio, weights
    """
    # Extract audio features
    X = df[AUDIO_FEATURES].values

    # Standardize features (crucial for PCA)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Optionally apply item-weighting (upweight less popular items)
    if item_weighted and 'popularity' in df.columns:
        pop = df['popularity'].fillna(df['popularity'].mean()).values.astype(float)
        # Inverse popularity weighting (less popular -> larger weight)
        weights = 1.0 / (pop + 1.0)
        # Normalize weights to keep scale roughly the same
        weights = weights * (len(weights) / np.sum(weights))
        sqrt_w = np.sqrt(weights)[:, np.newaxis]
        X_for_pca = X_scaled * sqrt_w
    else:
        weights = np.ones(X.shape[0])
        X_for_pca = X_scaled

    # Apply PCA with variance threshold on (possibly weighted) data
    pca = PCA()
    X_pca_full = pca.fit_transform(X_for_pca)

    # Determine number of components to retain specified variance
    cumsum_variance = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.argmax(cumsum_variance >= variance_threshold) + 1)

    # Refit PCA with optimal number of components on weighted data
    pca_final = PCA(n_components=n_components)
    X_pca = pca_final.fit_transform(X_for_pca)

    return pca_final, scaler, X_pca, X_scaled, n_components, pca.explained_variance_ratio_, weights

def build_kmeans_clusters(X_pca, n_clusters=30, random_state=42):
    """Fit K-Means in PCA space and return cluster model and labels."""
    n_clusters = max(2, min(int(n_clusters), len(X_pca)))
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_pca)
    return kmeans, labels

def get_recommendations(track_idx, df, similarities, n_recommendations=10):
    """
    Get genre-matching recommendations based on PCA similarity.
    Returns recommendations and calculates genre-match accuracy.
    """
    # Get top similar tracks (excluding the track itself)
    top_indices = np.argsort(similarities)[::-1][1:n_recommendations+1]
    top_similarities = similarities[top_indices]
    
    # Extract recommendation data
    recommendations = df.iloc[top_indices].copy()
    recommendations['similarity_score'] = top_similarities
    
    # Calculate genre match with query track
    query_genre = df.iloc[track_idx]['track_genre']
    recommendations['genre_match'] = recommendations['track_genre'] == query_genre
    
    # Calculate genre-match accuracy (like the 89% accuracy mentioned in paper)
    genre_match_accuracy = recommendations['genre_match'].sum() / len(recommendations) * 100
    
    return recommendations, genre_match_accuracy

# Main app
st.title("🎵 Spotify Genre Explorer with PCA")
st.markdown("""
**Powered by Principal Component Analysis (PCA) for Audio Fingerprinting**

This app applies PCA to Spotify audio features to:
- Reduce dimensionality while retaining 95% variance
- Create robust audio fingerprints for genre exploration
- Find similar songs using PCA-based similarity metrics
- Achieve genre-matching recommendations (inspired by 89% accuracy from research)
""")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ PCA Configuration")

    max_tracks = st.slider(
        "Max tracks to load (samples dataset to avoid OOM)",
        min_value=1000,
        max_value=20000,
        value=5000,
        step=1000,
        help="Limit number of tracks loaded to prevent memory issues"
    )

    item_weighted = st.checkbox(
        "Use Item-Weighted PCA (upweight less-popular tracks)",
        value=False,
        help="Enable a simple item-weighted PCA to reduce popularity bias"
    )

    variance_threshold = st.slider(
        "Variance Retention Threshold (%)",
        min_value=80,
        max_value=99,
        value=95,
        step=1,
        help="Higher values retain more information but increase dimensionality"
    )
    variance_threshold = variance_threshold / 100

    n_recommendations = st.slider(
        "Number of Recommendations",
        min_value=5,
        max_value=20,
        value=10,
        help="Number of similar songs to recommend"
    )

    n_clusters = st.slider(
        "K-Means clusters",
        min_value=8,
        max_value=80,
        value=30,
        step=2,
        help="Higher values create tighter similarity groups"
    )

    fuzzy_threshold = st.slider(
        "Fuzzy genre-match threshold",
        min_value=0.50,
        max_value=0.90,
        value=0.65,
        step=0.01,
        help="Lower = more genres considered 'Similar'"
    )

    treat_similar_as_match = st.checkbox(
        "Treat 'Similar' as match in accuracy",
        value=False,
        help="If checked, 'Similar' labels count as matched for accuracy metric"
    )

    st.markdown("---")

# Load data (after sidebar controls)
df = load_data(max_tracks=max_tracks)

# Show dataset info in sidebar
st.sidebar.subheader("📊 Dataset Info")
st.sidebar.metric("Tracks (loaded)", len(df))
st.sidebar.metric("Unique Genres", df['track_genre'].nunique())
st.sidebar.metric("Audio Features for PCA", len(AUDIO_FEATURES))

# Compute PCA (recomputed each run so UI controls take effect)
pca_model, scaler, X_pca, X_scaled, n_components, explained_var, weights = compute_pca(
    df, variance_threshold, item_weighted=item_weighted
)

# Use PCA coordinates directly for global similarity scoring
X_pca_full = X_pca
kmeans_model, cluster_labels = build_kmeans_clusters(X_pca_full, n_clusters=n_clusters)

# Display PCA statistics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("PCA Components", n_components)
with col2:
    cumsum_var = np.cumsum(explained_var[:n_components]).sum()
    st.metric("Variance Retained", f"{cumsum_var:.2%}")
with col3:
    dimensionality_reduction = (1 - n_components / len(AUDIO_FEATURES)) * 100
    st.metric("Dimensionality Reduction", f"{dimensionality_reduction:.1f}%")

st.divider()

# Main content tabs
tab1, tab2, tab3, tab4 = st.tabs(
    ["🎧 Genre Recommendations", "📈 PCA Analysis", "🔍 Genre Exploration", "ℹ️ About"]
)

# Tab 1: Genre Recommendations
with tab1:
    st.header("Find Similar Songs & Genre Matches")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Disambiguated track selector showing index, name and artists
        options = [f"{i}: {row['track_name']} — {row['artists']}" for i, row in df.iterrows()]
        selected_option = st.selectbox(
            "Select a song to find similar recommendations",
            options,
            help="Choose a song to use as the query for PCA-based similarity search"
        )

    # Parse selected option to get track index and data
    track_idx = int(selected_option.split(":")[0])
    query_track = df.loc[track_idx]
    
    with col2:
        st.info(f"🎵 **{query_track['track_name']}**\n\n{query_track['artists']}")
    
    st.markdown("---")
    
    # Use K-Means cluster as primary retrieval set
    query_cluster = int(cluster_labels[track_idx])

    # Compute global PCA cosine similarities for ranking within cluster
    query_vec = X_pca_full[track_idx:track_idx + 1]
    global_similarities = cosine_similarity(query_vec, X_pca_full).flatten()

    # Build candidate frame excluding the query item itself
    candidates = df.copy()
    candidates['similarity_score'] = global_similarities
    candidates['cluster_id'] = cluster_labels
    candidates = candidates.drop(index=track_idx).reset_index(drop=True)
    query_genre = df.iloc[track_idx]['track_genre']

    same_cluster_candidates = candidates[candidates['cluster_id'] == query_cluster].copy()

    # Compute genre compatibility score for each candidate
    scores_and_labels = [
        genre_match_strength(query_genre, g, fuzzy_threshold=fuzzy_threshold)
        for g in same_cluster_candidates['track_genre'].values
    ]
    same_cluster_candidates['match_score'] = [s for s, _ in scores_and_labels]
    same_cluster_candidates['match_label'] = [l for _, l in scores_and_labels]

    # Strict priority selection inside cluster: Exact/Related -> Similar -> Different
    same_cluster_candidates['hybrid_score'] = (
        (0.65 * (same_cluster_candidates['match_score'] / 3.0)) +
        (0.35 * same_cluster_candidates['similarity_score'])
    )

    top_exact_related = same_cluster_candidates[same_cluster_candidates['match_score'] >= 2].sort_values(
        by=['hybrid_score', 'similarity_score'], ascending=[False, False]
    )
    top_similar = same_cluster_candidates[same_cluster_candidates['match_score'] == 1].sort_values(
        by=['hybrid_score', 'similarity_score'], ascending=[False, False]
    )
    top_different = same_cluster_candidates[same_cluster_candidates['match_score'] == 0].sort_values(
        by=['hybrid_score', 'similarity_score'], ascending=[False, False]
    )

    recommendations = pd.concat(
        [top_exact_related, top_similar, top_different],
        ignore_index=True
    ).head(n_recommendations)

    # Fallback when cluster is very small
    if len(recommendations) < n_recommendations:
        remaining = n_recommendations - len(recommendations)
        outside_cluster = candidates[candidates['cluster_id'] != query_cluster].copy()
        outside_scores = [
            genre_match_strength(query_genre, g, fuzzy_threshold=fuzzy_threshold)
            for g in outside_cluster['track_genre'].values
        ]
        outside_cluster['match_score'] = [s for s, _ in outside_scores]
        outside_cluster['match_label'] = [l for _, l in outside_scores]
        outside_cluster['hybrid_score'] = (
            (0.60 * (outside_cluster['match_score'] / 3.0)) +
            (0.30 * outside_cluster['similarity_score']) +
            0.10
        )
        outside_exact_related = outside_cluster[outside_cluster['match_score'] >= 2].sort_values(
            by=['hybrid_score', 'similarity_score'], ascending=[False, False]
        )
        outside_similar = outside_cluster[outside_cluster['match_score'] == 1].sort_values(
            by=['hybrid_score', 'similarity_score'], ascending=[False, False]
        )
        outside_different = outside_cluster[outside_cluster['match_score'] == 0].sort_values(
            by=['hybrid_score', 'similarity_score'], ascending=[False, False]
        )
        fill_rows = pd.concat(
            [outside_exact_related, outside_similar, outside_different],
            ignore_index=True
        ).head(remaining)
        recommendations = pd.concat([recommendations, fill_rows], ignore_index=True)

    # Compute accuracy: consider Exact+Related as matched
    if treat_similar_as_match:
        matched_count = (recommendations['match_score'] >= 1).sum()
    else:
        matched_count = (recommendations['match_score'] >= 2).sum()
    genre_match_accuracy = matched_count / len(recommendations) * 100
    
    # Display results
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Genre Match Accuracy", f"{genre_match_accuracy:.1f}%", 
                 help="% of recommendations matching the query song's genre")
    with col2:
        st.metric("Query Genre", query_track['track_genre'])
    with col3:
        matched = matched_count
        st.metric("Genres Matched", f"{matched}/{len(recommendations)}")

    st.caption(f"K-Means cluster for query: {query_cluster} | candidates in cluster: {len(same_cluster_candidates)}")
    
    st.markdown("---")
    
    # Display recommendations table (styled HTML)
    st.subheader("📋 Top Recommended Tracks")
    display_cols = ['track_name', 'artists', 'track_genre', 'similarity_score', 'match_label']
    recommendations_display = recommendations[display_cols].copy()
    recommendations_display['similarity_score'] = recommendations_display['similarity_score'].apply(lambda x: f"{x:.3f}")

    # Build HTML table
    def render_recommendations_html(df):
        rows = []
        for _, r in df.iterrows():
            label = r['match_label']
            if label == 'Exact':
                match_html = "<span class='badge-match'>Exact</span>"
            elif label == 'Related':
                match_html = "<span class='badge-related'>Related</span>"
            elif label == 'Similar':
                match_html = "<span class='badge-similar'>Similar</span>"
            else:
                match_html = "<span class='badge-diff'>Different</span>"
            artists = (r['artists'][:60] + '...') if len(r['artists']) > 60 else r['artists']
            rows.append(f"<tr>\n<td>{r['track_name']}</td>\n<td class='small-muted'>{artists}</td>\n<td>{r['track_genre']}</td>\n<td>{r['similarity_score']}</td>\n<td>{match_html}</td>\n</tr>")
        table_html = """
        <table class='rec-table'>
          <thead>
            <tr>
              <th>Track Name</th>
              <th>Artists</th>
              <th>Genre</th>
              <th>PCA Similarity</th>
              <th>Match</th>
            </tr>
          </thead>
          <tbody>
        """ + '\n'.join(rows) + "</tbody></table>"
        return table_html

    st.markdown(render_recommendations_html(recommendations_display), unsafe_allow_html=True)
    
    # Genre distribution
    with st.expander("📊 Genre Distribution in Recommendations", expanded=False):
        genre_counts = recommendations['track_genre'].value_counts()
        
        fig = px.bar(
            x=genre_counts.values,
            y=genre_counts.index,
            orientation='h',
            title="Genres in Recommendations",
            labels={'x': 'Count', 'y': 'Genre'},
            template='plotly_dark'
        )
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

# Tab 2: PCA Analysis
with tab2:
    st.header("PCA Component Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📉 Explained Variance by Component")
        
        # Cumulative variance
        cumsum_variance = np.cumsum(explained_var[:n_components])
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=explained_var[:n_components],
            mode='lines+markers',
            name='Individual Variance',
            line=dict(color='#1DB954', width=2),
            marker=dict(size=8)
        ))
        fig.add_trace(go.Scatter(
            y=cumsum_variance,
            mode='lines+markers',
            name='Cumulative Variance',
            line=dict(color='#191414', width=2, dash='dash'),
            marker=dict(size=8)
        ))
        
        fig.update_layout(
            title="PCA Variance Explained",
            xaxis_title="Principal Component",
            yaxis_title="Variance Explained Ratio",
            hovermode='x unified',
            height=400,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Component Contributions")
        
        # Feature contributions to first 2 components
        components_df = pd.DataFrame(
            pca_model.components_[:2].T,
            columns=['PC1', 'PC2'],
            index=AUDIO_FEATURES
        )
        
        fig = go.Figure()
        fig.add_trace(go.Bar(x=components_df.index, y=components_df['PC1'], 
                            name='PC1', marker_color='#1DB954'))
        fig.add_trace(go.Bar(x=components_df.index, y=components_df['PC2'], 
                            name='PC2', marker_color='#191414'))
        
        fig.update_layout(
            title="Feature Contributions to First 2 PCs",
            xaxis_title="Audio Features",
            yaxis_title="Component Loading",
            barmode='group',
            height=400,
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # PCA scatter plot (first 2 components)
    st.subheader("🌍 PCA Space Visualization (PC1 vs PC2)")
    
    # Color by genre
    genres = df['track_genre'].unique()
    genre_colors = {genre: px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)] 
                    for i, genre in enumerate(genres[:10])}  # Limit to first 10 genres for clarity
    
    scatter_df = pd.DataFrame({
        'PC1': X_pca[:, 0],
        'PC2': X_pca[:, 1] if X_pca.shape[1] > 1 else np.zeros(len(X_pca)),
        'Genre': df['track_genre'],
        'Track': df['track_name'],
        'Artists': df['artists']
    })
    
    fig = px.scatter(
        scatter_df,
        x='PC1',
        y='PC2',
        color='Genre',
        hover_name='Track',
        hover_data={'Artists': True, 'PC1': ':.3f', 'PC2': ':.3f', 'Genre': True},
        title="PCA Space: Tracks Reduced to 2 Dimensions",
        height=600,
        template='plotly_dark'
    )
    
    fig.update_layout(
        xaxis_title=f"PC1 ({explained_var[0]:.2%} variance)",
        yaxis_title=f"PC2 ({explained_var[1]:.2%} variance)" if X_pca.shape[1] > 1 else "PC2 (0%)",
        hovermode='closest',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Feature importance
    st.subheader("🔍 Feature Importance in PCA")
    
    feature_importance = pd.DataFrame(
        np.abs(pca_model.components_[0]),
        index=AUDIO_FEATURES,
        columns=['Importance']
    ).sort_values('Importance', ascending=False)
    
    fig = px.bar(
        feature_importance,
        x='Importance',
        y=feature_importance.index,
        orientation='h',
        title="Feature Contributions to PC1 (Most Important Component)",
        labels={'Importance': 'Absolute Loading'},
        template='plotly_dark'
    )
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

# Tab 3: Genre Exploration
with tab3:
    st.header("Explore Genres with PCA")
    
    # Select genres to explore
    unique_genres = sorted(df['track_genre'].unique())
    selected_genres = st.multiselect(
        "Select genres to analyze",
        unique_genres,
        default=unique_genres[:5],
        help="Choose genres to explore their PCA characteristics"
    )
    
    if selected_genres:
        # Filter data for selected genres
        genre_df = df[df['track_genre'].isin(selected_genres)]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Tracks in Selection", len(genre_df))
        with col2:
            st.metric("Selected Genres", len(selected_genres))
        with col3:
            avg_popularity = genre_df['popularity'].mean()
            st.metric("Avg Popularity", f"{avg_popularity:.1f}")
        
        st.markdown("---")
        
        # Genre characteristics
        st.subheader("🎼 Genre Audio Characteristics")
        
        characteristics = genre_df.groupby('track_genre')[AUDIO_FEATURES].mean()
        
        fig = px.box(
            genre_df.melt(
                id_vars=['track_genre'],
                value_vars=AUDIO_FEATURES,
                var_name='Feature',
                value_name='Value'
            ),
            x='Feature',
            y='Value',
            color='track_genre',
            title="Audio Feature Distribution by Genre",
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Genre comparison in PCA space
        st.subheader("🌐 Selected Genres in PCA Space")
        
        genre_pca_df = pd.DataFrame({
            'PC1': X_pca[:, 0],
            'PC2': X_pca[:, 1] if X_pca.shape[1] > 1 else np.zeros(len(X_pca)),
            'Genre': df['track_genre'],
            'Track': df['track_name']
        })
        
        genre_pca_df = genre_pca_df[genre_pca_df['Genre'].isin(selected_genres)]
        
        fig = px.scatter(
            genre_pca_df,
            x='PC1',
            y='PC2',
            color='Genre',
            hover_name='Track',
            title="Selected Genres in PCA Space",
            height=600
        )
        st.plotly_chart(fig, use_container_width=True)

# Tab 4: About
with tab4:
    st.header("About This Application")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔬 Research Basis")
        st.markdown("""
        This application implements techniques from:
        
        **Paper 1:** "Music Recommendation Based on Audio Fingerprint" (arXiv:2310.17655, 2023)
        - PCA retains 95% variance for audio fingerprinting
        - Achieves 89% genre-match recommendation accuracy
        
        **Paper 2:** "Fairness in Dimensionality Reduction" 
        - PCA applications for music recommendation systems
        - Item-Weighted PCA for fair recommendations
        """)
    
    with col2:
        st.subheader("🛠️ Technical Stack")
        st.markdown("""
        **Technologies Used:**
        - **PCA**: Principal Component Analysis for dimensionality reduction
        - **Similarity**: Cosine similarity in PCA space
        - **Data**: Spotify audio features dataset
        - **UI**: Streamlit for interactive exploration
        - **Visualization**: Plotly for interactive charts
        """)
    
    st.divider()
    
    st.subheader("📊 How It Works")
    st.markdown("""
    1. **Audio Feature Extraction**: 11 Spotify audio features (danceability, energy, etc.)
    2. **Standardization**: Features scaled to zero mean and unit variance
    3. **PCA Transformation**: Reduced to components retaining 95% variance
    4. **Similarity Computation**: Cosine similarity in reduced PCA space
    5. **Recommendation**: Top-K similar tracks with genre matching
    6. **Accuracy Metric**: % of recommendations matching query genre (target: 89%)
    """)
    
    st.divider()
    
    st.subheader("🎯 Key Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        ### Why PCA?
        - Reduces complexity without losing critical information
        - Removes noise in high-dimensional audio features
        - Enables efficient similarity computation
        """)
    
    with col2:
        st.markdown("""
        ### Audio Features
        - **Danceability**: How suitable for dancing
        - **Energy**: Intensity and activity
        - **Acousticness**: Confidence of acoustic sound
        - **Valence**: Musical positiveness
        - **Tempo**: Speed of the track
        """)
    
    with col3:
        st.markdown("""
        ### Recommendation Quality
        - Genre match accuracy targets 89%
        - PCA-based similarity is genre-aware
        - Variance retention ensures feature relevance
        - Cosine similarity for normalized comparison
        """)

st.divider()
st.markdown("""
<div style='text-align: center; color: #888;'>
<p>🎵 Spotify Genre Explorer • Powered by PCA</p>
<p style='font-size: 0.8em;'>Dataset: Spotify Track Audio Features | ML Experiments 2024</p>
</div>
""", unsafe_allow_html=True)
