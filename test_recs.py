import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from difflib import SequenceMatcher

AUDIO_FEATURES = ['danceability','energy','key','loudness','mode','speechiness','acousticness','instrumentalness','liveness','valence','tempo']

def map_to_coarse(g):
    if not isinstance(g, str):
        return 'other'
    g = g.lower()
    mapping = {
        'rock': ['rock', 'hard-rock', 'soft-rock', 'punk', 'punk-rock', 'garage', 'progressive', 'metal', 'hardcore'],
        'pop': ['pop', 'adult-pop', 'adult contemporary', 'dance-pop'],
        'edm': ['edm', 'electronic', 'electronica', 'trance', 'electro', 'house', 'techno', 'dance'],
        'hiphop': ['hip', 'hop', 'rap', 'trap', 'hip-hop', 'hiphop'],
        'acoustic': ['acoustic', 'singer-songwriter', 'folk'],
        'jazz': ['jazz', 'swing', 'bebop'],
        'classical': ['classical', 'orchestra', 'baroque'],
        'rnb': ['r&b', 'rnb', 'soul'],
        'country': ['country'],
        'metal': ['metal', 'heavy metal', 'death metal'],
        'idol': ['idol'],
        'house': ['house', 'deep-house', 'chicago-house'],
    }
    for coarse, keywords in mapping.items():
        for kw in keywords:
            if kw in g:
                return coarse
    if '-' in g:
        return g.split('-')[0]
    tokens = g.split()
    return tokens[0] if tokens else g


def match_label(query_genre, cand_genre):
    qg = str(query_genre).lower()
    cg = str(cand_genre).lower()
    if cg == qg:
        return 'Exact'
    if map_to_coarse(cg) == map_to_coarse(qg):
        return 'Related'
    if SequenceMatcher(None, qg, cg).ratio() >= 0.65:
        return 'Similar'
    return 'Different'


df = pd.read_csv('dataset.csv', index_col=0).reset_index(drop=True)
df['track_genre'] = df['track_genre'].astype(str).str.strip().str.lower()

# sample some tracks
n_samples = 20
np.random.seed(42)
indices = np.random.choice(len(df), size=min(n_samples, len(df)), replace=False)

# compute PCA
X = df[AUDIO_FEATURES].values
scaler = StandardScaler(); Xs = scaler.fit_transform(X)
pca = PCA(n_components=5); Xp = pca.fit_transform(Xs)
nn = NearestNeighbors(metric='cosine').fit(Xp)

for idx in indices:
    dists, inds = nn.kneighbors(Xp[idx:idx+1], n_neighbors=11)
    inds = inds[0]
    neigh_genres = df.loc[inds[1:6],'track_genre'].values
    labels = [match_label(df.loc[idx,'track_genre'], g) for g in neigh_genres]
    print(f"Query idx {idx} | genre: {df.loc[idx,'track_genre']} -> neighbor labels: {labels} | neighbor genres: {neigh_genres}")

# summary counts
all_labels = []
for idx in indices:
    dists, inds = nn.kneighbors(Xp[idx:idx+1], n_neighbors=11)
    neigh_genres = df.loc[inds[0][1:11],'track_genre'].values
    labels = [match_label(df.loc[idx,'track_genre'], g) for g in neigh_genres]
    all_labels.extend(labels)

from collections import Counter
print('Summary label counts:', Counter(all_labels))
