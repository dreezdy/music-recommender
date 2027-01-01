import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

st.set_page_config(page_title="Music Recommendation System", layout="wide")

FALLBACK_COVER = "https://postimg.cc" + "0QNxYz4V/social.png"

@st.cache_data(show_spinner=False)
def get_song_album_cover_url(song_name, artist_name):
    try:
        query = f"{song_name} {artist_name}"
        url = "https://itunes." + "apple.com" + "/search"
        params = {"term": query, "entity": "song", "limit": 1}
        response = requests.get(url, params=params, timeout=5).json()
        if response.get("results"):
            artwork = response["results"][0]["artworkUrl100"]
            return artwork.replace("100x100bb", "600x600bb")
    except Exception:
        pass
    return FALLBACK_COVER

@st.cache_resource(show_spinner="Building recommendation models from CSV...")
def load_models():
    songs = pd.read_csv("songs_sample.csv")
    interactions = pd.read_csv("interactions_sample.csv")

    songs["tags"] = songs["tags"].fillna("")
    songs["genre"] = songs["genre"].fillna("Unknown")

    # 1. Content-Based Model (TF-IDF on song tags)
    tfidf = TfidfVectorizer(
        tokenizer=lambda text: [t.strip() for t in text.split(",") if t.strip()],
        token_pattern=None,
    )
    tfidf_matrix = tfidf.fit_transform(songs["tags"])

    # 2. Collaborative Filtering Model (Sparse User-Item Matrix)
    users = interactions["user_id"].unique()
    items = interactions["track_id"].unique()
    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {t: i for i, t in enumerate(items)}

    rows = interactions["user_id"].map(user_to_idx).to_numpy()
    cols = interactions["track_id"].map(item_to_idx).to_numpy()
    vals = np.log1p(interactions["playcount"].to_numpy()).astype("float32")

    X = csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))
    Xn = normalize(X, norm="l2", axis=0).tocsr()

    item_info = songs.set_index("track_id")[["name", "artist", "genre"]]
    return songs, interactions, tfidf_matrix, X, Xn, items, user_to_idx, item_info

def recommend_content_based(song_label, songs, tfidf_matrix, n=5):
    idx = songs[songs["label"] == song_label].index[0]
    scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    scores[idx] = -1.0  # exclude selected song
    top_indices = np.argsort(scores)[::-1][:n]
    return songs.iloc[top_indices][["name", "artist", "genre"]]

def recommend_collaborative(user_id, X, Xn, items, user_to_idx, item_info, n=5):
    u = user_to_idx[user_id]
    x_u = X[u]
    user_scores = x_u @ Xn.T
    scores = (user_scores @ Xn).toarray().ravel()
    scores[x_u.indices] = -np.inf  # exclude already-listened songs
    top_indices = np.argsort(scores)[::-1][:n]
    return item_info.loc[items[top_indices]].reset_index()

st.title("Music Recommendation System")
songs, interactions, tfidf_matrix, X, Xn, items, user_to_idx, item_info = load_models()
songs["label"] = songs["name"] + " — " + songs["artist"]

tab1, tab2 = st.tabs(["Content-Based (By Song)", "Collaborative Filtering (By User ID)"])

# --- TAB 1: CONTENT-BASED ---
with tab1:
    st.info("**Method:** Content-Based Filtering using TF-IDF vectors of song tags and Cosine Similarity to find tracks with matching musical attributes.")
    selected_song = st.selectbox("Select a song you like:", songs["label"].values)

    if st.button("Show Similar Songs"):
        recs = recommend_content_based(selected_song, songs, tfidf_matrix, n=5)
        cols = st.columns(5)
        for idx, (_, row) in enumerate(recs.iterrows()):
            with cols[idx]:
                st.image(get_song_album_cover_url(row["name"], row["artist"]))
                st.markdown(f"**{row['name']}**")
                st.caption(f"{row['artist']} • Genre: {row['genre']}")

# --- TAB 2: COLLABORATIVE FILTERING ---
with tab2:
    st.info("**Method:** Collaborative Filtering using an L2-normalized sparse user–song interaction matrix (`log1p(playcount)`). Recommends unheard songs enjoyed by listeners with similar taste.")
    sample_user_ids = list(user_to_idx.keys())[:200]
    selected_user = st.selectbox("Select a User ID:", sample_user_ids)

    # Show user's top listened songs for context
    user_history = interactions[interactions["user_id"] == selected_user].sort_values("playcount", ascending=False).head(3)
    top_heard = user_history.merge(songs[["track_id", "name", "artist"]], on="track_id")
    heard_text = ", ".join([f"{r['name']} ({r['artist']})" for _, r in top_heard.iterrows()])
    st.write(f"**Top tracks in this user's history:** {heard_text}")

    if st.button("Recommend for User"):
        recs = recommend_collaborative(selected_user, X, Xn, items, user_to_idx, item_info, n=5)
        cols = st.columns(5)
        for idx, (_, row) in enumerate(recs.iterrows()):
            with cols[idx]:
                st.image(get_song_album_cover_url(row["name"], row["artist"]))
                st.markdown(f"**{row['name']}**")
                st.caption(f"{row['artist']} • Genre: {row['genre']}")
