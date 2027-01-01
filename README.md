# Personalised Music Recommendation System

An end-to-end machine learning music recommender built with Python, Scikit-learn, SciPy, and Streamlit. The system implements and compares **Content-Based Filtering** (TF-IDF + Cosine Similarity over song tags) and **Collaborative Filtering** (L2-normalized sparse user–item interaction matrix) on the Million Song Dataset, complete with an interactive web UI and live album artwork retrieval via the iTunes Search API.

---

## Features

- **Dual Recommendation Modes:**
  - **Content-Based Filtering (By Song):** Finds tracks with matching musical attributes using TF-IDF vectorisation and cosine similarity over descriptive song tags.
  - **Collaborative Filtering (By User ID):** Recommends previously unheard songs enjoyed by listeners with similar taste using a `log1p(playcount)` sparse user–item matrix.
- **Interactive Streamlit Web App:** Displays top-5 song recommendations with high-resolution album covers, artist names, genre labels, user listening history context, and on-screen method explanations.
- **Leak-Free Offline Evaluation:** Benchmarks Collaborative Filtering and Content-Based Filtering against a Popularity baseline using an 80/20 per-user train/test split (`Precision@10`, `Recall@10`, and `Catalog Coverage`).

---

## Dataset Overview

**Million Song Dataset + Spotify + Last.fm** on Kaggle (by `undefinenull`):
https://www.kaggle.com/datasets/undefinenull/million-song-dataset-spotify-lastfm

Licence: **CC BY-NC 4.0** (credit required, non-commercial use only). Used here for academic, non-commercial purposes.

- **Raw scale:** 50,683 tracks and about 9.71M user–song interactions from about 962,000 users (`Music Info.csv` and `User Listening History.csv`). My downloaded copy also contained 4.1M repeated rows, which were removed, along with 240 malformed rows.
- **Filtered sample (`SEED = 42`):** 20,000 users and 15,921 songs, totalling **748,830 interactions** (99.76% sparse). Users come from those with at least 20 songs, and songs from those with at least 50 listeners, in the full data.
- **Not included:** the full files (the listening history is over 800 MB). Only the two sample CSVs are in this repository. Download the full dataset from the link above to rerun the notebook.
- **Privacy:** every `user_id` is a pseudonymous hash, with no personal details.

---

## Model Evaluation Results (K = 10, 2,000 Test Users)

| Model Approach | Precision@10 | Recall@10 | Catalog Coverage |
| :--- | :---: | :---: | :---: |
| **Popularity Baseline** | 0.0204 | 0.0266 | 0.2% |
| **Content-Based Filtering (TF-IDF Tags)** | 0.0312 | 0.0436 | 34.2% |
| **Collaborative Filtering (Sparse Cosine)** | **0.1785** | **0.2324** | **34.9%** |

---

## Project Structure

```text
├── app.py                        # Streamlit web application (Content-Based & Collaborative UI)
├── music_recommender_project.ipynb # Jupyter/Colab notebook (EDA, training, evaluation, export)
├── songs_sample.csv              # Preprocessed song metadata (track_id, name, artist, tags, genre)
├── interactions_sample.csv       # Preprocessed user–song playcounts (user_id, track_id, playcount)
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## Installation & Setup

### 1. Clone the Project
```bash
git clone https://github.com/dreezdy/music-recommender.git
cd music-recommender
```

### 2. Create and Activate a Virtual Environment
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
.venv\Scripts\activate
```

### 3. Install Dependencies
```bash
python -m pip install -r requirements.txt
```
*(Or install manually: `python -m pip install streamlit pandas numpy scipy scikit-learn requests`)*

### 4. Run the Streamlit App
```bash
python -m streamlit run app.py
```
Open the local URL shown in your terminal (typically `http://localhost:8501`) in your browser.

---

## How It Works

1. **Data Preparation & EDA (`music_recommender_project.ipynb`):** Cleans malformed records, removes 4.1M duplicate user–song rows, visualises artist/song popularity and playcount skewness, and exports `songs_sample.csv` and `interactions_sample.csv`.
2. **Model Construction (`app.py`):**
   - Builds a custom comma-tokenised `TfidfVectorizer` matrix over song tags for Content-Based similarity.
   - Builds a `scipy.sparse.csr_matrix` weighted by $\log(1 + \text{playcount})$ with L2 column normalisation for fast Collaborative Filtering, masking out tracks already present in the user's history.
3. **Album Art Enrichment:** Fetches and caches `600x600` album covers dynamically via the public iTunes Search API with a fallback cover image.

---

## Limitations & Future Work

- **Cold-Start Problem:** Collaborative filtering requires prior user listening history; combining both models into a weighted **Hybrid Recommender** mitigates item cold-start.
- **Metadata Noise:** Community-sourced `genre` tags contain occasional mislabels, though multi-tag TF-IDF vectors reduce single-label noise.
- **Audio Feature Integration:** Incorporating Spotify audio descriptors (`danceability`, `energy`, `valence`, `tempo`) could further improve content-based similarity.
