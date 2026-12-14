import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="Movie Jam", page_icon="🍿", layout="wide")

# Custom CSS for Netflix-red & dark card styling
st.markdown("""
    <style>
    .stApp {
        background-color: #0f0f0f;
        color: #ffffff;
    }
    .jam-card {
        background-color: #1c1c1c;
        border-left: 5px solid #E50914;
        padding: 18px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
    .match-badge {
        background-color: #1DB954;
        color: #000000;
        font-weight: bold;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 0.85em;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")
    df['listed_in'] = df['listed_in'].fillna('')
    df['description'] = df['description'].fillna('')
    df['cast'] = df['cast'].fillna('')
    df['rating'] = df['rating'].fillna('NR')
    df['vibe_text'] = df['listed_in'] + " " + df['description'] + " " + df['cast']
    return df

df = load_data()

@st.cache_resource
def build_knn_model(data):
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(data['vibe_text'])
    knn = NearestNeighbors(n_neighbors=25, metric='cosine')
    knn.fit(tfidf_matrix)
    return tfidf_matrix, knn

tfidf_matrix, knn = build_knn_model(df)

# Extract unique genres cleanly from the dataset
all_genres = sorted(list(set(
    genre.strip() for sublist in df['listed_in'].str.split(',') for genre in sublist if genre.strip()
)))

with st.sidebar:
    st.header("🎛️ Jam Rules & Vetoes")
    content_filter = st.radio("What are we watching?", ["Both", "Movie", "TV Show"])
    veto_genres = st.multiselect(
        "🚫 Veto Genres (Ban from queue):",
        options=all_genres,
        placeholder="Select genres to block..."
    )
    num_recs = st.slider("Number of recommendations:", 3, 10, 6)


# Main Header
st.markdown("<h1 style='color:#E50914;'>🍿 Movie Jam</h1>", unsafe_allow_html=True)
st.markdown("#### Blend everyone's favorite movies into one conflict-free watch queue.")

selected_titles = st.multiselect(
    "🎧 Add 2 to 4 friends' favorites to start the Jam:",
    options=df['title'].sort_values().unique(),
    max_selections=4,
    placeholder="Type a movie or show name..."
)

# Show selected "Jam Members" pills
if selected_titles:
    cols = st.columns(len(selected_titles))
    for i, title in enumerate(selected_titles):
        with cols[i]:
            st.info(f"**Friend {i+1}'s Pick:**\n\n{title}")

st.markdown("---")

if len(selected_titles) >= 2:
    indices = df[df['title'].isin(selected_titles)].index.tolist()
    group_vector = np.asarray(tfidf_matrix[indices].mean(axis=0))
    distances, neighbor_indices = knn.kneighbors(group_vector)

    st.subheader("🔥 Blended Jam Queue")
    shown = 0
    grid_cols = st.columns(2)

    for dist, idx in zip(distances[0], neighbor_indices[0]):
        row = df.iloc[idx]
        if row['title'] in selected_titles:
            continue
        if content_filter != "Both" and row['type'] != content_filter:
            continue
        if veto_genre.strip() and veto_genre.lower() in row['listed_in'].lower():
            continue

        match_score = max(50, min(99, int((1 - dist) * 100 + 25)))
        with grid_cols[shown % 2]:
            st.markdown(f"""
                <div class="jam-card">
                    <span class="match-badge">{match_score}% Group Vibe Match</span>
                    <h3 style="margin-top:8px; margin-bottom:2px;">{row['title']}</h3>
                    <p style="color:#aaaaaa; font-size:0.9em;">{row['type']} • {row['release_year']} • {row['rating']} • {row['listed_in']}</p>
                    <p style="font-size:0.95em;">{row['description']}</p>
                </div>
            """, unsafe_allow_html=True)

        shown += 1
        if shown >= num_recs:
            break

    if shown == 0:
        st.warning("No titles survived your group vetoes! Try relaxing the sidebar filters.")
else:
    st.info("👆 Pick at least **2 titles** above to blend your group's tastes!")


