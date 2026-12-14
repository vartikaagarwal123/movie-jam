import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

st.set_page_config(page_title="Movie Jam", layout="wide")

# 1. Load and clean data (cached so it runs super fast)
@st.cache_data
def load_data():
    df = pd.read_csv("netflix_titles.csv")
    df['listed_in'] = df['listed_in'].fillna('')
    df['description'] = df['description'].fillna('')
    df['cast'] = df['cast'].fillna('')
    # Combine genre, cast, and plot into one "vibe profile" string per title
    df['vibe_text'] = df['listed_in'] + " " + df['description'] + " " + df['cast']
    return df

df = load_data()

# 2. Build the KNN brain (cached so it only trains once)
@st.cache_resource
def build_knn_model(data):
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(data['vibe_text'])
    knn = NearestNeighbors(n_neighbors=10, metric='cosine')
    knn.fit(tfidf_matrix)
    return tfidf_matrix, knn

tfidf_matrix, knn = build_knn_model(df)

# 3. Movie Jam UI
st.title("Movie Jam")
st.write("Pick 2 to 4 movies your group loves, and we'll blend your tastes into one shared queue.")

selected_titles = st.multiselect(
    "Add friends' favorite movies or shows to the Jam:",
    options=df['title'].sort_values().unique(),
    max_selections=4
)

# 4. Blend vectors & find nearest neighbors
if len(selected_titles) >= 2:
    # Grab row positions for all chosen movies
    indices = df[df['title'].isin(selected_titles)].index.tolist()
    
    # Average their coordinates to find the group's "center of taste"
    group_vector = np.asarray(tfidf_matrix[indices].mean(axis=0))
    
    # Find the 10 closest matches to that blended taste
    distances, neighbor_indices = knn.kneighbors(group_vector)
    
    st.subheader("Your Blended Jam Queue")
    for idx in neighbor_indices[0]:
        row = df.iloc[idx]
        # Skip movies the friends already picked
        if row['title'] not in selected_titles:
            st.markdown(f"**{row['title']}** ({row['release_year']}) — *{row['listed_in']}*")
            st.caption(row['description'])
else:
    st.info("Pick at least 2 titles above to start your Movie Jam!")

