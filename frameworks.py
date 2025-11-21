"""
CORD-19 DATA EXPLORATION PROJECT 
-----------------------------------------------------

This file contains:
1. Data Loading & Cleaning
2. Exploratory Analysis
3. Visualizations
4. A Streamlit App (run with: streamlit run cord19_project.py)
5. Documentation & Comments

Ensure metadata.csv is in the same directory before running.

Dependencies:
pip install pandas matplotlib seaborn wordcloud streamlit
"""

# ------------------------------------------------------------
# IMPORTS
# ------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
from collections import Counter
import streamlit as st

plt.rcParams['figure.figsize'] = (10, 5)
sns.set_style("whitegrid")


# ------------------------------------------------------------
# PART 1 — LOAD DATA
# ------------------------------------------------------------
def load_metadata(path="test_metadata.csv"):
    """Load full metadata.csv (or select columns if file is too large)."""
    usecols = ['cord_uid', 'title', 'abstract', 'publish_time',
               'journal', 'source_x']
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    return df


# ------------------------------------------------------------
# PART 2 — CLEANING & PREPARATION
# ------------------------------------------------------------
def clean_data(df):
    """Clean metadata: convert dates, fill missing, add new columns."""

    # Convert publish_time → datetime
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['pub_year'] = df['publish_time'].dt.year

    # Fill missing journal/source_x with known label
    df['journal'] = df['journal'].fillna("Unknown")
    df['source_x'] = df['source_x'].fillna("Unknown")

    # Word count function
    def wc(text):
        if pd.isna(text):
            return 0
        text = re.sub(r'[\W_]+', ' ', str(text))
        return len(text.split())

    df['abstract_word_count'] = df['abstract'].apply(wc)
    df['title_word_count'] = df['title'].apply(wc)

    return df


# ------------------------------------------------------------
# PART 3 — ANALYSIS FUNCTIONS
# ------------------------------------------------------------
def plot_publications_by_year(df):
    """Bar chart of publications by year."""
    year_counts = df['pub_year'].value_counts().sort_index()
    plt.figure()
    year_counts.plot(kind='bar')
    plt.title("Publications by Year")
    plt.xlabel("Year")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


def plot_top_journals(df, n=20):
    """Bar chart of top journals."""
    top = df['journal'].value_counts().head(n)
    plt.figure()
    top.plot(kind='bar')
    plt.title(f"Top {n} Journals by Paper Count")
    plt.xlabel("Journal")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def plot_title_wordcloud(df):
    """Word cloud of paper titles."""
    titles = df['title'].dropna().astype(str).str.lower()
    text = " ".join(titles)

    if len(text.strip()) == 0:
        print("Not enough text for word cloud.")
        return

    wc = WordCloud(width=800, height=400, background_color='white').generate(text)

    plt.figure(figsize=(12, 5))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.show()


def most_common_title_words(df, top_n=25):
    """Return list of most frequent title words."""
    stopwords = {
        'the','and','of','to','in','a','for','on','with','by','is','an',
        'from','that','are','as','this','be','we','our'
    }
    titles = df['title'].dropna().astype(str).str.lower()
    tokens = titles.str.replace(r'[\W_]+', ' ', regex=True).str.split()
    counter = Counter()

    for row in tokens:
        counter.update([w for w in row if w not in stopwords and len(w) > 2])

    return counter.most_common(top_n)


# ------------------------------------------------------------
# PART 4 — STREAMLIT APPLICATION
# ------------------------------------------------------------
def run_streamlit(df):
    """Streamlit interactive dashboard."""

    st.title("CORD-19 Data Explorer")
    st.write("Interactive visualization of COVID-19 research papers")

    # Sidebar filters
    st.sidebar.header("Filters")
    min_year = int(df['pub_year'].dropna().min())
    max_year = int(df['pub_year'].dropna().max())

    year_range = st.sidebar.slider(
        "Select year range", min_year, max_year, (min_year, max_year)
    )

    # Filter dataframe
    df_filtered = df[
        (df['pub_year'] >= year_range[0]) & (df['pub_year'] <= year_range[1])
    ]

    st.subheader("Filtered Data Summary")
    st.write(f"Total papers: **{len(df_filtered):,}**")

    # Publications by year
    st.subheader("Publications by Year")
    year_counts = df_filtered['pub_year'].value_counts().sort_index()
    fig1, ax1 = plt.subplots()
    year_counts.plot(kind='bar', ax=ax1)
    st.pyplot(fig1)

    # Top journals
    st.subheader("Top Journals")
    top_j = df_filtered['journal'].value_counts().head(10)
    fig2, ax2 = plt.subplots()
    top_j.plot(kind='bar', ax=ax2)
    st.pyplot(fig2)

    # Word cloud
    st.subheader("Word Cloud of Titles")
    titles = df_filtered['title'].dropna().astype(str).str.lower()
    text = " ".join(titles)
    if text.strip():
        wc = WordCloud(width=900, height=300, background_color='white').generate(text)
        fig3 = plt.figure(figsize=(12, 4))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        st.pyplot(fig3)
    else:
        st.write("Not enough words to generate a word cloud.")

    # Show sample rows
    st.subheader("Sample of Data")
    st.dataframe(df_filtered.sample(n=min(10, len(df_filtered))))

    # Download filtered CSV
    csv = df_filtered.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Filtered CSV",
        data=csv,
        mime="text/csv",
        file_name="filtered_metadata.csv"
    )


# MAIN EXECUTION 

if __name__ == "__main__":
    print("Loading metadata.csv ...")
    df_raw = load_metadata()

    print("Cleaning data ...")
    df_clean = clean_data(df_raw)

    # Save cleaned sample for faster use
    df_clean.sample(n=min(20000, len(df_clean)), random_state=42).to_csv(
        "metadata_cleaned_sample.csv", index=False
    )
    print("Saved cleaned sample: metadata_cleaned_sample.csv")

    # Basic analysis outputs
    print("\n--- BASIC ANALYSIS ---")
    print("Top title words:", most_common_title_words(df_clean, 20))

    print("\nGenerating visualizations...")
    plot_publications_by_year(df_clean)
    plot_top_journals(df_clean)
    plot_title_wordcloud(df_clean)

    print("\nTo launch Streamlit app, run:")
    print("    streamlit run cord19_project.py")
