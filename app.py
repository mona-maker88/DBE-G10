import re
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from embedded_reviews import REVIEW_DATA

st.set_page_config(
    page_title="Nordzucker HR Intelligence Prototype",
    page_icon="🌱",
    layout="wide"
)

# ============================================================
# Keywords and simple rule-based models
# ============================================================

TOPIC_KEYWORDS = {
    "Leadership": ["leadership", "führung", "manager", "vorgesetz", "transparency", "führungskraft", "hierarchie", "culture depends"],
    "Career Development": ["career", "karriere", "development", "entwicklung", "opportunities", "möglichkeiten", "promotion", "mobility", "apprenticeships"],
    "Communication": ["communication", "kommunikation", "transparent", "klar", "sichtbar", "communicated", "information"],
    "Work-Life Balance": ["work-life", "balance", "arbeitszeiten", "flexible", "workload", "arbeitsbelastung"],
    "Compensation & Benefits": ["gehalt", "salary", "benefits", "vergütung", "pay", "bonus"],
    "Culture & Climate": ["culture", "kultur", "arbeitsklima", "team", "kolleg", "familiär", "spirit"],
    "Employer Branding": ["employer brand", "employer branding", "career website", "branding", "visible", "attractive", "image"],
    "Sustainability": ["sustainability", "nachhaltigkeit", "regional", "safety", "roots"],
    "Onboarding": ["onboarding", "einarbeitung", "new employees", "entry"],
}

POSITIVE_WORDS = {
    "good", "strong", "positive", "fair", "stable", "attractive", "pleasant", "supportive", "clear", "international",
    "gute", "gut", "stabil", "fair", "angenehm", "positiv", "attraktiv", "familiär", "sicherer", "opportunities",
    "value", "improved", "excellent", "many"
}

NEGATIVE_WORDS = {
    "could", "criticized", "challenges", "slow", "unclear", "limited", "hierarchical", "depends", "workload",
    "könnte", "kritisiert", "unklar", "langsam", "hierarchisch", "herausforderung", "nicht", "schwierig",
    "verbessert", "fehlen", "unterschiedlich"
}

# ============================================================
# Functions
# ============================================================

def parse_rating(value):
    """Converts ratings like 3,8 or '4.0' into numeric values."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).replace(",", ".")
    match = re.search(r"\d+(\.\d+)?", text)
    return float(match.group(0)) if match else np.nan


def normalize_columns(df):
    """Normalizes different column names to the expected app schema."""
    mapping = {}
    for col in df.columns:
        c = str(col).strip().lower()
        if c in ["company", "unternehmen", "firma"]:
            mapping[col] = "Company"
        elif c in ["source", "quelle", "platform", "plattform"]:
            mapping[col] = "Source"
        elif c in ["rating", "bewertung", "score"]:
            mapping[col] = "Rating"
        elif c in ["review", "review_text", "text", "bewertungstext", "comment", "kommentar"]:
            mapping[col] = "Review_Text"
        elif c in ["sentiment", "stimmung", "ai_detected_attitude", "explicit_attitude"]:
            mapping[col] = "Sentiment"
        elif c in ["topic", "kategorie", "cluster", "thema"]:
            mapping[col] = "Topic"

    df = df.rename(columns=mapping)

    for col in ["Company", "Source", "Rating", "Review_Text"]:
        if col not in df.columns:
            if col == "Rating":
                df[col] = np.nan
            elif col == "Review_Text":
                df[col] = ""
            else:
                df[col] = "Unknown"

    df["Company"] = df["Company"].astype(str).str.strip()
    df["Source"] = df["Source"].astype(str).str.strip()
    df["Review_Text"] = df["Review_Text"].astype(str).fillna("")
    df["Rating"] = df["Rating"].apply(parse_rating)
    return df


def classify_topic(text):
    text_l = str(text).lower()
    scores = {
        topic: sum(1 for kw in keywords if kw.lower() in text_l)
        for topic, keywords in TOPIC_KEYWORDS.items()
    }
    best_topic, best_score = max(scores.items(), key=lambda x: x[1])
    return best_topic if best_score > 0 else "General HR Experience"


def classify_sentiment(text, rating):
    text_l = str(text).lower()
    tokens = re.findall(r"[a-zA-ZäöüÄÖÜß]+", text_l)
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)

    if pd.notna(rating):
        if rating >= 4.0 and pos >= neg:
            return "Positive"
        if rating <= 2.8 and neg >= pos:
            return "Negative"
        if 2.9 <= rating < 3.7:
            return "Neutral"

    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def enrich_data(df):
    """Adds topic and sentiment columns if they are missing or empty."""
    df = normalize_columns(df)

    if "Topic" not in df.columns:
        df["Topic"] = df["Review_Text"].apply(classify_topic)
    else:
        df["Topic"] = df["Topic"].fillna("")
        df["Topic"] = df.apply(
            lambda row: classify_topic(row["Review_Text"]) if str(row["Topic"]).strip() == "" else row["Topic"],
            axis=1
        )

    if "Sentiment" not in df.columns:
        df["Sentiment"] = df.apply(lambda row: classify_sentiment(row["Review_Text"], row["Rating"]), axis=1)
    else:
        df["Sentiment"] = df["Sentiment"].fillna("")
        df["Sentiment"] = df.apply(
            lambda row: classify_sentiment(row["Review_Text"], row["Rating"]) if str(row["Sentiment"]).strip() == "" else row["Sentiment"],
            axis=1
        )

    return df


def source_reliability(source):
    source_l = str(source).lower()
    if "kununu" in source_l or "indeed" in source_l:
        return "High"
    if "glassdoor" in source_l or "linkedin" in source_l or "career" in source_l or "ranking" in source_l:
        return "Medium"
    return "Low"


def generate_recommendations(df, target_company):
    sub = df[df["Company"] == target_company].copy()
    if sub.empty:
        sub = df.copy()

    topic_counts = sub["Topic"].value_counts()
    negative_topics = sub[sub["Sentiment"].isin(["Negative", "Neutral"])]["Topic"].value_counts()
    avg_rating = sub["Rating"].mean()

    recommendations = []

    if "Career Development" in negative_topics.index or "Career Development" in topic_counts.index:
        recommendations.append((
            "Improve career development visibility",
            "Make career paths, internal mobility and development programs more visible to employees and applicants.",
            "High"
        ))

    if "Communication" in negative_topics.index or "Leadership" in negative_topics.index:
        recommendations.append((
            "Strengthen leadership communication",
            "Use feedback signals to identify leadership-related improvement areas and support managers with communication routines.",
            "High"
        ))

    if "Employer Branding" in topic_counts.index or (pd.notna(avg_rating) and avg_rating < 4.0):
        recommendations.append((
            "Modernize employer branding",
            "Highlight Nordzucker's sustainability, regional roots and international opportunities more clearly on public HR channels.",
            "Medium"
        ))

    if "Onboarding" in negative_topics.index or "Career Development" in negative_topics.index:
        recommendations.append((
            "Enhance onboarding and retention",
            "Use recurring feedback topics to improve onboarding, early employee experience and long-term retention.",
            "Medium"
        ))

    if not recommendations:
        recommendations.append((
            "Maintain strengths and monitor weak signals",
            "Continue tracking public employee feedback to detect early reputation risks and emerging HR topics.",
            "Medium"
        ))

    return recommendations


def retrieve_reviews(df, query, top_k=5):
    texts = df["Review_Text"].fillna("").astype(str).tolist()

    if not query.strip() or len(texts) == 0:
        return df.head(top_k)

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(texts + [query])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    top_idx = sims.argsort()[::-1][:top_k]

    out = df.iloc[top_idx].copy()
    out["Relevance"] = sims[top_idx]
    return out


def rag_answer(retrieved, question):
    if retrieved.empty:
        return "No relevant reviews were found."

    main_topics = retrieved["Topic"].value_counts().head(3).index.tolist()
    sentiments = retrieved["Sentiment"].value_counts().to_dict()
    companies = retrieved["Company"].value_counts().head(3).index.tolist()

    return f"""
**RAG-style answer based on retrieved reviews**

For the question: *{question}*

The most relevant retrieved reviews mainly refer to **{", ".join(main_topics)}**.

The sentiment pattern in the retrieved context is: **{sentiments}**.

The most represented companies in the retrieved context are: **{", ".join(companies)}**.

**Interpretation:**  
The retrieved evidence suggests that HR should focus on repeated public feedback topics and translate them into HR priorities, especially employer branding, internal communication, career development visibility and retention-related measures.

**Note:**  
This prototype uses local retrieval and rule-based generation. In a final enterprise version, this component could be connected to a secured LLM endpoint. Live scraping is intentionally excluded.
"""

# ============================================================
# Load embedded data
# ============================================================

raw_df = pd.DataFrame(REVIEW_DATA)
df = enrich_data(raw_df)

# Exclude empty rows without review text and rating
df = df[~((df["Review_Text"].str.strip() == "") & (df["Rating"].isna()))].copy()

# ============================================================
# Header
# ============================================================

st.title("🌱 Nordzucker Employee Experience Intelligence")
st.write(
    " AI prototype for public employee review analysis, HR insights and competitor benchmarking."
)


k1, k2, k3, k4 = st.columns(4)
k1.metric("Reviews analyzed", len(df))
k2.metric("Companies", df["Company"].nunique())
k3.metric("Data sources", df["Source"].nunique())
k4.metric("Pipeline status", "Active" if len(df) else "No data")

st.divider()

# ============================================================
# Tabs
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📥 Data Pipeline",
    "😊 Sentiment",
    "🧩 Topic Clusters",
    "🏁 Benchmark",
    "🤖 Recommendations",
    "🔎 RAG Q&A"
])

# ============================================================
# Tab 1: Data Pipeline
# ============================================================

with tab1:
    st.subheader("Data Collection & Preparation Pipeline")

    if df.empty:
        st.warning("No data available.")
    else:
        c1, c2 = st.columns([1.3, 1])

        with c1:
            source_table = (
                df.groupby("Source")
                .agg(
                    Reviews=("Review_Text", "count"),
                    Avg_Rating=("Rating", "mean")
                )
                .reset_index()
            )
            source_table["Reliability"] = source_table["Source"].apply(source_reliability)
            st.dataframe(source_table, use_container_width=True)

        with c2:
            st.write("### Pipeline Progress")
            for label, value in [
                ("Data ingestion", 100),
                ("Data cleaning", 90),
                ("Sentiment classification", 85),
                ("Topic classification", 85),
                ("RAG retrieval layer", 75),
            ]:
                st.write(label)
                st.progress(value)

        st.write("### Enriched Review Dataset")
        st.dataframe(df, use_container_width=True)

# ============================================================
# Tab 2: Sentiment Analysis
# ============================================================

with tab2:
    st.subheader("Sentiment Analysis")

    if df.empty:
        st.warning("No data available.")
    else:
        c1, c2 = st.columns(2)
        sent_counts = df["Sentiment"].value_counts().reset_index()
        sent_counts.columns = ["Sentiment", "Count"]

        with c1:
            fig = px.pie(
                sent_counts,
                names="Sentiment",
                values="Count",
                title="Sentiment Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            by_company = df.groupby(["Company", "Sentiment"]).size().reset_index(name="Count")
            fig = px.bar(
                by_company,
                x="Company",
                y="Count",
                color="Sentiment",
                title="Sentiment by Company",
                barmode="group"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.info(
            "The sentiment model classifies reviews into Positive, Neutral and Negative using rating signals and HR-related language patterns."
        )

# ============================================================
# Tab 3: Topic Clusters
# ============================================================

with tab3:
    st.subheader("Topic Cluster Analysis")

    if df.empty:
        st.warning("No data available.")
    else:
        topic_counts = df["Topic"].value_counts().reset_index()
        topic_counts.columns = ["Topic", "Count"]

        fig = px.bar(
            topic_counts,
            x="Topic",
            y="Count",
            title="Most Frequent HR Topics"
        )
        st.plotly_chart(fig, use_container_width=True)

        topic_company = df.groupby(["Company", "Topic"]).size().reset_index(name="Count")
        fig = px.bar(
            topic_company,
            x="Company",
            y="Count",
            color="Topic",
            title="Topic Distribution by Company"
        )
        st.plotly_chart(fig, use_container_width=True)

# ============================================================
# Tab 4: Benchmark
# ============================================================

with tab4:
    st.subheader("Competitor Benchmark")

    if df.empty:
        st.warning("No data available.")
    else:
        benchmark = (
            df.groupby("Company")
            .agg(
                Average_Rating=("Rating", "mean"),
                Reviews=("Review_Text", "count"),
                Positive_Share=("Sentiment", lambda x: (x == "Positive").mean() * 100),
                Negative_Share=("Sentiment", lambda x: (x == "Negative").mean() * 100),
            )
            .reset_index()
            .sort_values("Average_Rating", ascending=False)
        )

        fig = px.bar(
            benchmark,
            x="Company",
            y="Average_Rating",
            title="Average Employer Rating by Company",
            text_auto=".2f"
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(benchmark, use_container_width=True)

        if "Nordzucker" in benchmark["Company"].values:
            nz_score = benchmark.loc[benchmark["Company"] == "Nordzucker", "Average_Rating"].iloc[0]
            best = benchmark.iloc[0]
            st.warning(
                f"Nordzucker average rating: {nz_score:.2f}. "
                f"Benchmark leader in this dataset: {best['Company']} with {best['Average_Rating']:.2f}."
            )

# ============================================================
# Tab 5: Recommendations
# ============================================================

with tab5:
    st.subheader("AI-generated HR Recommendations")

    if df.empty:
        st.warning("No data available.")
    else:
        companies = sorted(df["Company"].dropna().unique().tolist())
        target_company = st.selectbox(
            "Select company for recommendations",
            options=companies,
            index=companies.index("Nordzucker") if "Nordzucker" in companies else 0
        )

        recs = generate_recommendations(df, target_company)

        for title, explanation, priority in recs:
            if priority == "High":
                st.error(f"**{title}**  \nPriority: {priority}  \n\n{explanation}")
            else:
                st.success(f"**{title}**  \nPriority: {priority}  \n\n{explanation}")

        st.write("### Evidence Base")
        evidence = df[df["Company"] == target_company][[
            "Company", "Source", "Rating", "Sentiment", "Topic", "Review_Text"
        ]]
        st.dataframe(evidence, use_container_width=True)

# ============================================================
# Tab 6: RAG Q&A
# ============================================================

with tab6:
    st.subheader("RAG-style Question Answering")
    st.write(
        "Ask a question about employee experience, employer perception or HR risks. "
        "The system retrieves relevant reviews and generates an evidence-based local answer."
    )

    question = st.text_input(
        "Question",
        value="What are the main improvement areas for Nordzucker as an employer?"
    )

    top_k = st.slider(
        "Number of retrieved reviews",
        min_value=3,
        max_value=10,
        value=5
    )

    if st.button("Run RAG Analysis"):
        retrieved = retrieve_reviews(df, question, top_k=top_k)
        st.write("### Retrieved Context")
        st.dataframe(
            retrieved[["Company", "Source", "Rating", "Sentiment", "Topic", "Review_Text", "Relevance"]],
            use_container_width=True
        )
        st.write("### Generated Answer")
        st.markdown(rag_answer(retrieved, question))

st.divider()
st.caption(
    "Functional local Prototyp with local Streamlit implementation. "
    "The final DBE dataset is embedded in the code. "
    "Live scraping is intentionally excluded due to privacy, platform and bias considerations. "
)
