import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Nordzucker HR Intelligence Dashboard",
    layout="wide"
)

# -----------------------------
# Demo Data
# -----------------------------

reviews = pd.DataFrame({
    "Company": [
        "Nordzucker", "Nordzucker", "Nordzucker", "Nordzucker",
        "Südzucker", "Südzucker", "Pfeifer & Langen", "Pfeifer & Langen",
        "Agrana", "Agrana", "Tereos", "British Sugar"
    ],
    "Source": [
        "Kununu", "Indeed", "LinkedIn", "Career Website",
        "Kununu", "Indeed", "Kununu", "LinkedIn",
        "Kununu", "Indeed", "Kununu", "Indeed"
    ],
    "Rating": [3.8, 4.0, 3.7, 4.1, 3.6, 3.5, 4.0, 4.1, 3.7, 3.8, 3.5, 4.2],
    "Sentiment": [
        "Positive", "Positive", "Neutral", "Positive",
        "Neutral", "Negative", "Positive", "Positive",
        "Neutral", "Positive", "Negative", "Positive"
    ],
    "Topic": [
        "Work-Life Balance", "Leadership", "Career Development", "Employer Branding",
        "Communication", "Career Development", "Leadership", "Work-Life Balance",
        "Compensation", "Communication", "Leadership", "Career Development"
    ]
})

# -----------------------------
# Header
# -----------------------------

st.title("🌱 Nordzucker Employee Experience Intelligence")
st.write("AI-powered prototype for Digital Business Engineering – TU Braunschweig")

st.divider()

# -----------------------------
# KPI Cards
# -----------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric("Reviews analyzed", len(reviews))
col2.metric("Companies", reviews["Company"].nunique())
col3.metric("Data sources", reviews["Source"].nunique())
col4.metric("Pipeline status", "Active")

st.divider()

# -----------------------------
# Tabs
# -----------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📥 Data Pipeline",
    "😊 Sentiment",
    "🧩 Topic Clusters",
    "🏁 Competitor Benchmark",
    "🤖 AI Recommendations"
])

# -----------------------------
# Tab 1: Data Pipeline
# -----------------------------

with tab1:
    st.subheader("Data Collection & Preparation Pipeline")
    st.write("Public employee-related data is collected, cleaned, structured and prepared for AI-based analysis.")

    p1, p2 = st.columns([1.2, 1])

    with p1:
        st.write("### Data Sources")
        pipeline = pd.DataFrame({
            "Data Source": ["Kununu", "Indeed", "LinkedIn", "Career Websites", "Employer Rankings"],
            "Status": ["Loaded", "Loaded", "Loaded", "Loaded", "Planned"],
            "Purpose": [
                "Employee reviews",
                "Employer ratings",
                "Employer branding signals",
                "Official HR communication",
                "External benchmark"
            ]
        })
        st.dataframe(pipeline, use_container_width=True)

    with p2:
        st.write("### Pipeline Progress")
        st.write("Data collection")
        st.progress(85)

        st.write("Data cleaning")
        st.progress(70)

        st.write("Topic classification")
        st.progress(65)

        st.write("RAG knowledge base")
        st.progress(50)

# -----------------------------
# Tab 2: Sentiment Analysis
# -----------------------------

with tab2:
    st.subheader("Employee Sentiment Overview")

    sentiment_counts = reviews["Sentiment"].value_counts()

    c1, c2 = st.columns([1, 1])

    with c1:
        st.write("### Sentiment Distribution")
        st.bar_chart(sentiment_counts)

    with c2:
        st.write("### Interpretation")
        st.info("""
        The prototype classifies public employee feedback into positive, neutral and negative sentiment.
        
        This enables HR teams to quickly identify the overall employer perception and detect potential reputation risks.
        """)

# -----------------------------
# Tab 3: Topic Clusters
# -----------------------------

with tab3:
    st.subheader("Topic Cluster Analysis")

    topic_counts = reviews["Topic"].value_counts()

    c1, c2 = st.columns([1, 1])

    with c1:
        st.write("### Most Frequent HR Topics")
        st.bar_chart(topic_counts)

    with c2:
        st.write("### Key Topics")
        st.write("""
        The system identifies recurring topics in employee reviews, such as:
        
        - Leadership
        - Career Development
        - Communication
        - Work-Life Balance
        - Compensation
        - Employer Branding
        """)

# -----------------------------
# Tab 4: Competitor Benchmark
# -----------------------------

with tab4:
    st.subheader("Competitor Benchmark")

    benchmark = reviews.groupby("Company")["Rating"].mean().sort_values(ascending=False)

    c1, c2 = st.columns([1, 1])

    with c1:
        st.write("### Average Employer Rating")
        st.bar_chart(benchmark)

    with c2:
        st.write("### Benchmark Interpretation")
        st.warning("""
        Nordzucker is positioned in the middle range of the benchmark.
        
        This indicates improvement potential in employer branding, communication and career development visibility.
        """)

    st.write("### Benchmark Table")
    st.dataframe(benchmark.reset_index().rename(columns={"Rating": "Average Rating"}), use_container_width=True)

# -----------------------------
# Tab 5: AI Recommendations
# -----------------------------

with tab5:
    st.subheader("AI-generated HR Recommendations")

    st.success("""
    **1. Improve career development visibility**  
    Make career paths, internal mobility and development programs more visible to employees and applicants.
    """)

    st.success("""
    **2. Strengthen leadership communication**  
    Use employee feedback to identify leadership-related improvement areas and support managers with communication training.
    """)

    st.success("""
    **3. Modernize employer branding**  
    Highlight Nordzucker's sustainability, regional roots and international career opportunities more clearly.
    """)

    st.success("""
    **4. Enhance onboarding and retention**  
    Use recurring feedback themes to improve onboarding processes and strengthen long-term employee retention.
    """)

st.divider()

st.caption("Prototype status: Intermediate version – not connected to live data yet.")