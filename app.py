
import streamlit as st
import pandas as pd
import joblib
import re
import nltk
from pathlib import Path
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NewsGuard AI | Fake News Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #07111f;
    background-image: linear-gradient(rgba(48, 143, 226, 0.045) 1px, transparent 1px), linear-gradient(90deg, rgba(48, 143, 226, 0.045) 1px, transparent 1px);
    background-size: 36px 36px;
    color: #edf6ff;
}

[data-testid="stSidebar"] {
    background-color: #0b1828;
    border-right: 1px solid #1c3854;
}

[data-testid="stSidebar"] * {
    color: #e2edf8;
}

[data-testid="stSidebar"] .brand-mark span {
    color: #7eeaff;
}

[data-testid="stSidebar"] .brand-lockup .ai-word {
    color: #08c5f8;
}

[data-testid="stMainBlockContainer"] {
    padding-top: 3.25rem;
}

.main-title {
    display: flex;
    align-items: center;
    gap: 14px;
    font-family: "Trebuchet MS", sans-serif;
    font-size: 36px;
    font-weight: 800;
    color: #f4f9ff;
    margin-bottom: 5px;
}

.main-title .ai-word {
    color: #08c5f8;
}

.ai-word {
    color: #08c5f8;
}

.brand-lockup {
    display: flex;
    align-items: center;
    gap: 11px;
    color: #f4f9ff;
    font-family: "Trebuchet MS", sans-serif;
    font-size: 20px;
    font-weight: 800;
}

.brand-mark {
    position: relative;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 42px;
    width: 42px;
    height: 48px;
    clip-path: polygon(50% 0, 94% 17%, 88% 65%, 50% 100%, 12% 65%, 6% 17%);
    background: linear-gradient(145deg, #72f1ff 0%, #05a9f5 48%, #1263d8 100%);
    filter: drop-shadow(0 0 8px rgba(0, 186, 255, 0.4));
}

.brand-mark::before {
    position: absolute;
    inset: 3px;
    content: "";
    clip-path: polygon(50% 0, 94% 17%, 88% 65%, 50% 100%, 12% 65%, 6% 17%);
    background: #0b1b2e;
}

.brand-mark span {
    position: relative;
    color: #7eeaff;
    font-size: 19px;
    font-weight: 900;
    transform: translate(-2px, -1px);
}

.brand-mark i {
    position: absolute;
    right: 1px;
    bottom: 8px;
    display: grid;
    width: 17px;
    height: 17px;
    place-items: center;
    border: 2px solid #07111f;
    border-radius: 50%;
    background: #08c5f8;
    color: #06203a;
    font-family: sans-serif;
    font-size: 11px;
    font-style: normal;
    font-weight: 900;
    line-height: 1;
}

.subtitle {
    color: #a8c1d9;
    font-size: 15px;
}

.section-title {
    color: #edf6ff;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 25px;
    font-weight: 700;
    margin-top: 20px;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 22px 28px 20px;
    margin: 12px 0 18px;
    background: linear-gradient(110deg, #0d2035, #0a1727 72%);
    border-left: 4px solid #08c5f8;
    border-bottom: 1px solid #1c3854;
}

.hero-kicker {
    color: #4bddff;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.4px;
    margin-bottom: 10px;
}

.hero h1 {
    color: #f4f9ff;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 38px;
    line-height: 1.08;
    margin: 0 0 12px;
}

.hero p {
    color: #b6c9dc;
    font-size: 16px;
    margin: 0;
    max-width: min(620px, calc(100% - 150px));
}

.hero-index {
    position: absolute;
    right: 26px;
    bottom: 18px;
    color: #39d9ff;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 48px;
    line-height: 1;
    text-align: right;
}

.hero-index small {
    display: block;
    color: #a8c1d9;
    font-family: "Trebuchet MS", sans-serif;
    font-size: 9px;
    font-weight: 700;
    line-height: 1.5;
    margin-top: 8px;
}

.metric-card {
    background: #0d2035;
    border: 1px solid #1c3854;
    border-top: 3px solid #08c5f8;
    padding: 20px;
    border-radius: 4px;
    min-height: 112px;
}

.metric-label {
    color: #a8c1d9;
    font-size: 14px;
}

.metric-value {
    color: #4bddff;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #a8c1d9;
    font-size: 12px;
    margin-top: 4px;
}

.metric-card--alert {
    border-top-color: #ff8068;
}

.metric-card--alert .metric-value {
    color: #ff9a84;
}

.metric-card--verified {
    border-top-color: #61e6b1;
}

.metric-card--verified .metric-value {
    color: #75edbf;
}

.metric-card--model {
    border-top-color: #f3c969;
}

.metric-card--model .metric-value {
    color: #f3c969;
}

.info-card {
    background-color: #0d2035;
    border: 1px solid #1c3854;
    padding: 20px;
    border-radius: 4px;
    margin-bottom: 12px;
}

.info-card h3 {
    color: #4bddff;
    font-family: Georgia, "Times New Roman", serif;
}

.result-real {
    background-color: #17362a;
    border: 1px solid #6ee7b7;
    padding: 25px;
    border-radius: 4px;
    text-align: center;
}

.result-fake {
    background-color: #3a211d;
    border: 1px solid #ff8068;
    padding: 25px;
    border-radius: 4px;
    text-align: center;
}

div.stButton > button {
    background: linear-gradient(100deg, #06b8f2, #35dcff);
    color: #061626;
    border: none;
    border-radius: 4px;
    height: 48px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover {
    background: #71e9ff;
    color: #061626;
    border: none;
}

textarea {
    background-color: #0d2035 !important;
    color: #edf6ff !important;
}

[data-testid="stMetric"] {
    background-color: #0d2035;
    padding: 16px;
    border-radius: 4px;
    border: 1px solid #1c3854;
}

[data-testid="stMetricValue"] {
    color: #4bddff;
}

hr {
    border-color: #1c3854;
}

@media (max-width: 700px) {
    .hero {
        padding: 24px 20px;
    }

    .hero h1 {
        font-size: 34px;
    }

    .hero p {
        max-width: 100%;
    }

    .hero-index {
        display: none;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_fake_news_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
RESULTS_PATH = BASE_DIR / "ipynb" / "model_evaluation_results.csv"
SAMPLE_ARTICLE = (
    "Fictional demo: A paper umbrella blocks every radio signal in an "
    "entire city, according to a made-up laboratory report."
)


# ==========================================
# 4. LOAD MODEL AND VECTORIZER
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


# ==========================================
# 5. NLP PREPROCESSING
# ==========================================

@st.cache_resource
def load_nlp_resources():

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    nltk.download("averaged_perceptron_tagger_eng", quiet=True)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    return (
        set(stopwords.words("english")),
        WordNetLemmatizer()
    )


def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def get_wordnet_pos(tag):

    if tag.startswith("J"):
        return wordnet.ADJ

    elif tag.startswith("V"):
        return wordnet.VERB

    elif tag.startswith("N"):
        return wordnet.NOUN

    elif tag.startswith("R"):
        return wordnet.ADV

    return wordnet.NOUN


def preprocess_news(text):

    stop_words, lemmatizer = load_nlp_resources()

    cleaned = clean_text(text)

    tokens = nltk.word_tokenize(cleaned)

    filtered = [
        word for word in tokens
        if word not in stop_words
    ]

    tagged_words = pos_tag(filtered)

    lemmatized = [
        lemmatizer.lemmatize(word, get_wordnet_pos(tag))
        for word, tag in tagged_words
    ]

    return " ".join(lemmatized)


# ==========================================
# 6. LOAD OPTIONAL ANALYTICS
# ==========================================

@st.cache_data
def load_results():

    if RESULTS_PATH.exists():
        return pd.read_csv(RESULTS_PATH)

    return pd.DataFrame()


# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

def go_to_page(target_page, sample_text=None):

    st.session_state["main_menu"] = target_page
    if sample_text is not None:
        st.session_state["news_text_input"] = sample_text


with st.sidebar:

    st.markdown("""
    <div class="brand-lockup">
        <span class="brand-mark"><span>N</span><i>✓</i></span>
        <span>NewsGuard <span class="ai-word">AI</span></span>
    </div>
    """, unsafe_allow_html=True)
    st.caption("DETECT. VERIFY. TRUST.")

    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "🏠 Dashboard",
            "🔍 Detect News",
            "📊 Model Analytics",
            "📜 History",
            "ℹ️ About Project"
        ],
        key="main_menu"
    )

    st.divider()

    st.markdown("### 🛡️ System Status")

    st.caption("NLP + Machine Learning")
    st.caption("AI News Intelligence")


# ==========================================
# 8. APPLICATION HEADER
# ==========================================

st.markdown(
    '<div class="main-title"><span class="brand-mark"><span>N</span><i>✓</i></span> NewsGuard <span class="ai-word">AI</span></div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Detect. Verify. Trust. | AI-Powered News Intelligence</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 9. DASHBOARD PAGE
# ==========================================

if page == "🏠 Dashboard":

    st.markdown("""
    <section class="hero">
        <div class="hero-kicker">NEWSGUARD AI / NEWS INTELLIGENCE</div>
        <h1>Separate signal<br>from noise.</h1>
        <p>Explore a headline with language processing and machine learning. Every result is a model prediction, not a fact-check.</p>
        <div class="hero-index">01<small>READ THE STORY.<br>CHECK THE SIGNAL.</small></div>
    </section>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Your analysis desk</div>',
        unsafe_allow_html=True
    )

    action_col, sample_col = st.columns(2)

    with action_col:
        st.button(
            "Open article scanner",
            on_click=go_to_page,
            args=("🔍 Detect News",),
            use_container_width=True
        )

    with sample_col:
        st.button(
            "Try a sample scan",
            on_click=go_to_page,
            args=("🔍 Detect News", SAMPLE_ARTICLE),
            use_container_width=True
        )
        st.caption("Fictional example, not a real news report.")

    history = st.session_state.get("history", [])

    total_predictions = len(history)

    fake_count = sum(
        1 for item in history
        if item["prediction"] == "FAKE"
    )

    real_count = sum(
        1 for item in history
        if item["prediction"] == "REAL"
    )

    dashboard_results = load_results()
    best_model_name = "Unavailable"
    best_f1_score = "Add evaluation data"

    if {"Model", "F1 Score"}.issubset(dashboard_results.columns):
        dashboard_results["F1 Score"] = pd.to_numeric(
            dashboard_results["F1 Score"], errors="coerce"
        )
        valid_dashboard_results = dashboard_results.dropna(
            subset=["F1 Score"]
        )
        if not valid_dashboard_results.empty:
            dashboard_best = valid_dashboard_results.loc[
                valid_dashboard_results["F1 Score"].idxmax()
            ]
            best_model_name = str(dashboard_best["Model"])
            best_f1_score = f"{dashboard_best['F1 Score']:.2%} F1"

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Predictions</div>
            <div class="metric-value">{total_predictions}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card metric-card--alert">
            <div class="metric-label">Fake Predictions</div>
            <div class="metric-value">{fake_count}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card metric-card--verified">
            <div class="metric-label">Real Predictions</div>
            <div class="metric-value">{real_count}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card metric-card--model">
            <div class="metric-label">Top F1 Model</div>
            <div class="metric-value">{best_model_name}</div>
            <div class="metric-note">{best_f1_score}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Explore Categories</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>🔍 News Detection</h3>
            <p>Analyze a news article and receive
            a Fake or Real prediction.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>📜 Prediction History</h3>
            <p>Review predictions made during
            this application session.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Model Analytics</h3>
            <p>Explore model evaluation results
            and performance comparisons.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>🧠 NLP Technology</h3>
            <p>Text cleaning, tokenization,
            stopword removal and lemmatization.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Go to Detect News from the sidebar to analyze an article."
    )


# ==========================================
# 10. NEWS DETECTION PAGE
# ==========================================

elif page == "🔍 Detect News":

    st.markdown(
        '<div class="section-title">🔍 Analyze News Article</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Paste an English news article below. "
        "The trained ML model will analyze its text."
    )

    category = st.selectbox(
        "Select News Category",
        [
            "General",
            "Politics",
            "Business",
            "Technology",
            "Health",
            "Sports",
            "World News",
            "Entertainment"
        ]
    )

    news_text = st.text_area(
        "News Article",
        height=230,
        placeholder="Paste the full news article here...",
        key="news_text_input"
    )

    word_count = len(news_text.split())
    read_minutes = max(1, (word_count + 199) // 200) if word_count else 0
    stats_col1, stats_col2 = st.columns(2)

    with stats_col1:
        st.metric("Article length", f"{word_count:,} words")

    with stats_col2:
        st.metric("Estimated reading time", f"{read_minutes} min")

    st.caption("Reading-time estimate uses 200 words per minute.")

    st.caption(
        "Category is recorded as user-selected metadata; "
        "the current ML model predicts from article text."
    )

    if st.button("🔎 Analyze News Article"):

        if not news_text.strip():

            st.warning("Please enter a news article first.")

        else:

            try:

                with st.spinner("Analyzing article with NLP..."):

                    model, vectorizer = load_model()

                    processed_text = preprocess_news(news_text)

                    if not processed_text:

                        st.warning(
                            "Please enter valid English news text."
                        )

                    else:

                        transformed = vectorizer.transform(
                            [processed_text]
                        )

                        prediction = model.predict(transformed)[0]

                        if prediction == 1:

                            result = "FAKE"

                            st.markdown("""
                            <div class="result-fake">
                                <h1>🚨 FAKE NEWS</h1>
                                <h3>Model Prediction: Fake</h3>
                                <p>The model classified this article
                                as Fake News.</p>
                            </div>
                            """, unsafe_allow_html=True)

                        else:

                            result = "REAL"

                            st.markdown("""
                            <div class="result-real">
                                <h1>✅ REAL NEWS</h1>
                                <h3>Model Prediction: Real</h3>
                                <p>The model classified this article
                                as Real News.</p>
                            </div>
                            """, unsafe_allow_html=True)

                        st.session_state.setdefault("history", [])

                        st.session_state.history.append({
                            "category": category,
                            "prediction": result,
                            "article": news_text[:150]
                        })

                        st.caption(
                            "This is a machine-learning prediction, "
                            "not independent verification of the article."
                        )

            except FileNotFoundError:

                st.error(
                    "Model files not found. Check both files "
                    "inside the models folder."
                )

            except LookupError:

                st.error(
                    "Required NLTK language resources are missing. "
                    "Check your internet connection and restart the app."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# ==========================================
# 11. MODEL ANALYTICS PAGE
# ==========================================

elif page == "📊 Model Analytics":

    st.markdown(
        '<div class="section-title">📊 Model Performance Analytics</div>',
        unsafe_allow_html=True
    )

    results = load_results()

    if results.empty:

        st.warning(
            "Evaluation file not found. Put "
            "model_evaluation_results.csv in the main project folder."
        )

    else:

        st.caption(f"Evaluation source: {RESULTS_PATH.relative_to(BASE_DIR)}")

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]
        available = [
            column for column in metric_columns
            if column in results.columns
        ]
        numeric_results = results.copy()
        for column in available:
            numeric_results[column] = pd.to_numeric(
                numeric_results[column], errors="coerce"
            )

        if "Model" in numeric_results.columns and "F1 Score" in available:
            valid_results = numeric_results.dropna(subset=["F1 Score"])

            if not valid_results.empty:
                best = valid_results.loc[valid_results["F1 Score"].idxmax()]
                metric_columns_ui = st.columns(4)
                metric_values = [
                    ("Models evaluated", f"{len(results)}", "In this evaluation"),
                    ("Top F1 model", str(best["Model"]), "Highest F1 score"),
                    ("Best F1 score", f"{best['F1 Score']:.2%}", "Across evaluated models"),
                    ("Best accuracy", f"{best['Accuracy']:.2%}" if "Accuracy" in available else "N/A", "Top F1 model"),
                ]

                for column, (label, value, help_text) in zip(metric_columns_ui, metric_values):
                    with column:
                        st.metric(label, value, help=help_text)

        st.subheader("Model comparison")

        display_results = numeric_results.sort_values(
            "F1 Score", ascending=False
        ).copy() if "F1 Score" in available else numeric_results.copy()
        for column in available:
            display_results[column] = display_results[column] * 100

        st.dataframe(
            display_results,
            use_container_width=True,
            hide_index=True,
            column_config={
                column: st.column_config.NumberColumn(
                    column,
                    format="%.2f%%"
                )
                for column in available
            }
        )

        if available and "Model" in results.columns:

            st.subheader("Performance by metric")

            chart_metric = st.selectbox(
                "Choose a metric",
                available,
                index=available.index("F1 Score")
                if "F1 Score" in available else 0
            )
            chart_data = display_results.set_index("Model")[[chart_metric]]

            st.bar_chart(chart_data)


# ==========================================
# 12. HISTORY PAGE
# ==========================================

elif page == "📜 History":

    st.markdown(
        '<div class="section-title">📜 Prediction History</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.get("history", [])

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download History",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info("No predictions available in this session yet.")


# ==========================================
# 13. ABOUT PROJECT PAGE
# ==========================================

elif page == "ℹ️ About Project":

    st.markdown(
        '<div class="section-title">ℹ️ About NewsGuard AI</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
<div class="info-card">
<h2>📰 Fake News Detection System</h2>

<p>
NewsGuard AI is an academic project developed using
Natural Language Processing and Machine Learning
to classify news articles as Fake or Real.
</p>

<h3>Technologies Used</h3>

<ul>
<li>Python</li>
<li>Natural Language Processing (NLP)</li>
<li>TF-IDF Feature Extraction</li>
<li>Logistic Regression</li>
<li>Naive Bayes</li>
<li>Support Vector Machine</li>
<li>Streamlit</li>
</ul>
</div>
    """, unsafe_allow_html=True)

    st.warning(
        "Limitations: The system learns from its training dataset. "
        "It can make incorrect predictions and should not be treated "
        "as a fact-checking authority."
    )


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8; padding:15px;">
        NewsGuard AI | Fake News Detection System<br>
        Detect. Verify. Trust.
    </div>
    """,
    unsafe_allow_html=True
)
