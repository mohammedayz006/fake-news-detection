import streamlit as st
import joblib
import re
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="wide"
)

# Project directory
BASE_DIR = Path(__file__).resolve().parent


# Load trained model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load(
        BASE_DIR / "model/fake_news_model.pkl"
    )

    vectorizer = joblib.load(
        BASE_DIR / "model/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


model, vectorizer = load_model()


# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\breuters\b", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Sidebar
with st.sidebar:

    st.title("📰 About Project")

    st.markdown("""
    ### Fake News Detection

    A machine learning application that
    classifies news articles based on
    learned textual patterns.

    ### Technologies Used

    - Python
    - Pandas
    - Scikit-learn
    - Natural Language Processing
    - TF-IDF Vectorization
    - Logistic Regression
    - Streamlit
    """)

    st.divider()

    st.subheader("Dataset Information")

    st.write("Original Records: 44,898")
    st.write("Processed Records: 38,639")
    st.write("Training Records: 30,911")
    st.write("Testing Records: 7,728")
    st.write("TF-IDF Features: 5,000")

    st.divider()

    st.subheader("Developer")

    st.write("Mohammed Ayaz Hussain")
    st.write("B.Tech CSE (AI & ML)")

    st.markdown(
        "[GitHub Profile](https://github.com/mohammedayz006)"
    )


# Main heading
st.title("📰 Fake News Detection System")

st.markdown(
    "### AI-Powered News Classification"
)

st.write(
    "Analyze news articles using Natural Language "
    "Processing and Machine Learning."
)

st.divider()


# Model performance metrics
col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", "98.05%")
col2.metric("Precision", "97.73%")
col3.metric("Recall", "98.73%")
col4.metric("F1-Score", "98.23%")
col5.metric("ROC-AUC", "99.75%")

st.caption(
    "Metrics measured on the held-out ISOT testing dataset."
)

st.divider()


# Application tabs
tab1, tab2, tab3 = st.tabs([
    "🔍 News Detection",
    "📊 Model Performance",
    "ℹ️ How It Works"
])


# News detection tab
with tab1:

    st.subheader("Analyze a News Article")

    headline = st.text_input(
        "News Headline (Optional)",
        placeholder="Enter the news headline..."
    )

    article = st.text_area(
        "News Article",
        placeholder="Paste the complete news article here...",
        height=250
    )

    if st.button(
        "🔍 Analyze News",
        type="primary",
        use_container_width=True
    ):

        if not article.strip():

            st.warning(
                "Please enter a news article."
            )

        else:

            # Combine headline and article
            content = headline + " " + article

            # Clean the input text
            cleaned_content = clean_text(content)

            if not cleaned_content:

                st.warning(
                    "Please enter valid English news text."
                )

            else:

                # Transform text into TF-IDF features
                transformed_text = vectorizer.transform(
                    [cleaned_content]
                )

                if transformed_text.nnz == 0:

                    st.warning(
                        "The input contains no recognized "
                        "words from the model vocabulary."
                    )

                else:

                    # Make prediction
                    prediction = model.predict(
                        transformed_text
                    )[0]

                    probabilities = model.predict_proba(
                        transformed_text
                    )[0]

                    fake_probability = float(probabilities[0])
                    real_probability = float(probabilities[1])

                    confidence = max(probabilities)

                    st.divider()

                    st.subheader("Prediction Result")

                    result_col, confidence_col = st.columns(2)

                    with result_col:

                        if prediction == 0:

                            st.error(
                                "🚨 Likely Fake News"
                            )

                        else:

                            st.success(
                                "✅ Likely Real News"
                            )

                    with confidence_col:

                        st.metric(
                            "Model Confidence",
                            f"{confidence * 100:.2f}%"
                        )

                    st.subheader("Prediction Probabilities")

                    st.write(
                        f"Fake News: "
                        f"{fake_probability * 100:.2f}%"
                    )

                    st.progress(fake_probability)

                    st.write(
                        f"Real News: "
                        f"{real_probability * 100:.2f}%"
                    )

                    st.progress(real_probability)

                    if len(cleaned_content.split()) < 30:

                        st.warning(
                            "Short articles may produce "
                            "unreliable predictions."
                        )

                    st.info(
                        "This prediction is based on learned "
                        "text patterns, not independent "
                        "verification of factual claims."
                    )


# Model performance tab
with tab2:

    st.subheader("Model Evaluation")

    st.write(
        "Logistic Regression with TF-IDF Vectorization"
    )

    graph_col1, graph_col2 = st.columns(2)

    with graph_col1:

        st.subheader("Confusion Matrix")

        cm_path = BASE_DIR / "results/confusion_matrix.png"

        if cm_path.exists():
            st.image(str(cm_path))
        else:
            st.warning("Confusion matrix image not found.")

    with graph_col2:

        st.subheader("ROC Curve")

        roc_path = BASE_DIR / "results/roc_curve.png"

        if roc_path.exists():
            st.image(str(roc_path))
        else:
            st.warning("ROC curve image not found.")

    st.divider()

    st.subheader("Testing Results")

    result1, result2, result3 = st.columns(3)

    result1.metric("Total Test Records", "7,728")
    result2.metric("Correct Predictions", "7,577")
    result3.metric("Incorrect Predictions", "151")


# How it works tab
with tab3:

    st.subheader("Machine Learning Workflow")

    st.markdown("""
    ### 1. Data Collection
    Fake and real news articles are collected
    from the ISOT dataset.

    ### 2. Data Cleaning
    Duplicate, missing and empty articles
    are removed.

    ### 3. Text Preprocessing
    Text is converted to lowercase and
    unnecessary characters are removed.

    ### 4. TF-IDF Vectorization
    Text is converted into 5,000 numerical
    features.

    ### 5. Model Training
    Logistic Regression learns patterns
    associated with both news classes.

    ### 6. Prediction
    New articles are classified using the
    trained model.

    ### Limitations
    The model is trained on a specific dataset
    and may not generalize to current news,
    unfamiliar sources or other languages.

    Model confidence does not represent the
    probability that a factual claim is true.
    """)


# Footer
st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        Developed by <b>Mohammed Ayaz Hussain</b><br>
        Fake News Detection | Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)