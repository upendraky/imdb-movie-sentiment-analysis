
import requests
import streamlit as st
from datetime import datetime


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CINEAI | Movie Sentiment Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

API_URL = "http://127.0.0.1:8000/predict"


# =========================================================
# SESSION STATE
# =========================================================

if "review_text" not in st.session_state:
    st.session_state.review_text = ""

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "history" not in st.session_state:
    st.session_state.history = []

if "error" not in st.session_state:
    st.session_state.error = None


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #0B0F19;
    color: #F8FAFC;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}

header {
    background: transparent;
}

h1, h2, h3, p, label {
    color: #F8FAFC;
}

.hero-title {
    font-size: clamp(2.3rem, 5vw, 3.5rem);
    font-weight: 850;
    letter-spacing: -2px;
    line-height: 1.1;
    margin-bottom: 12px;
}

.gold-text {
    color: #F2BD59;
}

.subtitle {
    color: #94A3B8;
    font-size: 14px;
    margin-bottom: 28px;
}

.section-label {
    color: #A5B4CC;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 18px;
}

/* Streamlit bordered containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #111827;
    border: 1px solid #29364F;
    border-radius: 18px;
    padding: 18px;
}

/* Buttons */
.stButton > button {
    width: 100%;
    min-height: 43px;
    border-radius: 10px;
    border: 1px solid #34435E;
    background: #1A263B;
    color: #E2E8F0;
    font-weight: 650;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: #F2BD59;
    color: #F2BD59;
    background: #202C42;
}

/* Primary button */
.stButton > button[kind="primary"] {
    background: linear-gradient(110deg, #F2BD59, #D99528);
    border: none;
    color: #111827;
    min-height: 54px;
    font-size: 14px;
    font-weight: 850;
    letter-spacing: 0.5px;
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(110deg, #FFD477, #E5A43D);
    color: #111827;
}

/* Text area */
.stTextArea textarea {
    background: #0E1523 !important;
    color: #F8FAFC !important;
    border: 1px solid #34435E !important;
    border-radius: 13px !important;
    font-size: 15px !important;
    line-height: 1.7 !important;
}

.stTextArea textarea:focus {
    border-color: #F2BD59 !important;
    box-shadow: 0 0 0 1px #F2BD59 !important;
}

[data-testid="stCaptionContainer"] {
    color: #94A3B8 !important;
}

/* Verdict */
.verdict-card {
    border-radius: 15px;
    padding: 24px;
    margin: 10px 0 20px 0;
    background: #0E1523;
    border: 1px solid #34435E;
}

.verdict-positive {
    border-left: 5px solid #55E2A5;
}

.verdict-negative {
    border-left: 5px solid #FF7188;
}

.verdict-label {
    font-size: 10px;
    letter-spacing: 2px;
    font-weight: 800;
    color: #94A3B8;
    margin-bottom: 12px;
}

.verdict-title {
    font-size: 31px;
    font-weight: 850;
    margin-bottom: 8px;
}

.positive-color {
    color: #55E2A5;
}

.negative-color {
    color: #FF7188;
}

.verdict-description {
    color: #A5B4CC;
    font-size: 13px;
    line-height: 1.6;
}

/* Confidence */
.metric-box {
    background: #0E1523;
    border: 1px solid #29364F;
    border-radius: 13px;
    padding: 18px;
    margin-top: 12px;
}

.metric-label {
    color: #94A3B8;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.metric-value {
    font-size: 34px;
    font-weight: 850;
    color: #F2BD59;
    margin-top: 7px;
}

.metric-description {
    color: #64748B;
    font-size: 11px;
    margin-top: 5px;
}

/* Probability spectrum */
.spectrum-track {
    display: flex;
    width: 100%;
    height: 13px;
    background: #263248;
    border-radius: 20px;
    overflow: hidden;
    margin-top: 14px;
}

.positive-bar {
    background: #55E2A5;
    height: 100%;
}

.negative-bar {
    background: #FF7188;
    height: 100%;
}

/* Empty result */
.empty-result {
    text-align: center;
    padding: 65px 20px;
    background: #0E1523;
    border: 1px dashed #34435E;
    border-radius: 15px;
    margin-top: 12px;
}

.empty-icon {
    font-size: 38px;
    margin-bottom: 15px;
}

.empty-title {
    color: #E2E8F0;
    font-size: 18px;
    font-weight: 750;
}

.empty-description {
    color: #64748B;
    font-size: 13px;
    line-height: 1.6;
    margin-top: 8px;
}

/* History cards */
.history-heading {
    color: #A5B4CC;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 15px;
}

.history-positive {
    color: #55E2A5;
    font-weight: 800;
}

.history-negative {
    color: #FF7188;
    font-weight: 800;
}

.history-review {
    color: #CBD5E1;
    font-size: 13px;
    line-height: 1.6;
}

.history-time {
    color: #64748B;
    font-size: 11px;
}

/* Footer */
.footer {
    border-top: 1px solid #29364F;
    margin-top: 55px;
    padding-top: 20px;
    color: #64748B;
    font-size: 11px;
    text-align: center;
    letter-spacing: 1px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER
# =========================================================

header_left, header_right = st.columns([5, 1])

with header_left:
    st.markdown("""
    <div class="hero-title">
        Every story has a <span class="gold-text">feeling.</span>
    </div>
    <div class="subtitle">
        An intelligent movie review analyzer powered by Natural Language
        Processing and Machine Learning. Discover the emotion behind every review.
    </div>
    """, unsafe_allow_html=True)

with header_right:
    st.markdown("""
    <div style="text-align:right;color:#94A3B8;
                font-size:13px;padding-top:15px;">
        CINEAI STUDIO
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# SAMPLE REVIEWS
# =========================================================

samples = {
    "✦ Glowing Praise": (
        "The visuals, the direction, and the emotional resonance "
        "made this an absolute masterpiece."
    ),
    "✕ Critical Pan": (
        "A disjointed narrative with bland dialogue and zero "
        "emotional payoff. Waste of two hours."
    ),
    "◇ Mixed Review": (
        "The cinematography and cast were phenomenal, but the "
        "editing in the final act ruined it."
    )
}


# =========================================================
# MAIN LAYOUT
# =========================================================

left_column, right_column = st.columns(
    [1.15, 1],
    gap="large"
)


# =========================================================
# LEFT COLUMN
# =========================================================

with left_column:

    # Sample review panel
    with st.container(border=True):

        st.markdown(
            '<div class="section-label">01 / SELECT A REVIEW</div>',
            unsafe_allow_html=True
        )

        sample_cols = st.columns(3)

        for index, (label, sample_review) in enumerate(samples.items()):

            with sample_cols[index]:

                if st.button(label, key=f"sample_{index}"):

                    st.session_state.review_text = sample_review
                    st.session_state.prediction = None
                    st.session_state.error = None

                    st.rerun()

    st.write("")

    # Review input panel
    with st.container(border=True):

        st.markdown(
            '<div class="section-label">02 / YOUR MOVIE REVIEW</div>',
            unsafe_allow_html=True
        )

        _, clear_col = st.columns([3, 1])

        with clear_col:

            if st.button("✕ Clear review"):

                st.session_state.review_text = ""
                st.session_state.prediction = None
                st.session_state.error = None

                st.rerun()

        review = st.text_area(
            "Enter your movie review",
            key="review_text",
            height=190,
            placeholder=(
                "Write your thoughts about the movie here...\n\n"
                "Was it amazing, disappointing, or somewhere in between?"
            ),
            label_visibility="collapsed"
        )

        character_count = len(review)
        word_count = len(review.split())

        st.caption(
            f"{character_count:,} characters · {word_count:,} words"
        )

        st.write("")

        analyze = st.button(
            "✦ ANALYZE SENTIMENT",
            type="primary",
            use_container_width=True
        )

        if analyze:

            if not review.strip():

                st.warning("Please enter a movie review first.")

            elif len(review.strip()) < 3:

                st.warning("Please enter a longer review.")

            else:

                try:

                    with st.spinner("Analyzing your review..."):

                        response = requests.post(
                            API_URL,
                            json={"review": review.strip()},
                            timeout=30
                        )

                        response.raise_for_status()

                        result = response.json()

                        sentiment = str(
                            result["sentiment"]
                        ).strip().capitalize()

                        confidence = float(result["confidence"])

                        positive_probability = float(
                            result["probability_positive"]
                        )

                        # Validate API response
                        if sentiment not in ["Positive", "Negative"]:
                            raise ValueError(
                                "Unexpected sentiment returned by API."
                            )

                        if not (
                            0 <= confidence <= 1
                            and 0 <= positive_probability <= 1
                        ):
                            raise ValueError(
                                "Invalid probability returned by API."
                            )

                        prediction = {
                            "sentiment": sentiment,
                            "confidence": confidence,
                            "probability_positive": positive_probability,
                            "review": review.strip(),
                            "time": datetime.now().strftime(
                                "%d %b %Y, %I:%M %p"
                            )
                        }

                        st.session_state.prediction = prediction

                        # Add to history
                        st.session_state.history.insert(
                            0,
                            prediction.copy()
                        )

                        # Keep only the latest 10
                        st.session_state.history = (
                            st.session_state.history[:10]
                        )

                        st.session_state.error = None

                except requests.exceptions.ConnectionError:

                    st.session_state.error = (
                        "Cannot connect to FastAPI. "
                        "Make sure the backend is running on port 8000."
                    )

                except requests.exceptions.Timeout:

                    st.session_state.error = (
                        "The prediction request timed out. Please try again."
                    )

                except requests.exceptions.HTTPError as error:

                    st.session_state.error = (
                        f"API request failed: {error}"
                    )

                except (KeyError, ValueError, TypeError) as error:

                    st.session_state.error = (
                        f"Invalid API response: {error}"
                    )

                except requests.exceptions.RequestException as error:

                    st.session_state.error = (
                        f"Request error: {error}"
                    )

                except Exception as error:

                    st.session_state.error = (
                        f"Unexpected error: {error}"
                    )

                st.rerun()

    if st.session_state.error:
        st.error(st.session_state.error)


# =========================================================
# RIGHT COLUMN - ANALYSIS RESULT
# =========================================================

with right_column:

    with st.container(border=True):

        st.markdown(
            '<div class="section-label">03 / ANALYSIS RESULT</div>',
            unsafe_allow_html=True
        )

        prediction = st.session_state.prediction

        if prediction is None:

            st.markdown("""
            <div class="empty-result">
                <div class="empty-icon">🎬</div>
                <div class="empty-title">Your analysis awaits.</div>
                <div class="empty-description">
                    Enter a movie review and click Analyze Sentiment
                    to discover whether it expresses positive
                    or negative sentiment.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            sentiment = prediction["sentiment"]
            confidence = prediction["confidence"]
            positive_probability = prediction["probability_positive"]

            negative_probability = 1 - positive_probability

            confidence_percent = confidence * 100
            positive_percent = positive_probability * 100
            negative_percent = negative_probability * 100

            if sentiment == "Positive":

                verdict_class = "verdict-positive"
                sentiment_class = "positive-color"
                sentiment_icon = "✦"

                description = (
                    "This review expresses a positive sentiment. "
                    "The model detected predominantly favorable language."
                )

            else:

                verdict_class = "verdict-negative"
                sentiment_class = "negative-color"
                sentiment_icon = "✕"

                description = (
                    "This review expresses a negative sentiment. "
                    "The model detected predominantly unfavorable language."
                )

            # Verdict
            st.markdown(f"""
            <div class="verdict-card {verdict_class}">
                <div class="verdict-label">AI SENTIMENT VERDICT</div>
                <div class="verdict-title {sentiment_class}">
                    {sentiment_icon} {sentiment.upper()}
                </div>
                <div class="verdict-description">
                    {description}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Confidence
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-label">MODEL CONFIDENCE</div>
                <div class="metric-value">
                    {confidence_percent:.2f}%
                </div>
                <div class="metric-description">
                    Probability assigned to the predicted class.
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")

            st.markdown(
                '<div class="section-label">SENTIMENT SPECTRUM</div>',
                unsafe_allow_html=True
            )

            # Probability labels
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;
                        gap:10px;font-size:12px;font-weight:700;">
                <span style="color:#55E2A5;">
                    Positive · {positive_percent:.2f}%
                </span>
                <span style="color:#FF7188;">
                    Negative · {negative_percent:.2f}%
                </span>
            </div>

            <div class="spectrum-track">
                <div class="positive-bar"
                     style="width:{positive_percent:.4f}%;">
                </div>
                <div class="negative-bar"
                     style="width:{negative_percent:.4f}%;">
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")

            positive_col, negative_col = st.columns(2)

            with positive_col:
                st.metric(
                    "Positive probability",
                    f"{positive_percent:.2f}%"
                )

            with negative_col:
                st.metric(
                    "Negative probability",
                    f"{negative_percent:.2f}%"
                )

            st.caption(
                "Note: Model confidence is a probability estimate, "
                "not a guarantee that the prediction is correct."
            )


# =========================================================
# RECENT SCREENINGS - NATIVE STREAMLIT COMPONENTS
# =========================================================

if st.session_state.history:

    st.write("")
    st.divider()

    st.markdown(
        '<div class="history-heading">04 / RECENT SCREENINGS</div>',
        unsafe_allow_html=True
    )

    history_header, clear_header = st.columns([5, 1])

    with history_header:

        st.caption(
            "Your recent movie review analyses in this session."
        )

    with clear_header:

        if st.button("Clear history", key="clear_history"):

            st.session_state.history = []
            st.rerun()

    # Display history using native Streamlit widgets.
    # No HTML is used for individual history cards.

    for index, item in enumerate(st.session_state.history):

        with st.container(border=True):

            sentiment = item["sentiment"]
            confidence = item["confidence"] * 100

            if sentiment == "Positive":

                sentiment_class = "history-positive"
                sentiment_icon = "✦"

            else:

                sentiment_class = "history-negative"
                sentiment_icon = "✕"

            history_left, history_right = st.columns([4, 1])

            with history_left:

                st.markdown(
                    f'<span class="{sentiment_class}">'
                    f'{sentiment_icon} {sentiment}</span>',
                    unsafe_allow_html=True
                )

            with history_right:

                st.caption(
                    f"Confidence: {confidence:.2f}%"
                )

            st.markdown(
                item["review"],
                help="Original movie review"
            )

            st.caption(item["time"])


# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    CINEAI SENTIMENT STUDIO
    &nbsp;·&nbsp;
    POWERED BY NATURAL LANGUAGE PROCESSING & MACHINE LEARNING
</div>
""", unsafe_allow_html=True)
