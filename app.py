from pathlib import Path

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="wide"
)


# =========================================================
# CUSTOM CSS - PROFESSIONAL DESIGN
# =========================================================

st.markdown("""
<style>

    /* Main application background */
    .stApp {
        background-color: #F4F7FB;
        color: #1E293B;
    }

    /* Main content spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Main title */
    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #14213D;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 17px;
        color: #64748B;
        margin-top: 5px;
        margin-bottom: 25px;
    }

    /* Header badge */
    .badge {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1D4ED8;
        padding: 7px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    /* Dashboard cards */
    .dashboard-card {
        background-color: white;
        padding: 22px;
        border-radius: 16px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
    }

    .card-label {
        color: #64748B;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .card-value {
        color: #14213D;
        font-size: 30px;
        font-weight: 800;
    }

    .card-description {
        color: #94A3B8;
        font-size: 13px;
        margin-top: 5px;
    }

    /* Prediction result */
    .result-box {
        background-color: #FFFFFF;
        border: 2px solid #BFDBFE;
        border-radius: 18px;
        padding: 25px;
        margin-top: 20px;
        box-shadow: 0 4px 16px rgba(37, 99, 235, 0.07);
    }

    .result-title {
        color: #64748B;
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .result-category {
        font-size: 30px;
        font-weight: 800;
        color: #1D4ED8;
    }

    .result-description {
        color: #64748B;
        font-size: 14px;
        margin-top: 8px;
    }

    /* Category cards */
    .category-card {
        background-color: white;
        padding: 18px;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        height: 140px;
    }

    .category-name {
        font-size: 17px;
        font-weight: 700;
        color: #1E293B;
    }

    .category-number {
        font-size: 27px;
        font-weight: 800;
        margin-top: 10px;
    }

    /* Section headers */
    .section-header {
        font-size: 24px;
        font-weight: 800;
        color: #14213D;
        margin-bottom: 15px;
    }

    /* Information panel */
    .info-panel {
        background-color: #EAF2FF;
        border-left: 5px solid #3B82F6;
        padding: 17px;
        border-radius: 10px;
        color: #1E40AF;
        font-size: 14px;
    }

    /* Example cards */
    .example-box {
        background-color: white;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 10px;
        color: #334155;
        font-size: 14px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #14213D;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    /* Text input */
    textarea {
        border-radius: 12px !important;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2563EB;
        color: white;
        border: none;
        border-radius: 10px;
        height: 48px;
        font-weight: 700;
        transition: 0.2s;
    }

    .stButton > button:hover {
        background-color: #1D4ED8;
        border: none;
        color: white;
    }

    /* Divider */
    hr {
        border-color: #E2E8F0;
    }

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATASET SETTINGS
# =========================================================

DATA_FILE = Path(__file__).parent / "tickets.csv"

EXPECTED_COUNTS = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}


# =========================================================
# LOAD AND VALIDATE DATA
# =========================================================

@st.cache_data
def load_data(csv_contents):

    from io import StringIO

    df = pd.read_csv(StringIO(csv_contents))

    # Required columns
    if not {"request", "category"}.issubset(df.columns):

        raise ValueError(
            "The CSV must contain the columns request and category."
        )

    df = df[["request", "category"]].copy()

    # Missing values
    if df.isnull().any().any():

        raise ValueError(
            "Your dataset contains missing values."
        )

    # Blank values
    if (
        df["request"].astype(str).str.strip().eq("").any()
        or df["category"].astype(str).str.strip().eq("").any()
    ):

        raise ValueError(
            "Your dataset contains blank requests or categories."
        )

    # Exactly 90 rows
    if len(df) != 90:

        raise ValueError(
            f"Expected 90 requests, but found {len(df)}."
        )

    # Exactly 30 per category
    counts = df["category"].value_counts().to_dict()

    if counts != EXPECTED_COUNTS:

        raise ValueError(
            "The dataset must contain exactly 30 Technology, "
            "30 Billing, and 30 Account Access requests."
        )

    return df


# =========================================================
# TRAIN AND EVALUATE MODEL
# =========================================================

@st.cache_resource
def train_model(csv_contents):

    df = load_data(csv_contents)

    X = df["request"]
    y = df["category"]

    # 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42
    )

    # Machine learning pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer()
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    # Train using training data
    model.fit(X_train, y_train)

    # Evaluate using test data
    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    return model, accuracy, len(X_test), df


# =========================================================
# CHECK FILE
# =========================================================

if not DATA_FILE.exists():

    st.error(
        "⚠️ tickets.csv was not found. "
        "Place it in the same folder as app.py."
    )

    st.stop()


try:

    csv_contents = DATA_FILE.read_text(
        encoding="utf-8"
    )

    model, accuracy, test_size, df = train_model(
        csv_contents
    )

except Exception as error:

    st.error(
        f"⚠️ Dataset error: {error}"
    )

    st.stop()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="text-align:center; padding:20px 0;">
            <div style="font-size:45px;">🤖</div>
            <h1 style="font-size:26px;">HelpDesk AI</h1>
            <p style="font-size:13px;">
                Intelligent Ticket Classification
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📊 Dashboard")

    st.write("90 fictional support requests")

    st.write("3 classification categories")

    st.write("Machine learning powered")

    st.divider()

    st.markdown("### 🎯 Categories")

    st.markdown("💻 Technology")

    st.markdown("💳 Billing")

    st.markdown("🔐 Account Access")

    st.divider()

    st.caption(
        "Educational AI Prototype • 2026"
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    '<div class="badge">AI CUSTOMER SUPPORT CLASSIFIER</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-title">HelpDesk AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="subtitle">
        Automatically categorize customer support requests
        using machine learning.
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# DASHBOARD METRICS
# =========================================================

st.markdown(
    '<div class="section-header">Model Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(
        f"""
        <div class="dashboard-card">
            <div class="card-label">Total Requests</div>
            <div class="card-value">90</div>
            <div class="card-description">
                Fictional training dataset
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        f"""
        <div class="dashboard-card">
            <div class="card-label">Test Accuracy</div>
            <div class="card-value">{accuracy:.1%}</div>
            <div class="card-description">
                Performance on held-out test data
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:

    st.markdown(
        f"""
        <div class="dashboard-card">
            <div class="card-label">Test Examples</div>
            <div class="card-value">{test_size}</div>
            <div class="card-description">
                Requests used for evaluation
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.write("")


# =========================================================
# CATEGORY DISTRIBUTION
# =========================================================

st.markdown(
    '<div class="section-header">Dataset Categories</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

category_colors = {
    "Technology": "#2563EB",
    "Billing": "#059669",
    "Account Access": "#7C3AED"
}

category_icons = {
    "Technology": "💻",
    "Billing": "💳",
    "Account Access": "🔐"
}

for column, category in zip(
    [col1, col2, col3],
    ["Technology", "Billing", "Account Access"]
):

    with column:

        count = df["category"].value_counts()[category]

        st.markdown(
            f"""
            <div class="category-card">
                <div class="category-name">
                    {category_icons[category]} {category}
                </div>

                <div class="category-number"
                     style="color:{category_colors[category]};">
                    {count}
                </div>

                <div class="card-description">
                    Requests in dataset
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


st.write("")


# =========================================================
# CLASSIFICATION SECTION
# =========================================================

st.markdown(
    '<div class="section-header">Analyze a Support Request</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="info-panel">
        Enter a support ticket below. The AI will analyze the words
        and predict which department should handle the request.
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


user_request = st.text_area(
    "Customer Request",
    height=160,
    placeholder=(
        "Describe the customer's problem here...\n\n"
        "Example: My laptop keeps freezing whenever "
        "I open multiple applications."
    ),
    label_visibility="visible"
)


classify_button = st.button(
    "🚀  Classify Request",
    type="primary",
    use_container_width=True
)


# =========================================================
# PREDICTION
# =========================================================

if classify_button:

    if not user_request.strip():

        st.warning(
            "Please enter a request before clicking classify."
        )

    else:

        prediction = model.predict(
            [user_request.strip()]
        )[0]

        st.markdown(
            """
            <div class="result-box">
                <div class="result-title">
                    PREDICTION RESULT
                </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="result-category">
                {category_icons[prediction]} {prediction}
            </div>
            """,
            unsafe_allow_html=True
        )

        descriptions = {
            "Technology":
                "This request appears to involve a computer, "
                "device, software, or technical problem.",

            "Billing":
                "This request appears to involve payments, "
                "charges, invoices, or refunds.",

            "Account Access":
                "This request appears to involve passwords, "
                "sign-in problems, or account recovery."
        }

        st.markdown(
            f"""
            <div class="result-description">
                {descriptions[prediction]}
            </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# EXAMPLE REQUESTS
# =========================================================

st.divider()

st.markdown(
    '<div class="section-header">Try These Examples</div>',
    unsafe_allow_html=True
)

example_col1, example_col2, example_col3 = st.columns(3)

with example_col1:

    st.markdown(
        """
        <div class="example-box">
            <b>💻 Technology</b><br><br>
            My computer crashes whenever I open
            multiple programs.
        </div>
        """,
        unsafe_allow_html=True
    )

with example_col2:

    st.markdown(
        """
        <div class="example-box">
            <b>💳 Billing</b><br><br>
            I was charged twice for my monthly
            subscription.
        </div>
        """,
        unsafe_allow_html=True
    )

with example_col3:

    st.markdown(
        """
        <div class="example-box">
            <b>🔐 Account Access</b><br><br>
            I forgot my password and cannot
            sign in to my account.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# HOW IT WORKS
# =========================================================

st.divider()

st.markdown(
    '<div class="section-header">How It Works</div>',
    unsafe_allow_html=True
)

with st.expander(
    "🧠 Learn how the AI classifies requests",
    expanded=False
):

    st.markdown("""
    **Step 1 — Training Data**

    The model learns from 90 fictional support requests stored
    in `tickets.csv`.

    **Step 2 — Data Splitting**

    80% of the requests are used to train the model.
    The remaining 20% are used to test its performance.

    **Step 3 — TF-IDF**

    Text is converted into numerical values so the computer
    can identify useful word patterns.

    **Step 4 — Logistic Regression**

    The model learns which word patterns are associated
    with Technology, Billing, and Account Access.

    **Step 5 — Prediction**

    A new request is analyzed and assigned to the category
    the model predicts is the best match.
    """)


# =========================================================
# MODEL ACCURACY EXPLANATION
# =========================================================

st.divider()

st.markdown(
    """
    <div class="info-panel">
        <b>Understanding Accuracy</b><br><br>
        Accuracy measures how often the model correctly categorized
        requests in the fictional test dataset. It does not measure
        confidence in an individual prediction. Since the dataset is
        small and fictional, real-world performance may be different.
    </div>
    """,
    unsafe_allow_html=True
)


# =========================================================
# DISCLAIMER
# =========================================================

st.write("")

st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)

st.caption(
    "Privacy: Requests are processed in memory. "
    "They are not saved or sent to external services."
)

st.markdown(
    """
    <div style="text-align:center; color:#94A3B8;
                font-size:12px; padding-top:20px;">
        HelpDesk AI • Machine Learning Classroom Project
    </div>
    """,
    unsafe_allow_html=True
)