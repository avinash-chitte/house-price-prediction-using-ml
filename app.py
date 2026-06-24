"""
app.py — Streamlit Web Application
====================================
Interactive dashboard for the House Price Prediction System.
Allows users to input house features and get instant price predictions,
plus explore model performance and data insights.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

# ── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4361ee 0%, #f72585 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .prediction-box {
        background: linear-gradient(135deg, #06d6a0 0%, #1b9aaa 100%);
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(6, 214, 160, 0.3);
    }
    .stSelectbox > div > div {border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helper Functions ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model_and_scaler():
    """Load the persisted model and scaler."""
    model_path = "models/best_model.pkl"
    scaler_path = "models/scaler.pkl"

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        return None, None

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


@st.cache_data
def load_dataset():
    """Load the raw dataset for EDA."""
    path = "data/kc_house_data.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def engineer_features_for_prediction(df):
    """Apply feature engineering for prediction input."""
    df = df.copy()
    current_year = 2026
    if "yr_built" in df.columns:
        df["house_age"] = current_year - df["yr_built"]
    if "yr_renovated" in df.columns:
        df["renovated"] = (df["yr_renovated"] > 0).astype(int)
    if "sqft_living" in df.columns and "sqft_lot" in df.columns:
        df["total_area"] = df["sqft_living"] + df["sqft_lot"]
        df["living_lot_ratio"] = df["sqft_living"] / df["sqft_lot"].replace(0, 1)
    if "bedrooms" in df.columns and "bathrooms" in df.columns:
        df["bed_bath_ratio"] = df["bedrooms"] / df["bathrooms"].replace(0, 1)
    if "sqft_living" in df.columns and "bedrooms" in df.columns:
        df["sqft_per_bedroom"] = df["sqft_living"] / df["bedrooms"].replace(0, 1)
    return df


# ── Sidebar Navigation ────────────────────────────────────────────────────────
st.sidebar.markdown("## 🏠 Navigation")
page = st.sidebar.radio(
    "Select a Page",
    ["🔮 Price Predictor", "📊 Data Explorer", "🏆 Model Performance", "ℹ️ About"],
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: PRICE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
if page == "🔮 Price Predictor":
    st.markdown('<p class="main-header">🏠 House Price Prediction System</p>', unsafe_allow_html=True)
    st.markdown(
        "<p style='text-align:center; color:gray; font-size:1.1rem;'>"
        "Enter house details below to get an instant AI-powered price estimate</p>",
        unsafe_allow_html=True,
    )

    model, scaler = load_model_and_scaler()

    if model is None:
        st.warning(
            "⚠️ No trained model found. Run `python src/train.py` first to train the model.",
            icon="⚠️",
        )
    else:
        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 🏗️ Structure")
            bedrooms = st.slider("Bedrooms", 1, 10, 3)
            bathrooms = st.slider("Bathrooms", 0.5, 8.0, 2.0, step=0.25)
            floors = st.slider("Floors", 1.0, 3.5, 1.0, step=0.5)
            condition = st.slider("Condition (1–5)", 1, 5, 3)
            grade = st.slider("Grade (1–13)", 1, 13, 7)

        with col2:
            st.markdown("#### 📐 Area (sq ft)")
            sqft_living = st.number_input("Living Area", 300, 15000, 2000)
            sqft_lot = st.number_input("Lot Size", 500, 1700000, 7500)
            sqft_above = st.number_input("Above Ground", 300, 10000, 1500)
            sqft_basement = st.number_input("Basement", 0, 5000, 0)

        with col3:
            st.markdown("#### 📍 Location & Age")
            yr_built = st.number_input("Year Built", 1900, 2025, 1990)
            yr_renovated = st.number_input("Year Renovated (0 = never)", 0, 2025, 0)
            zipcode = st.number_input("Zipcode", 98001, 98199, 98058)
            lat = st.number_input("Latitude", 47.0, 48.0, 47.44, format="%.4f")
            long = st.number_input("Longitude", -123.0, -121.0, -122.16, format="%.4f")
            waterfront = st.selectbox("Waterfront", [0, 1])
            view = st.slider("View (0–4)", 0, 4, 0)

        # Additional features
        sqft_living15 = sqft_living
        sqft_lot15 = sqft_lot

        st.markdown("---")

        if st.button("🔮 Predict Price", use_container_width=True, type="primary"):
            input_data = pd.DataFrame([{
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft_living": sqft_living,
                "sqft_lot": sqft_lot,
                "floors": floors,
                "waterfront": waterfront,
                "view": view,
                "condition": condition,
                "grade": grade,
                "sqft_above": sqft_above,
                "sqft_basement": sqft_basement,
                "yr_built": yr_built,
                "yr_renovated": yr_renovated,
                "zipcode": zipcode,
                "lat": lat,
                "long": long,
                "sqft_living15": sqft_living15,
                "sqft_lot15": sqft_lot15,
            }])

            input_data = engineer_features_for_prediction(input_data)

            try:
                X = scaler.transform(input_data)
                prediction = model.predict(X)[0]

                st.markdown(
                    f'<div class="prediction-box">💰 Estimated Price: ${prediction:,.2f}</div>',
                    unsafe_allow_html=True,
                )

                # Price breakdown context
                c1, c2, c3 = st.columns(3)
                c1.metric("Price per Sq Ft", f"${prediction / sqft_living:,.2f}")
                c2.metric("Monthly Estimate", f"${prediction * 0.005:,.0f}")
                c3.metric("Annual Tax (est.)", f"${prediction * 0.01:,.0f}")

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown('<p class="main-header">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)

    df = load_dataset()
    if df is None:
        st.warning("⚠️ Dataset not found at `data/kc_house_data.csv`.")
    else:
        # Key metrics
        st.markdown("### 📈 Dataset Overview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Records", f"{len(df):,}")
        m2.metric("Features", f"{df.shape[1]}")
        m3.metric("Avg Price", f"${df['price'].mean():,.0f}")
        m4.metric("Median Price", f"${df['price'].median():,.0f}")

        st.markdown("---")

        # Price Distribution
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 💰 Price Distribution")
            fig = px.histogram(
                df, x="price", nbins=80,
                color_discrete_sequence=["#4361ee"],
                template="plotly_white",
            )
            fig.update_layout(
                xaxis_title="Price ($)", yaxis_title="Count",
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### 🛏️ Price by Bedrooms")
            fig = px.box(
                df[df["bedrooms"] <= 8], x="bedrooms", y="price",
                color_discrete_sequence=["#f72585"],
                template="plotly_white",
            )
            fig.update_layout(margin=dict(t=20, b=40))
            st.plotly_chart(fig, use_container_width=True)

        # Scatter: Sqft vs Price
        st.markdown("#### 📐 Living Area vs Price")
        fig = px.scatter(
            df, x="sqft_living", y="price",
            color="grade", size="bathrooms",
            color_continuous_scale="Viridis",
            template="plotly_white",
            opacity=0.5,
        )
        fig.update_layout(
            xaxis_title="Living Area (sq ft)", yaxis_title="Price ($)",
            margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Correlation Heatmap
        st.markdown("#### 🔥 Correlation Heatmap")
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            aspect="auto",
            template="plotly_white",
        )
        fig.update_layout(margin=dict(t=20, b=40), height=700)
        st.plotly_chart(fig, use_container_width=True)

        # Raw data sample
        with st.expander("📋 View Raw Data Sample"):
            st.dataframe(df.head(100), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏆 Model Performance":
    st.markdown('<p class="main-header">🏆 Model Performance Dashboard</p>', unsafe_allow_html=True)

    # Display saved screenshots if available
    screenshot_dir = "screenshots"

    if os.path.exists(os.path.join(screenshot_dir, "model_comparison.png")):
        st.markdown("### 📊 Model Comparison")
        st.image(os.path.join(screenshot_dir, "model_comparison.png"), use_container_width=True)

    st.markdown("---")

    # Show individual model plots
    model_names = ["random_forest", "xgboost", "linear_regression", "ridge_regression", "lasso_regression"]
    display_names = ["Random Forest", "XGBoost", "Linear Regression", "Ridge Regression", "Lasso Regression"]

    tabs = st.tabs(display_names)
    for tab, safe_name, display_name in zip(tabs, model_names, display_names):
        with tab:
            col1, col2 = st.columns(2)

            pred_path = os.path.join(screenshot_dir, f"{safe_name}_actual_vs_pred.png")
            resid_path = os.path.join(screenshot_dir, f"{safe_name}_residuals.png")
            feat_path = os.path.join(screenshot_dir, f"{safe_name}_feature_importance.png")

            if os.path.exists(pred_path):
                with col1:
                    st.image(pred_path, caption=f"{display_name} — Actual vs Predicted", use_container_width=True)
            if os.path.exists(resid_path):
                with col2:
                    st.image(resid_path, caption=f"{display_name} — Residuals", use_container_width=True)
            if os.path.exists(feat_path):
                st.image(feat_path, caption=f"{display_name} — Feature Importance", use_container_width=True)

            if not any(os.path.exists(p) for p in [pred_path, resid_path, feat_path]):
                st.info(f"No plots found for {display_name}. Run `python src/train.py` to generate them.")

    if not os.path.exists(screenshot_dir):
        st.warning("⚠️ No screenshots found. Run `python src/train.py` first to generate model plots.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown('<p class="main-header">ℹ️ About This Project</p>', unsafe_allow_html=True)

    st.markdown(
        """
        ### 🏠 House Price Prediction System

        An end-to-end Machine Learning system that predicts residential property prices
        using the **King County, WA** housing dataset.

        ---

        #### 🎯 Business Problem
        Real estate valuation is traditionally subjective and time-consuming. This system
        provides **data-driven, instant price estimates** to assist buyers, sellers, and
        real estate professionals in making informed decisions.

        ---

        #### 🛠️ Tech Stack
        | Component | Technology |
        |-----------|-----------|
        | Language | Python 3.10+ |
        | ML Framework | Scikit-learn, XGBoost |
        | Visualization | Matplotlib, Seaborn, Plotly |
        | Web App | Streamlit |
        | Data Processing | Pandas, NumPy |

        ---

        #### 🤖 Models Implemented
        - **Linear Regression** — Baseline model
        - **Ridge Regression** — L2 regularization
        - **Lasso Regression** — L1 regularization / feature selection
        - **Random Forest** — Ensemble learning
        - **XGBoost** — Gradient boosting (best performer)

        ---

        #### 👤 Author
        Built with ❤️ as a Data Science portfolio project.

        [![GitHub](https://img.shields.io/badge/GitHub-Profile-blue?style=flat&logo=github)](https://github.com/)
        """
    )
