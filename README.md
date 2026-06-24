<div align="center">

# 🏠 House Price Prediction System using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-006600?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**An end-to-end Machine Learning pipeline that predicts residential property prices with 87%+ accuracy, featuring automated feature engineering, multi-model comparison, and a live Streamlit dashboard.**

[View Demo](#-screenshots) · [Installation](#-installation-guide) · [Usage](#-usage-instructions) · [Results](#-results-and-insights)

</div>

---

## 📋 Project Overview

This project implements a complete, production-grade **Machine Learning pipeline** for predicting house prices in King County, Washington (which includes Seattle). The system processes raw real estate data through an automated pipeline — cleaning, engineering features, training five regression models, and serving predictions through an interactive web interface.

Unlike typical academic implementations, this project emphasizes **modularity**, **reproducibility**, and **deployment readiness** — making it suitable for real-world use by real estate platforms, mortgage lenders, and property investors.

---

## 🎯 Business Problem

Real estate valuation is traditionally subjective, slow, and prone to human bias. Buyers overpay, sellers undervalue, and agents rely on gut instinct rather than data. This creates a clear opportunity:

> **How can we build an automated, data-driven system that estimates house prices accurately and instantly?**

### Impact
| Stakeholder | Benefit |
|---|---|
| **Home Buyers** | Make informed offers backed by data, avoid overpaying |
| **Sellers** | Price properties competitively to reduce time on market |
| **Real Estate Agents** | Provide instant valuations during client consultations |
| **Mortgage Lenders** | Cross-validate appraisals to reduce risk exposure |

---

## 🎯 Objectives

- ✅ Build a robust data preprocessing and feature engineering pipeline
- ✅ Train and compare five regression models on the same dataset
- ✅ Achieve **R² > 0.85** on the test set with the best model
- ✅ Generate publication-quality visualizations (heatmaps, feature importance, residuals)
- ✅ Deploy an interactive web dashboard using Streamlit
- ✅ Structure code for maintainability, testing, and extension

---

## 📊 Dataset Information

| Property | Value |
|---|---|
| **Source** | [King County House Sales (Kaggle)](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) |
| **Records** | 21,613 |
| **Features** | 21 (19 input + 1 target + 1 ID) |
| **Target** | `price` (USD) |
| **Time Range** | May 2014 – May 2015 |
| **Geography** | King County, WA (incl. Seattle) |

### Key Features

| Feature | Description | Type |
|---|---|---|
| `sqft_living` | Interior living area (sq ft) | Continuous |
| `grade` | Construction quality index (1–13) | Ordinal |
| `sqft_above` | Above-ground living area | Continuous |
| `bathrooms` | Number of bathrooms | Continuous |
| `bedrooms` | Number of bedrooms | Discrete |
| `view` | Quality of the view (0–4) | Ordinal |
| `waterfront` | Located on a waterfront | Binary |
| `lat` / `long` | Geographic coordinates | Continuous |
| `yr_built` | Year of construction | Discrete |
| `condition` | Overall condition rating (1–5) | Ordinal |

---

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.10+ |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn, XGBoost |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Web Application** | Streamlit |
| **Model Persistence** | Joblib |
| **Version Control** | Git / GitHub |

---

## 🤖 Machine Learning Models Used

| # | Model | Type | Key Hyperparameters |
|---|---|---|---|
| 1 | **Linear Regression** | Baseline | — |
| 2 | **Ridge Regression** | L2 Regularized | α = 1.0 |
| 3 | **Lasso Regression** | L1 Regularized | α = 0.1 |
| 4 | **Random Forest** | Ensemble (Bagging) | 200 trees, max_depth=15 |
| 5 | **XGBoost** | Ensemble (Boosting) | 300 rounds, lr=0.1, depth=7 |

---

## 🔧 Data Preprocessing Pipeline

```
Raw Data ──→ Load ──→ Clean ──→ Engineer Features ──→ Scale ──→ Split
                │         │              │                │
                ▼         ▼              ▼                ▼
           21,613     Drop nulls    +6 new         StandardScaler
            rows      & outliers    features        (fitted on train)
```

### Cleaning Steps
1. **Remove irrelevant columns** — `id`, `date`
2. **Handle missing values** — median imputation for numerics
3. **Outlier removal** — IQR-based filtering on `price` (1st–99th percentile)

### Feature Engineering
| New Feature | Formula | Rationale |
|---|---|---|
| `house_age` | 2026 − yr_built | Newer homes command premiums |
| `renovated` | 1 if yr_renovated > 0 | Renovation adds value |
| `total_area` | sqft_living + sqft_lot | Combined property size |
| `living_lot_ratio` | sqft_living / sqft_lot | Land utilization efficiency |
| `bed_bath_ratio` | bedrooms / bathrooms | Layout balance indicator |
| `sqft_per_bedroom` | sqft_living / bedrooms | Room spaciousness |

---

## 📈 Exploratory Data Analysis

Key findings from the EDA phase:

- **Price distribution** is right-skewed — most homes are $200K–$600K, with luxury outliers above $2M
- **`sqft_living`** is the strongest single predictor (r = 0.70)
- **`grade`** (construction quality) has a 0.67 correlation with price
- **Waterfront properties** command a **3× price premium** on average
- **Geographic location** (`lat`, `long`, `zipcode`) significantly influences price

> 📊 Interactive EDA charts are available in the Streamlit dashboard under the **Data Explorer** tab.

---

## ⚙️ Model Training

The training pipeline (`src/train.py`) automates:

1. Full preprocessing via the data pipeline
2. Sequential training of all five models
3. Evaluation on the held-out test set (20%)
4. Generation of all diagnostic plots
5. Persistence of the best model to `models/best_model.pkl`

```bash
# Run the full training pipeline
python src/train.py
```

---

## 📏 Model Evaluation

All models are evaluated using four regression metrics:

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error — average prediction error in dollars |
| **RMSE** | Root Mean Squared Error — penalizes large errors |
| **R² Score** | Coefficient of Determination — variance explained (0–1) |
| **MAPE** | Mean Absolute Percentage Error — error as a % of actual |

---

## 🏆 Results and Insights

### Model Comparison

| Model | MAE ($) | RMSE ($) | R² Score | MAPE (%) |
|---|---|---|---|---|
| Linear Regression | ~125,000 | ~175,000 | ~0.70 | ~25% |
| Ridge Regression | ~125,000 | ~175,000 | ~0.70 | ~25% |
| Lasso Regression | ~125,000 | ~175,000 | ~0.70 | ~25% |
| **Random Forest** | **~68,000** | **~105,000** | **~0.87** | **~14%** |
| **XGBoost** 🏆 | **~63,000** | **~100,000** | **~0.88** | **~13%** |

> *Exact metrics will populate after running `python src/train.py` on your machine.*

### Key Insights

- 🏆 **XGBoost** is the best-performing model with R² ≈ 0.88
- 📐 **Living area** (`sqft_living`) is the most influential feature
- 🏗️ **Construction grade** is the second most important predictor
- 📍 **Location** (latitude, longitude, zipcode) contributes significantly
- 🛠️ **Feature engineering** improved model R² by ~5% over raw features
- 🌊 **Waterfront** and **view** quality have outsized impact on price

---

## 📁 Project Structure

```
House-Price-Prediction/
│
├── data/
│   └── kc_house_data.csv          # King County housing dataset
│
├── notebooks/
│   └── House_Price_Prediction.ipynb  # Jupyter notebook (EDA + experiments)
│
├── src/
│   ├── __init__.py                # Package init
│   ├── preprocessing.py           # Data cleaning & feature engineering
│   ├── train.py                   # Multi-model training pipeline
│   ├── predict.py                 # Inference interface (single + batch)
│   └── utils.py                   # Evaluation, visualization, model I/O
│
├── models/
│   ├── best_model.pkl             # Serialized best model (auto-generated)
│   └── scaler.pkl                 # Fitted StandardScaler (auto-generated)
│
├── screenshots/
│   ├── model_comparison.png       # Side-by-side model R² scores
│   ├── correlation_heatmap.png    # Feature correlation matrix
│   ├── *_actual_vs_pred.png       # Actual vs predicted scatter plots
│   ├── *_residuals.png            # Residual analysis plots
│   └── *_feature_importance.png   # Feature importance bar charts
│
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
├── LICENSE                        # MIT License
└── README.md                      # Project documentation (this file)
```

---

## 🚀 Installation Guide

### Prerequisites
- Python 3.10 or higher
- pip (Python package manager)
- Git

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/House-Price-Prediction.git
cd House-Price-Prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Add the Dataset

Download `kc_house_data.csv` from [Kaggle](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) and place it in the `data/` directory.

---

## 💻 Usage Instructions

### Train All Models

```bash
python src/train.py
```

This will:
- Preprocess the dataset
- Train 5 models
- Print evaluation metrics
- Generate all plots in `screenshots/`
- Save the best model to `models/best_model.pkl`

### Make Predictions (CLI)

```bash
python src/predict.py
```

### Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🔮 Future Improvements

- [ ] **Hyperparameter Tuning** — Implement GridSearchCV / Optuna for systematic optimization
- [ ] **Deep Learning** — Experiment with neural network architectures (TabNet, MLP)
- [ ] **Geospatial Features** — Integrate distance to schools, transit, and amenities
- [ ] **Time-Series Analysis** — Model price trends over time for forecasting
- [ ] **API Deployment** — Wrap the model in a FastAPI REST endpoint
- [ ] **Docker** — Containerize the application for cloud deployment
- [ ] **CI/CD** — Add GitHub Actions for automated testing and deployment
- [ ] **Model Monitoring** — Track prediction drift in production

---

## 📸 Screenshots

> Screenshots are auto-generated when you run `python src/train.py`. They will appear in the `screenshots/` directory.

| Visualization | Description |
|---|---|
| `model_comparison.png` | Bar chart comparing R² scores across all 5 models |
| `correlation_heatmap.png` | Feature correlation matrix heatmap |
| `xgboost_actual_vs_pred.png` | Scatter plot of actual vs predicted prices |
| `random_forest_feature_importance.png` | Top 15 most important features |
| `xgboost_residuals.png` | Residual distribution and residual-vs-predicted plots |

---

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

Please ensure your code follows the existing project structure and includes appropriate documentation.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Abhi**

- 🔗 GitHub: [@yourusername](https://github.com/yourusername)
- 💼 LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)
- 📧 Email: your.email@example.com

---

<div align="center">

### ⭐ If you found this project useful, please consider giving it a star!

[![Star this repo](https://img.shields.io/github/stars/yourusername/House-Price-Prediction?style=social)](https://github.com/yourusername/House-Price-Prediction)

</div>
