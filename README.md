# Vehicle Price Prediction Using Machine Learning

## Overview
An end-to-end supervised machine learning pipeline in Python that preprocesses structured tabular vehicle data and compares ensemble regression models to predict vehicle prices. Built using `scikit-learn` pipelines (`ColumnTransformer`, imputation, categorical encoding) and hyperparameter tuning to prevent data leakage and ensure reproducible evaluation.

# Dataset & Structure
- **Source / Format:** Tabular vehicle listings dataset (CSV).
- **Unit of Analysis (Grain):** One row per vehicle listing.
- **Target & Features:** Continuous vehicle price target predicted from numeric attributes and categorical fields (including region codes and vehicle specifications).
- **Data Notes:** Raw dataset files are stored locally / in Google Drive rather than committed directly to keep the repository lightweight; update the dataset file path inside the notebook before running.

# Workflow & Methodology
1. **Exploratory Inspection & Missing-Value Strategy:** Audited feature distributions, missing entries (including missing region codes), and categorical cardinality before splitting data.
2. **Leak-Free Preprocessing (`ColumnTransformer` & `Pipeline`):** Applied structured missing-value imputation and `OneHotEncoder` inside a `scikit-learn` `ColumnTransformer` so transformations fit strictly on training folds.
3. **Model Training & Hyperparameter Tuning:** Trained and compared **Random Forest** (tuned with `GridSearchCV`) and **Gradient Boosting** regressors using consistent validation metrics.

# Key Findings & Results
- Encapsulating imputation and one-hot encoding inside a `scikit-learn` `Pipeline` and `ColumnTransformer` kept preprocessing consistent across cross-validation splits and avoided data leakage.
- Tree-based ensemble models (**Random Forest** and **Gradient Boosting**) captured non-linear feature relationships across categorical and numerical vehicle attributes.


# Project Structure
vehicle-price-prediction-ml/
├── Price_prediction_using _Machine_learning.ipynb   # Main Google Colab / Jupyter workflow
├── requirements.txt                                 # Python dependencies (pandas, numpy, scikit-learn)
└── README.md
