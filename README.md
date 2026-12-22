# Credit Card Default Risk Prediction System

## Project Overview

The Credit Card Default Risk Prediction System is a Machine Learning project that predicts whether a credit card customer is likely to default on their next payment.

The main objective is to help financial institutions identify customers who may have difficulty repaying their credit card bills on time and support better credit risk management.

This project uses customer demographic information, credit limits, repayment history, bill amounts, and previous payment amounts to predict the likelihood of default.

## Problem Statement

Credit card companies face financial losses when customers fail to make their required payments.

Identifying potential defaulters in advance can help financial institutions take preventive measures and reduce financial risk.

This project builds a classification model to predict whether a customer will:

- **Default (Y):** The customer is predicted to default.
- **Not Default (N):** The customer is predicted not to default.

## Dataset Information

- Total Records: 30,000
- Total Original Columns: 25
- Target Column: `default`
- Problem Type: Binary Classification

### Features Used

**Numerical Features**

- Credit limit
- Age
- Repayment status
- Bill amounts
- Previous payment amounts

**Categorical Features**

- Sex
- Education
- Marriage

The ID column was removed because it does not provide meaningful predictive information.

## Technologies & Libraries Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Joblib
- Streamlit

## Project Workflow

1. **Data Understanding:** Examined the dataset structure, features, and target variable.
2. **Data Preprocessing:** Separated numerical and categorical features.
3. **Train-Test Split:** Split the data into 80% training and 20% testing sets using stratified sampling.
4. **Feature Transformation:**
   - StandardScaler for numerical features.
   - OneHotEncoder for categorical features.
5. **Handling Class Imbalance:** Evaluated Random OverSampling, SMOTE, and class-weight techniques.
6. **Model Building:** Compared multiple classification algorithms.
7. **Model Selection:** Selected XGBoost based on cross-validation F1-score.
8. **Hyperparameter Tuning:** Used GridSearchCV to find better model parameters.
9. **Model Evaluation:** Evaluated the final model using classification metrics and a confusion matrix.
10. **Threshold Evaluation:** Used out-of-fold predictions to evaluate classification thresholds.
11. **Model Persistence:** Saved the trained model and threshold using Joblib.
12. **Deployment:** Prepared the model for deployment using Streamlit.

## Machine Learning Algorithms Evaluated

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- XGBoost

### Selected Model: XGBoost Classifier

XGBoost was selected based on its cross-validation performance.

Class imbalance was addressed using the `scale_pos_weight` parameter.

### Best Hyperparameters

| Parameter        | Value |
| ---------------- | ----: |
| n_estimators     |   300 |
| max_depth        |     5 |
| learning_rate    |  0.01 |
| subsample        |   0.8 |
| scale_pos_weight |  3.52 |

## Model Performance

The final tuned XGBoost model achieved the following results on the test dataset:

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 76.97% |
| Precision | 48.35% |
| Recall    | 60.74% |
| F1-Score  | 53.84% |
| ROC-AUC   | 0.7761 |

### Confusion Matrix

|                    | Predicted Not Default | Predicted Default |
| ------------------ | --------------------: | ----------------: |
| Actual Not Default |                  3812 |               861 |
| Actual Default     |                   521 |               806 |

The model achieved a recall of approximately 60.74% for the Default class, meaning it identified around 61% of actual defaulters in the test dataset.

## Feature Importance

The most influential features in the trained XGBoost model include:

1. PAY_0
2. PAY_4
3. PAY_2
4. PAY_3
5. PAY_AMT2
6. PAY_5
7. LIMIT_BAL

PAY_0 was the most important feature in the model.

Feature importance indicates how much features contribute to the model's predictions; it does not establish causation.

## Model Deployment

The trained model and its classification threshold are saved using Joblib.

The Streamlit application provides a user interface for interacting with the prediction model.

## Project Structure

```text
Credit-Card-Default-Prediction/
│
├── app.py
├── credit_card_default_model.pkl
├── requirements.txt
├── README.md
└── Credit Card Default Risk.ipynb
```

## How to Run the Project Locally

**1. Clone the repository**

```bash
git clone https://github.com/renukabamta01/Complete-ML-end-to-end-Project/new/main?readme=1
```

**2. Navigate to the project directory**

```bash
cd Credit-Card-Default-Prediction
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```
**Live Application :- https://complete-ml-end-to-end-project-mmdcrdd9sb2ogkj8vvfqcy.streamlit.app/

## Conclusion

This project demonstrates an end-to-end Machine Learning classification workflow for credit card default risk prediction.

By comparing multiple algorithms, addressing class imbalance, tuning hyperparameters, and evaluating model performance, the project develops a predictive model that can help identify customers at risk of default.

The project also demonstrates how a trained Machine Learning model can be saved and integrated into a Streamlit application for practical use.

---

**Developed as a Machine Learning Project**
