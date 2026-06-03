# Customer Churn Prediction — Logistic Regression

A binary classification model to predict customer churn using logistic regression with RFE-based feature selection.

---

## Dataset

**File:** `churn_data.csv`
**Rows:** 7,043 customers
**Target:** `Churn` (Yes / No)

### Features

| Column | Type | Description |
|---|---|---|
| `customerID` | string | Unique customer identifier |
| `tenure` | int | Months the customer has been with the company |
| `PhoneService` | categorical | Whether the customer has phone service |
| `Contract` | categorical | Contract type (Month-to-month, One year, Two year) |
| `PaperlessBilling` | categorical | Whether the customer uses paperless billing |
| `PaymentMethod` | categorical | Payment method (Electronic check, Mailed check, Bank transfer, Credit card) |
| `MonthlyCharges` | float | Monthly charge amount |
| `TotalCharges` | float | Total charges to date |

---

## Pipeline

### 1. Data Loading & Exploration
- Loaded CSV with pandas
- Inspected dtypes, shape, and null values
- No missing values found — no imputation needed
- Explored value counts for categorical features

### 2. Encoding
- Applied `LabelEncoder` to all string columns except `customerID`
- `TotalCharges` was also label-encoded (originally stored as string due to whitespace values)

### 3. Feature / Target Split
```
X = all columns except customerID and Churn
y = Churn
```

### 4. Train/Test Split
- 80/20 split with `random_state=42`
- Train: 5,634 samples | Test: 1,409 samples

### 5. Feature Scaling
- `StandardScaler` fit on training data, applied to both train and test sets

### 6. Feature Selection — RFE
- Used `RFE` (Recursive Feature Elimination) with Logistic Regression as the estimator
- Selected **5 out of 7 features**: `tenure`, `PhoneService`, `Contract`, `PaperlessBilling`, `MonthlyCharges`
- Dropped: `PaymentMethod`, `TotalCharges`

### 7. Model Training
- Trained `LogisticRegression()` (default lbfgs solver, L2 penalty, C=1.0) on the 5 RFE-selected features

---

## Results

| Metric | Value |
|---|---|
| **Accuracy** | 80.9% |
| **Sensitivity (Recall)** | 54.4% |
| **Specificity** | 90.4% |
| **Precision** | 67.2% |

### Confusion Matrix

|  | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 937 | 99 |
| **Actual Yes** | 170 | 203 |

---

## Key Observations

- The model is much better at identifying non-churners (specificity 90%) than actual churners (sensitivity 54%)
- This is typical behaviour with class imbalance — churners are the minority class in the dataset
- Possible next steps to improve recall on churners:
  - Use `class_weight='balanced'` in LogisticRegression
  - Try SMOTE or other oversampling techniques
  - Experiment with threshold tuning (default is 0.5)
  - Try tree-based models (Random Forest, XGBoost) which often handle imbalance better

---

## Dependencies

```
pandas
numpy
scikit-learn
```

---

## Usage

```python
# Run the notebook
jupyter notebook Churn_logistic_model.ipynb
```

Make sure `churn_data.csv` is placed at `Projects/churn_data.csv` relative to the notebook, or update the path in the loading cell.
