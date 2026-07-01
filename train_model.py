import os
import numpy as np
import pandas as pd
import pickle
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "models", "loan_data.csv")

CATEGORICAL_FEATURES = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]
NUMERICAL_FEATURES = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN = "Loan_Status"


def generate_synthetic_data(n_samples=1500):
    np.random.seed(42)
    genders = np.random.choice(["Male", "Female"], size=n_samples, p=[0.7, 0.3])
    married = np.random.choice(["Yes", "No"], size=n_samples, p=[0.65, 0.35])
    dependents = np.random.choice(["0", "1", "2", "3+"], size=n_samples, p=[0.55, 0.2, 0.15, 0.1])
    education = np.random.choice(["Graduate", "Not Graduate"], size=n_samples, p=[0.8, 0.2])
    self_employed = np.random.choice(["Yes", "No"], size=n_samples, p=[0.14, 0.86])
    property_area = np.random.choice(["Urban", "Semiurban", "Rural"], size=n_samples, p=[0.35, 0.45, 0.2])
    applicant_income = np.random.randint(1500, 20000, size=n_samples)
    coapplicant_income = np.random.randint(0, 9000, size=n_samples)
    loan_amount = np.random.randint(20, 500, size=n_samples)
    loan_term = np.random.choice([120, 180, 240, 300, 360], size=n_samples, p=[0.05, 0.1, 0.25, 0.2, 0.4])
    credit_history = np.random.choice([0, 1], size=n_samples, p=[0.25, 0.75])

    df = pd.DataFrame(
        {
            "Gender": genders,
            "Married": married,
            "Dependents": dependents,
            "Education": education,
            "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history,
            "Property_Area": property_area,
        }
    )

    score = (
        (df.ApplicantIncome + df.CoapplicantIncome) / (df.LoanAmount * 100) * 1.5
        + df.Credit_History * 1.7
        + np.where(df.Education == "Graduate", 0.5, -0.3)
        + np.where(df.Self_Employed == "No", 0.5, -0.5)
        + np.where(df.Property_Area == "Urban", 0.3, np.where(df.Property_Area == "Semiurban", 0.1, -0.2))
        - np.where(df.Dependents == "3+", 0.4, 0.0)
    )
    probability = 1 / (1 + np.exp(-score + 2.0))
    df[TARGET_COLUMN] = np.where(probability > 0.5, "Y", "N")
    return df


def build_pipeline():
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numerical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("num", numerical_transformer, NUMERICAL_FEATURES),
        ]
    )
    return preprocessor


def train_and_save():
    df = generate_synthetic_data(1800)
    df.to_csv(DATA_PATH, index=False)

    X = df[FEATURE_COLUMNS]
    y = np.where(df[TARGET_COLUMN] == "Y", 1, 0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    preprocessor = build_pipeline()
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42),
    }

    best_model = None
    best_score = 0.0
    results = []

    for name, estimator in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", estimator)])
        pipeline.fit(X_train, y_train)
        train_score = pipeline.score(X_train, y_train)
        test_score = pipeline.score(X_test, y_test)
        results.append((name, train_score, test_score))
        print(f"{name}: train={train_score:.4f}, test={test_score:.4f}")
        if test_score > best_score:
            best_score = test_score
            best_model = pipeline

    if best_model is None:
        raise RuntimeError("No model was trained successfully.")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)

    print(f"\nSaved best model to {MODEL_PATH}")
    return results


if __name__ == "__main__":
    os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
    train_and_save()
