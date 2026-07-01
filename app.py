import json
import os
import pickle
import sqlite3
from datetime import datetime, timezone

import pandas as pd
from flask import Flask, flash, jsonify, make_response, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)
app.config.update(
    SECRET_KEY=os.environ.get("SECRET_KEY", "supersecretkey"),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    JSON_SORT_KEYS=False,
)

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
USERS_PATH = os.path.join(BASE_DIR, "users.json")
DB_PATH = os.environ.get("SMART_LENDER_DB", os.path.join(BASE_DIR, "smart_lender.db"))

FEATURE_COLUMNS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
]


def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_email TEXT NOT NULL,
            applicant_data TEXT NOT NULL,
            result TEXT NOT NULL,
            approve_probability REAL NOT NULL,
            reject_probability REAL NOT NULL,
            risk_label TEXT NOT NULL,
            risk_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()

    if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        legacy_users = {}
        if os.path.exists(USERS_PATH):
            try:
                with open(USERS_PATH, "r", encoding="utf-8") as handle:
                    legacy_users = json.load(handle)
            except Exception:
                legacy_users = {}

        default_user = legacy_users.get("admin@example.com") or {
            "name": "Admin User",
            "email": "admin@example.com",
            "password": os.environ.get("ADMIN_PASSWORD", "Admin@123"),
        }
        conn.execute(
            "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (
                default_user["email"],
                default_user.get("name", "Admin User"),
                generate_password_hash(default_user["password"]),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()

    conn.close()


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run train_model.py to generate the pipeline before starting the app."
        )
    with open(MODEL_PATH, "rb") as handle:
        return pickle.load(handle)


init_db()
model = load_model()


def get_user_by_email(email: str):
    conn = get_db_connection()
    user = conn.execute("SELECT * FROM users WHERE email = ?", (email.lower(),)).fetchone()
    conn.close()
    return dict(user) if user else None


def create_user(name: str, email: str, password: str):
    conn = get_db_connection()
    try:
        conn.execute(
            "INSERT INTO users (email, name, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (email.lower(), name.strip(), generate_password_hash(password), datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        user = get_user_by_email(email)
        return user
    finally:
        conn.close()


def authenticate_user(email: str, password: str):
    user = get_user_by_email(email)
    if not user:
        return None
    if check_password_hash(user["password_hash"], password):
        return {"name": user["name"], "email": user["email"]}
    return None


def preprocess_input(form_data: dict) -> pd.DataFrame:
    data = {
        "Gender": form_data.get("Gender", ""),
        "Married": form_data.get("Married", ""),
        "Dependents": form_data.get("Dependents", ""),
        "Education": form_data.get("Education", ""),
        "Self_Employed": form_data.get("Self_Employed", ""),
        "ApplicantIncome": float(form_data.get("ApplicantIncome", 0) or 0),
        "CoapplicantIncome": float(form_data.get("CoapplicantIncome", 0) or 0),
        "LoanAmount": float(form_data.get("LoanAmount", 0) or 0),
        "Loan_Amount_Term": float(form_data.get("Loan_Amount_Term", 0) or 0),
        "Credit_History": float(form_data.get("Credit_History", 0) or 0),
        "Property_Area": form_data.get("Property_Area", ""),
    }
    return pd.DataFrame([data], columns=FEATURE_COLUMNS)


def get_risk_level(approve_probability: float):
    if approve_probability >= 0.8:
        return (
            "Low Risk",
            "Strong approval confidence. This applicant can be fast-tracked for review.",
        )
    if approve_probability >= 0.6:
        return (
            "Medium Risk",
            "Standard review is recommended to confirm documentation and eligibility.",
        )
    return (
        "High Risk",
        "Flagged for deeper verification and compliance review before approval.",
    )


def build_prediction_csv(row_data: dict, result: str, approve_probability: float, reject_probability: float, risk_label: str, risk_text: str) -> str:
    friendly_headers = {
        "Gender": "Gender",
        "Married": "Married",
        "Dependents": "Dependents",
        "Education": "Education",
        "Self_Employed": "Self Employed",
        "ApplicantIncome": "Applicant Income",
        "CoapplicantIncome": "Coapplicant Income",
        "LoanAmount": "Loan Amount",
        "Loan_Amount_Term": "Loan Amount Term",
        "Credit_History": "Credit History",
        "Property_Area": "Property Area",
    }

    csv_data = {friendly_headers.get(key, key): str(value) for key, value in row_data.items()}
    csv_data["Result"] = result
    csv_data["Approve Probability"] = f"{approve_probability:.4f}"
    csv_data["Reject Probability"] = f"{reject_probability:.4f}"
    csv_data["Risk Label"] = risk_label
    csv_data["Risk Text"] = risk_text

    column_order = [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self Employed",
        "Property Area",
        "Applicant Income",
        "Coapplicant Income",
        "Loan Amount",
        "Loan Amount Term",
        "Credit History",
        "Result",
        "Approve Probability",
        "Reject Probability",
        "Risk Label",
        "Risk Text",
    ]

    df = pd.DataFrame([{column: csv_data.get(column, "") for column in column_order}])
    return df.to_csv(index=False)


def evaluate_applicant(raw_data: dict) -> dict:
    data = preprocess_input(raw_data)
    prediction = model.predict(data)[0]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(data)[0]
        approve_probability = float(proba[1])
        reject_probability = float(proba[0])
    else:
        approve_probability = 1.0 if prediction == 1 else 0.0
        reject_probability = 1.0 if prediction == 0 else 0.0
    result = "Approved" if prediction == 1 else "Rejected"
    risk_label, risk_text = get_risk_level(approve_probability)
    confidence = f"{approve_probability * 100:.1f}%" if prediction == 1 else f"{reject_probability * 100:.1f}%"
    return {
        "result": result,
        "confidence": confidence,
        "approve_probability": approve_probability,
        "reject_probability": reject_probability,
        "risk_label": risk_label,
        "risk_text": risk_text,
    }


def save_prediction_record(user_email: str, applicant_data: dict, evaluation: dict):
    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO predictions (
            user_email, applicant_data, result, approve_probability, reject_probability, risk_label, risk_text, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_email,
            json.dumps(applicant_data),
            evaluation["result"],
            evaluation["approve_probability"],
            evaluation["reject_probability"],
            evaluation["risk_label"],
            evaluation["risk_text"],
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def get_recent_predictions(user_email: str, limit: int = 5):
    conn = get_db_connection()
    rows = conn.execute(
        "SELECT * FROM predictions WHERE user_email = ? ORDER BY created_at DESC LIMIT ?",
        (user_email, limit),
    ).fetchall()
    conn.close()
    return [
        {
            "id": row["id"],
            "result": row["result"],
            "risk_label": row["risk_label"],
            "approve_probability": row["approve_probability"],
            "created_at": row["created_at"],
            "applicant_data": json.loads(row["applicant_data"]),
        }
        for row in rows
    ]


def get_prediction_summary(user_email: str):
    conn = get_db_connection()
    counts = conn.execute(
        "SELECT result, COUNT(*) AS count FROM predictions WHERE user_email = ? GROUP BY result",
        (user_email,),
    ).fetchall()
    approved = next((row["count"] for row in counts if row["result"] == "Approved"), 0)
    rejected = next((row["count"] for row in counts if row["result"] == "Rejected"), 0)
    high_risk = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE user_email = ? AND risk_label = ?",
        (user_email, "High Risk"),
    ).fetchone()[0]
    total = approved + rejected
    conn.close()
    return {
        "total": total,
        "approved": approved,
        "rejected": rejected,
        "high_risk": high_risk,
    }


@app.route("/")
def landing():
    return redirect(url_for("login"))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "smart-lender", "timestamp": datetime.now(timezone.utc).isoformat()})


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not name or not email or not password:
            flash("Please complete all fields.", "warning")
            return render_template("register.html")
        if get_user_by_email(email):
            flash("Email already registered. Please login.", "danger")
            return render_template("register.html")
        user = create_user(name, email, password)
        session["user"] = user
        flash("Registration successful. Welcome to Smart Lender!", "success")
        return redirect(url_for("dashboard"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = authenticate_user(email, password)
        if not user:
            flash("Invalid email or password.", "danger")
            return render_template("login.html")
        session["user"] = user
        flash(f"Welcome back, {user['name']}!", "success")
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


def require_login():
    if "user" not in session:
        flash("Please login to access Smart Lender.", "warning")
        return redirect(url_for("login"))
    return None


@app.route("/dashboard")
def dashboard():
    auth_redirect = require_login()
    if auth_redirect:
        return auth_redirect
    recent_predictions = get_recent_predictions(session["user"]["email"], limit=5)
    summary = get_prediction_summary(session["user"]["email"])
    return render_template("dashboard.html", user=session["user"], recent_predictions=recent_predictions, summary=summary)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    auth_redirect = require_login()
    if auth_redirect:
        return auth_redirect
    if request.method == "POST":
        try:
            evaluation = evaluate_applicant(request.form.to_dict())
            if session.get("user"):
                save_prediction_record(session["user"]["email"], request.form.to_dict(), evaluation)
            return render_template(
                "result.html",
                result=evaluation["result"],
                confidence=evaluation["confidence"],
                user=session["user"],
                data=request.form,
                approve_probability=evaluation["approve_probability"],
                reject_probability=evaluation["reject_probability"],
                risk_label=evaluation["risk_label"],
                risk_text=evaluation["risk_text"],
            )
        except Exception as exc:
            flash(f"Prediction failed: {exc}", "danger")
    return render_template("predict.html", user=session["user"])


@app.route("/download_prediction_csv", methods=["POST"])
def download_prediction_csv():
    auth_redirect = require_login()
    if auth_redirect:
        return auth_redirect

    try:
        row_data = {key: request.form.get(key, "") for key in FEATURE_COLUMNS}
        result = request.form.get("result", "")
        approve_probability = float(request.form.get("approve_probability", 0) or 0)
        reject_probability = float(request.form.get("reject_probability", 0) or 0)
        risk_label = request.form.get("risk_label", "")
        risk_text = request.form.get("risk_text", "")

        csv_content = build_prediction_csv(
            row_data,
            result,
            approve_probability,
            reject_probability,
            risk_label,
            risk_text,
        )

        response = make_response(csv_content)
        filename = f"loan_prediction_{datetime.now():%Y%m%d_%H%M%S}.csv"
        response.headers["Content-Disposition"] = f"attachment; filename={filename}"
        response.headers["Content-Type"] = "text/csv"
        return response
    except Exception as exc:
        flash(f"Could not generate CSV: {exc}", "danger")
        return redirect(url_for("predict"))


@app.route("/batch", methods=["GET", "POST"])
def batch():
    auth_redirect = require_login()
    if auth_redirect:
        return auth_redirect

    results = []
    summary = None

    if request.method == "POST":
        uploaded_file = request.files.get("csv_file")
        if not uploaded_file or uploaded_file.filename == "":
            flash("Please upload a CSV file with applicant data.", "warning")
            return render_template("batch.html", user=session["user"], results=results, summary=summary)

        try:
            df = pd.read_csv(uploaded_file)
            missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
            if missing_columns:
                flash(
                    f"CSV is missing required columns: {', '.join(missing_columns)}.",
                    "danger",
                )
                return render_template("batch.html", user=session["user"], results=results, summary=summary)

            for _, row in df.iterrows():
                row_data = row.to_dict()
                evaluation = evaluate_applicant(row_data)
                applicant_values = {k: str(v) for k, v in row_data.items()}
                results.append(
                    {
                        "applicant": applicant_values,
                        "result": evaluation["result"],
                        "approve_probability": evaluation["approve_probability"],
                        "reject_probability": evaluation["reject_probability"],
                        "risk_label": evaluation["risk_label"],
                        "risk_text": evaluation["risk_text"],
                    }
                )
                save_prediction_record(session["user"]["email"], row_data, evaluation)

            approved = sum(1 for item in results if item["result"] == "Approved")
            rejected = len(results) - approved
            high_risk = sum(1 for item in results if item["risk_label"] == "High Risk")
            summary = {
                "total": len(results),
                "approved": approved,
                "rejected": rejected,
                "high_risk": high_risk,
            }
            session["batch_results"] = results
        except Exception as exc:
            flash(f"Batch evaluation failed: {exc}", "danger")

    return render_template("batch.html", user=session["user"], results=results, summary=summary)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or request.form.to_dict(flat=True)
    if not payload:
        return jsonify({"error": "No applicant data supplied."}), 400
    try:
        evaluation = evaluate_applicant(payload)
        return jsonify(
            {
                "decision": evaluation["result"],
                "confidence": evaluation["confidence"],
                "approve_probability": evaluation["approve_probability"],
                "reject_probability": evaluation["reject_probability"],
                "risk_level": evaluation["risk_label"],
                "risk_summary": evaluation["risk_text"],
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/history")
def api_history():
    auth_redirect = require_login()
    if auth_redirect:
        return auth_redirect
    return jsonify(get_recent_predictions(session["user"]["email"], limit=10))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
