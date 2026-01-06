from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load artifacts
model = pickle.load(open("model/loan_model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))
feature_order = pickle.load(open("model/feature_order.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        form_data = {
            "no_of_dependents": float(request.form["dependents"]),
            "education": int(request.form["education"]),
            "self_employed": int(request.form["self_employed"]),
            "income_annum": float(request.form["income"]),
            "loan_amount": float(request.form["loan_amount"]),
            "loan_term": float(request.form["loan_term"]),
            "cibil_score": float(request.form["cibil"]),
            "residential_assets_value": float(request.form["residential"]),
            "commercial_assets_value": float(request.form["commercial"]),
            "luxury_assets_value": float(request.form["luxury"]),
            "bank_asset_value": float(request.form["bank"])
        }

        features = [form_data[col] for col in feature_order]
        final_features = scaler.transform([features])

        # 0 = Approved, 1 = Rejected
        prob_approved = model.predict_proba(final_features)[0][0]
        confidence = round(prob_approved * 100, 2)

        if prob_approved >= 0.55:
            result = "✅ Loan Approved"
        else:
            result = "❌ Loan Rejected"

        return render_template(
            "result.html",
            prediction=result,
            confidence=confidence
        )

    except Exception as e:
        return render_template(
            "result.html",
            prediction=f"⚠️ Error occurred: {str(e)}",
            confidence=None
        )


if __name__ == "__main__":
    app.run(debug=True)
